"""실험 J (E10): 일반화 테스트 — 최종 파이프라인(E9+E8)을 파라미터 변경 없이 다른 영상에 적용.

0. 재현 검증: 이 스크립트의 라벨·파이프라인·평가 함수(영상에 의존하지 않게 다시 짠 것)를 기존 영상에 적용해
   e1_frame_labels / e1_reps / refined_final / 최종 요약표 수치가 그대로 나오는지 확인 (다르면 중단)
1. 테스트 영상: E1 라벨 규칙 → 최종 파이프라인 → 기존 요약표와 같은 지표
2. 참고 분석: 이 영상에서 E1 방식으로 다시 잰 g로 점프 복원을 했다면 (결정에는 쓰지 않음)

실행:  python scripts/exp_j_generalization.py [--base Jump_Squats]
입력:  data/test_keypoints/<base>.npz, data/raw_videos/test/<base>.mp4
출력:  data/processed/test/<base>_{raw,target,refined_final}.npy/.csv, <base>_labels.csv
       data/output/tables/e10_*.csv, data/output/figures/e10_*.png
기존 영상의 결과 파일은 읽기만 하고 쓰지 않는다.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, create_height_corrected_target, contact_times_from_clearance, refine_sequence,
    airborne_segments, fix_arm_depth, inward_ramp_weight, airborne_blend_weight, smooth_pose_masked, body_frame,
    export_unity_csv)
from scripts.eval_common import bone_length_change_stats  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
ORIG = "How_to_Do_Squat_Jumps_(Full_Depth)"
ORIG_NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{ORIG}.npz")
ORIG_VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{ORIG}.mp4")

# ---------------------------------------------------------------------
# 고정 파라미터 (EXPERIMENTS.md E10 사전 기록. 바꾸지 않음)
# ---------------------------------------------------------------------
GROUND_WIN_S, SCALE_WIN_S = 4.0, 3.0          # E1 바닥선 / 몸 크기 이동 중앙값 창
AIR_K_SIGMA, HIP_K_SIGMA, MIN_AIR_FRAMES = 5.0, 5.0, 2
THETA_K = 3.0                                 # E3 이륙·착지 임계값 = 중앙값 + 3σ (땅 프레임 발 높이)
G_FIXED = float(pd.read_csv(os.path.join(TAB, "e1_reps.csv")).g_est_hip_mps2.mean())   # = 8.156 (기존 영상, E3 채택)
HANDS_THR, ARM_RAMP = 1.0, 5                  # E9 (c)
SMOOTH = dict(method="butter", cutoff_hz=6, order=2, k=5, ramp=5)   # E8
FOOT_SG = dict(method="savgol", window=7, order=3)                  # E4
FOOT = [29, 30, 31, 32]
MIN_REF_FRAMES = 15                           # F1/F2 대체 규칙 발동 기준 (0.5 s)


def robust_sigma(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def runs(mask):
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


# =====================================================================
# 라벨 (E1 규칙, exp_a_problem_analysis.py 1절과 같은 계산)
# =====================================================================
def make_labels(IMG, W3, FPS):
    T = len(IMG); t = np.arange(T) / FPS
    mid = lambda a, b: (IMG[:, a] + IMG[:, b]) / 2
    cand = {"shoulder_width": np.linalg.norm(IMG[:, 11] - IMG[:, 12], axis=1),
            "hip_width": np.linalg.norm(IMG[:, 23] - IMG[:, 24], axis=1),
            "torso_length": np.linalg.norm(mid(11, 12) - mid(23, 24), axis=1)}
    cv = {k: v.std() / v.mean() for k, v in cand.items()}
    cv_min_choice = min(cv, key=cv.get)          # E1 규칙이었다면 고를 것 (참고)
    scale = median_filter(cand["hip_width"], size=int(round(SCALE_WIN_S * FPS)) | 1, mode="nearest")   # 골반폭 고정
    M_PER_UNIT = float(np.median(np.linalg.norm(W3[:, 23] - W3[:, 24], axis=1)))

    gw = int(round(GROUND_WIN_S * FPS)) | 1
    ground_v = np.stack([median_filter(IMG[:, j, 1], size=gw, mode="nearest") for j in FOOT], axis=1)
    clear_min = ((ground_v - IMG[:, FOOT, 1]) / scale[:, None]).min(axis=1)
    air_sigma = robust_sigma(clear_min)
    AIR_THR = AIR_K_SIGMA * air_sigma
    airborne = np.zeros(T, bool)
    for s, e in runs(clear_min > AIR_THR):
        if e - s + 1 >= MIN_AIR_FRAMES:
            airborne[s:e + 1] = True

    toe_ground_v = ground_v[:, 2:].mean(axis=1)
    hip_v = mid(23, 24)[:, 1]
    hip_h = (toe_ground_v - hip_v) / scale
    hist, edges = np.histogram(hip_h, bins=np.arange(hip_h.min(), hip_h.max() + 0.05, 0.05))
    STAND_H = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)
    near = np.abs(hip_h - STAND_H) < 0.3
    HIP_THR = HIP_K_SIGMA * robust_sigma(hip_h[near])
    in_band = np.abs(hip_h - STAND_H) <= HIP_THR
    hip_hs = median_filter(hip_h, size=5, mode="nearest")

    air_runs = runs(airborne)
    rep_id = np.zeros(T, int); rows = []; prev_end = -1
    for k, (a_s, a_e) in enumerate(air_runs, start=1):
        nxt = air_runs[k][0] if k < len(air_runs) else T
        pre = np.arange(prev_end + 1, a_s)
        bottom = pre[np.argmin(hip_h[pre])]
        before = np.flatnonzero(in_band[prev_end + 1:bottom]) + prev_end + 1
        r_s = before[-1] + 1 if len(before) else prev_end + 1
        land_bottom = min(a_e + 1, T - 1)
        while land_bottom + 1 < nxt and hip_hs[land_bottom + 1] <= hip_hs[land_bottom]:
            land_bottom += 1
        if in_band[land_bottom]:
            r_e = land_bottom
        else:
            after = np.flatnonzero(in_band[land_bottom:nxt]) + land_bottom
            r_e = after[0] - 1 if len(after) else nxt - 1
        r_e = max(r_e, min(a_e + 1, T - 1))
        rep_id[r_s:r_e + 1] = k
        prev_end = r_e
        seg = np.arange(a_s, a_e + 1)
        apex = seg[np.argmax(hip_h[seg])]
        tt = t[seg] - t[seg].mean()
        c2 = np.polyfit(tt, hip_h[seg], 2)[0] if len(seg) >= 3 else np.nan
        rows.append({"rep": k, "start_f": r_s, "squat_bottom_f": bottom, "takeoff_f": a_s, "apex_f": apex,
                     "landing_f": a_e + 1, "landing_bottom_f": land_bottom, "end_f": r_e,
                     "n_air_frames": a_e - a_s + 1, "g_est_hip_mps2": -2 * c2 * M_PER_UNIT,
                     "hip_rise_stand_to_apex_m": (hip_h[apex] - STAND_H) * M_PER_UNIT})
    reps = pd.DataFrame(rows)
    state = np.where(airborne, "airborne", "ground").astype(object)
    if len(reps):
        state[:reps.start_f.min()] = "prep"
        state[reps.end_f.max() + 1:] = "end"
    labels = pd.DataFrame({"frame": np.arange(T), "time_s": t, "state": state, "rep": rep_id, "scale_px": scale,
                           "clearance_min_unit": clear_min, "hip_height_unit": hip_h,
                           "clearance_min_m": clear_min * M_PER_UNIT, "hip_height_m": hip_h * M_PER_UNIT})
    info = {"cv": cv, "cv_min_choice": cv_min_choice, "M_PER_UNIT": M_PER_UNIT, "AIR_THR_unit": AIR_THR,
            "AIR_THR_cm": AIR_THR * M_PER_UNIT * 100, "air_sigma_unit": air_sigma, "STAND_H": STAND_H,
            "HIP_THR": HIP_THR, "in_band": in_band, "toe_ground_v": toe_ground_v}
    return labels, reps, info


# =====================================================================
# 컨텍스트 (eval_common.py / final_compare.py와 같은 정의) + 파이프라인
# =====================================================================
def build_context(npz_path, video_path):
    z = np.load(npz_path, allow_pickle=True)
    FPS = float(z["fps"]); IMG = z["image"][..., :2]; VIS = z["world"][..., 3]
    W, H = int(z["width"]), int(z["height"])
    raw = load_raw_keypoints(npz_path)
    labels, reps, info = make_labels(IMG, z["world"][..., :3], FPS)
    T = len(raw); t = np.arange(T) / FPS
    state, rep_id = labels.state.values, labels.rep.values
    air, prep = state == "airborne", state == "prep"
    clear, hip2d = labels.clearance_min_m.values, labels.hip_height_m.values
    gc = clear[~air]
    THETA = np.median(gc) + THETA_K * robust_sigma(gc)
    TIMES = contact_times_from_clearance(clear, air, FPS, THETA)
    eval_mask = air.copy()
    for t0, t1 in TIMES:
        eval_mask |= (t > t0) & (t < t1)
    ground = ~eval_mask
    since = np.full(T, np.inf); until = np.full(T, np.inf)
    for f in range(T):
        p_, n_ = reps[reps.end_f < f], reps[reps.start_f > f]
        if len(p_): since[f] = (f - p_.end_f.max()) / FPS
        if len(n_): until[f] = (n_.start_f.min() - f) / FPS
    quiet = prep | ((state == "ground") & (rep_id == 0) & (since > 0.3) & (until > 0.3))
    # 대체 정의 (F1 마지막 단계 / F2): 서 있는 높이 범위 + 땅 + 공중 구간에서 0.3 s 이상 떨어짐
    d_air = np.full(T, np.inf)
    for s, e in airborne_segments(eval_mask):
        d_air = np.minimum(d_air, np.maximum(0, np.maximum(s - np.arange(T), np.arange(T) - e)) / FPS)
    standing_alt = info["in_band"] & ground & (d_air > 0.3)
    fallbacks = []
    if prep.sum() >= MIN_REF_FRAMES:
        stand_ref, stand_ref_name = prep, "prep (E1 정의)"
    elif quiet.sum() >= MIN_REF_FRAMES:
        stand_ref, stand_ref_name = quiet, "quiet (F1 대체)"; fallbacks.append("F1: 기준 높이 = quiet")
    else:
        stand_ref, stand_ref_name = standing_alt, "standing band (F1 대체)"; fallbacks.append("F1: 기준 높이 = standing band")
    if quiet.sum() >= MIN_REF_FRAMES:
        quiet_used, quiet_name = quiet, "quiet (E1 정의)"
    else:
        quiet_used, quiet_name = standing_alt, "standing band (F2 대체 정의)"; fallbacks.append("F2: 정지 떨림 = standing band")
    HANDS = np.linalg.norm(IMG[:, 15] - IMG[:, 16], axis=1) / labels.scale_px.values <= HANDS_THR
    return dict(FPS=FPS, DT=1 / FPS, IMG=IMG, VIS=VIS, W=W, H=H, raw=raw, labels=labels, reps=reps, info=info,
                T=T, t=t, air=air, prep=prep, clear=clear, hip2d=hip2d, THETA=THETA, TIMES=TIMES,
                eval_mask=eval_mask, ground=ground, eval_segs=airborne_segments(eval_mask),
                quiet=quiet, quiet_used=quiet_used, quiet_name=quiet_name, stand_ref=stand_ref,
                stand_ref_name=stand_ref_name, standing_alt=standing_alt, fallbacks=fallbacks, HANDS=HANDS,
                video=video_path)


def final_pipeline(C, g=G_FIXED):
    """final_build.py와 같은 순서·설정: E9 (c) → E8 → refine_sequence(E4 설정)"""
    raw = C["raw"]
    w_arm = inward_ramp_weight(C["HANDS"], ramp=ARM_RAMP)
    w_sm = airborne_blend_weight(C["T"], C["FPS"], C["TIMES"], k=SMOOTH["k"], ramp=SMOOTH["ramp"])
    pose_arm, arm_info = fix_arm_depth(raw, w_arm, mode="c", vis=C["VIS"])
    pose = smooth_pose_masked(pose_arm, C["FPS"], SMOOTH["method"], w_sm, mode="position",
                              cutoff_hz=SMOOTH["cutoff_hz"], order=SMOOTH["order"])
    out = refine_sequence(pose, C["TIMES"], C["FPS"], g, ref="min_toe", foot_filter=FOOT_SG,
                          filter_mask=C["ground"], floor_safe=True)
    return out, pose, arm_info, w_arm


# =====================================================================
# 평가 (final_compare.py 요약표와 같은 정의)
# =====================================================================
def acc1(y, DT):
    a = np.full_like(y, np.nan, dtype=float)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
WK = [15, 16, 25, 26]


def evaluate(s, C, has_floor=True):
    DT, q, raw = C["DT"], C["quiet_used"], C["raw"]
    ref_pel = C["hip2d"] - np.median(C["hip2d"][C["stand_ref"]])
    P = pel(s); Pn = P - np.median(P[C["stand_ref"]]); LF = lowfoot(s)
    APEX = C["reps"].apex_f.values
    rise, rise2d = Pn[APEX], ref_pel[APEX]
    A, Araw = acc1(s, DT), acc1(raw, DT)
    ms_, lat_, up_, fwd_ = body_frame(s)
    fL = ((s[:, 15] - ms_) * fwd_).sum(1) * 100; fR = ((s[:, 16] - ms_) * fwd_).sum(1) * 100
    cross = ((s[:, 15] - ms_) * lat_).sum(1) > ((s[:, 16] - ms_) * lat_).sum(1)
    b = bone_length_change_stats(s, raw, POSE_CONNECTIONS)
    return {
        "apex_rise_m": rise.mean(), "apex_rise_sd": rise.std(ddof=1) if len(rise) > 1 else 0.0,
        "apex_rise_2d_m": rise2d.mean(),
        "apex_err_pct": np.mean((rise - rise2d) / rise2d * 100),
        "air_foot_rmse_m": np.mean([np.sqrt(np.mean((LF[a:e + 1] - C["clear"][a:e + 1]) ** 2)) for a, e in C["eval_segs"]]) if has_floor else np.nan,
        "ground_pelvis_rmse_m": np.sqrt(np.mean((Pn[C["ground"]] - ref_pel[C["ground"]]) ** 2)),
        "below_floor_%": np.mean(s[:, :, 1].min(axis=1) < -0.01) * 100 if has_floor else np.nan,
        "head_jitter_x_raw": np.nanmean(np.abs(A[q][:, 0:11, 1])) / np.nanmean(np.abs(Araw[q][:, 0:11, 1])),
        "wk_jitter_x_raw": np.nanmean(np.linalg.norm(A[q][:, WK], axis=2)) / np.nanmean(np.linalg.norm(Araw[q][:, WK], axis=2)),
        "wk_jitter_abs": np.nanmean(np.linalg.norm(A[q][:, WK], axis=2)),
        "bone_median_max_%": b["median_max_%"], "bone_p95_max_%": b["p95_max_%"],
        "wrist_crossing_%": cross.mean() * 100,
        "wrist_crossing_hands_%": cross[C["HANDS"]].mean() * 100 if C["HANDS"].any() else np.nan,
        "wrist_fwd_offset_hands_cm": np.median(np.abs(fL - fR)[C["HANDS"]]) if C["HANDS"].any() else np.nan,
        "hands_together_%": C["HANDS"].mean() * 100,
        "R_minus_L_toe_cm": np.median(s[C["ground"], 32, 1] - s[C["ground"], 31, 1]) * 100,
    }


def evaluate_all(C):
    target = create_height_corrected_target(C["raw"])
    final, pose, arm_info, w_arm = final_pipeline(C)
    M = {"raw": evaluate(C["raw"], C, has_floor=False), "provided": evaluate(target, C), "final": evaluate(final, C)}
    return M, target, final, arm_info, w_arm


# =====================================================================
# 0. 재현 검증 (기존 영상)
# =====================================================================
def verify_original():
    C = build_context(ORIG_NPZ, ORIG_VIDEO)
    e1 = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
    e1r = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
    M, target, final, _, _ = evaluate_all(C)
    ref_final = np.load(os.path.join(ROOT, "data", "processed", f"{ORIG}_refined_final.npy"))
    cols = ["start_f", "squat_bottom_f", "takeoff_f", "apex_f", "landing_f", "landing_bottom_f", "end_f"]
    checks = [
        ("labels state", bool((C["labels"].state.values == e1.state.values).all())),
        ("labels rep", bool((C["labels"].rep.values == e1.rep.values).all())),
        ("labels hip_height_m", bool(np.allclose(C["labels"].hip_height_m.values, e1.hip_height_m.values))),
        ("reps frames", bool((C["reps"][cols].values == e1r[cols].values).all())),
        ("refined_final.npy", bool(np.allclose(final, ref_final, atol=1e-12))),
        ("apex 0.401", round(M["final"]["apex_rise_m"], 3) == 0.401),
        ("air foot 0.020", round(M["final"]["air_foot_rmse_m"], 3) == 0.020),
        ("ground 0.021", round(M["final"]["ground_pelvis_rmse_m"], 3) == 0.021),
        ("head ×1.39", round(M["final"]["head_jitter_x_raw"], 2) == 1.39),
        ("provided head ×2.08", round(M["provided"]["head_jitter_x_raw"], 2) == 2.08),
        ("wrists+knees ×0.50", round(M["final"]["wk_jitter_x_raw"], 2) == 0.50),
        ("crossing 0.3%", round(M["final"]["wrist_crossing_%"], 1) == 0.3),
        ("bone median 0.39%", round(M["final"]["bone_median_max_%"], 2) == 0.39),
    ]
    df = pd.DataFrame(checks, columns=["check", "pass"])
    print(df.to_string(index=False))
    if not df["pass"].all():
        sys.exit("재현 검증 실패: exp_j의 라벨/파이프라인/평가가 기존 영상 결과와 다르다 → 코드 확인 필요")
    return C, M, df


# =====================================================================
# 그림
# =====================================================================
STATE_COLORS = {"prep": "#d9d9d9", "end": "#d9d9d9", "airborne": "#9ecae1"}


def shade(ax, C):
    for st, color in STATE_COLORS.items():
        for s, e in runs(C["labels"].state.values == st):
            ax.axvspan(C["t"][s] - 0.5 * C["DT"], C["t"][e] + 0.5 * C["DT"], color=color, alpha=0.5, lw=0, zorder=0)
    for _, r in C["reps"].iterrows():
        ax.axvline(C["t"][int(r.start_f)], color="k", ls=":", lw=0.8)
        ax.text(C["t"][int(r.start_f)], 1.0, f" rep{int(r.rep)}", transform=ax.get_xaxis_transform(), fontsize=7, va="top")


def read_frame(video, f):
    cap = cv2.VideoCapture(video); cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, fr = cap.read(); cap.release()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None


def crop_box(C, frames, margin=0.15):
    """여러 프레임의 2D 관절을 모두 담는 상자 (하드코딩한 화면 범위 대신)"""
    p = C["IMG"][list(frames)].reshape(-1, 2)
    p = p[np.isfinite(p).all(1)]
    (u0, v0), (u1, v1) = p.min(0), p.max(0)
    du, dv = (u1 - u0) * margin, (v1 - v0) * margin
    return max(0, u0 - du), min(C["W"], u1 + du), min(C["H"], v1 + dv), max(0, v0 - dv)


def fig_labels(C, base):
    L, info, t = C["labels"], C["info"], C["t"]
    fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    ax[0].plot(t, L.clearance_min_unit, "C0", lw=1.2, label="lowest foot clearance (2D, hip-width units)")
    ax[0].axhline(info["AIR_THR_unit"], color="r", ls="--", lw=1, label=f"airborne thr 5σ = {info['AIR_THR_unit']:.3f} ({info['AIR_THR_cm']:.2f} cm)")
    ax[0].set_ylabel("clearance [units]"); ax[0].legend(fontsize=8); ax[0].set_title(f"(a) {base}: 2D foot clearance")
    ax[1].plot(t, L.hip_height_unit, "C2", lw=1.2, label="hip height above ground line")
    ax[1].axhline(info["STAND_H"], color="k", lw=0.8, label=f"standing level (mode) {info['STAND_H']:.2f}")
    ax[1].axhspan(info["STAND_H"] - info["HIP_THR"], info["STAND_H"] + info["HIP_THR"], color="g", alpha=0.12, label=f"±{info['HIP_THR']:.2f}")
    ax[1].set_ylabel("hip height [units]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8)
    ax[1].set_title("(b) 2D hip height → reps")
    for a in ax:
        shade(a, C); a.grid(alpha=0.3)
    fig.suptitle("E10 labels (E1 rules, unchanged): gray = prep/end, blue = airborne, dotted = rep start")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e10_label_signals.png"), dpi=110); plt.close(fig)

    R = C["reps"]
    picks = []
    for _, r in R.iterrows():
        picks += [(int(r.apex_f), f"rep{int(r.rep)} apex f={int(r.apex_f)}"), (int(r.squat_bottom_f), f"rep{int(r.rep)} squat bottom f={int(r.squat_bottom_f)}")]
    n = len(R)
    fig, axs = plt.subplots(2, n, figsize=(2.6 * n, 9.5), squeeze=False)
    box = crop_box(C, [f for f, _ in picks])
    for i, (f, title) in enumerate(picks):
        a = axs[i % 2, i // 2]
        img = read_frame(C["video"], f)
        if img is not None:
            a.imshow(img)
        p = C["IMG"][f]
        for j, k in POSE_CONNECTIONS:
            a.plot([p[j, 0], p[k, 0]], [p[j, 1], p[k, 1]], color="#f5c518", lw=1.2)
        a.axhline(C["info"]["toe_ground_v"][f], color="r", ls="--", lw=1)
        a.scatter(p[FOOT, 0], p[FOOT, 1], s=8, c="r", zorder=3)
        st = C["labels"].state[f]
        a.set_title(f"{title}\nlabel={st}, clear {C['clear'][f] * 100:.1f} cm", fontsize=8,
                    color="#1f77b4" if st == "airborne" else "#2ca02c")
        a.set_xlim(box[0], box[1]); a.set_ylim(box[2], box[3]); a.axis("off")
    fig.suptitle("E10 label check: top = apex (should be airborne), bottom = squat bottom (should be on ground); red dashed = ground line", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e10_label_check.png"), dpi=100); plt.close(fig)


def fig_contact_sheet(C, step=6, cols=14):
    """라벨과 무관하게 점프 횟수를 눈으로 세기 위한 프레임 모음 (step 프레임마다)"""
    frames = list(range(0, C["T"], step))
    rows = int(np.ceil(len(frames) / cols))
    cap = cv2.VideoCapture(C["video"])
    imgs = {}
    f = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if f in frames:
            imgs[f] = cv2.cvtColor(cv2.resize(fr, (135, 240)), cv2.COLOR_BGR2RGB)
        f += 1
    cap.release()
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 1.15, rows * 2.15))
    for a in axs.ravel():
        a.axis("off")
    for i, f in enumerate(frames):
        a = axs.ravel()[i]
        if f in imgs:
            a.imshow(imgs[f])
        a.set_title(f"{f}", fontsize=7, pad=1)
    fig.suptitle(f"E10 contact sheet (every {step} frames, frame number on top) — for counting jumps without labels", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e10_contact_sheet.png"), dpi=90); plt.close(fig)


def fig_timeseries(C, target, final):
    t = C["t"]
    ref_pel = C["hip2d"] - np.median(C["hip2d"][C["stand_ref"]])
    fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
    ax[0].plot(t, ref_pel, "k", lw=2, label="2D reference")
    for s, c, lbl in ((target, "#8c8c8c", "provided"), (final, "#1f77b4", "final (E9+E8)")):
        P = pel(s); ax[0].plot(t, P - np.median(P[C["stand_ref"]]), color=c, lw=1.3, label=lbl)
    ax[0].set_ylabel("pelvis height − standing [m]"); ax[0].legend(fontsize=8); ax[0].set_title("(a) pelvis height")
    ax[1].plot(t, C["clear"], "k", lw=2, label="2D lowest foot")
    for s, c, lbl in ((target, "#8c8c8c", "provided"), (final, "#1f77b4", "final (E9+E8)")):
        ax[1].plot(t, lowfoot(s), color=c, lw=1.3, label=lbl)
    ax[1].set_ylabel("lowest foot height [m]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8)
    ax[1].set_title("(b) lowest foot height")
    for a in ax:
        shade(a, C); a.grid(alpha=0.3)
    fig.suptitle("E10 test video: pelvis and foot height (2D reference vs provided vs final)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e10_timeseries.png"), dpi=110); plt.close(fig)


def fig_apex(C, target, final):
    R = C["reps"]
    r = R.loc[R.hip_rise_stand_to_apex_m.idxmax()]      # 2D에서 가장 높이 뛴 회차 (자동)
    f = int(r.apex_f)
    seqs = [("raw (pelvis origin)", C["raw"], "#d62728"), ("provided", target, "#8c8c8c"), ("final (E9+E8)", final, "#1f77b4")]
    fig, ax = plt.subplots(1, 4, figsize=(17, 6), gridspec_kw=dict(width_ratios=[0.8, 1, 1, 1]))
    img = read_frame(C["video"], f)
    if img is not None:
        ax[0].imshow(img)
    box = crop_box(C, [f], margin=0.2)
    ax[0].set_xlim(box[0], box[1]); ax[0].set_ylim(box[2], box[3]); ax[0].axis("off")
    ax[0].set_title(f"video f={f} (apex of rep {int(r.rep)})\n2D lowest foot {C['clear'][f]:.2f} m")
    for a, (name, s, c) in zip(ax[1:], seqs):
        p = s[f]
        for j, k in POSE_CONNECTIONS:
            a.plot([p[j, 0], p[k, 0]], [p[j, 1], p[k, 1]], color=c, lw=2.5)
        a.axhline(0, color="k", lw=1)
        a.axhline(C["clear"][f], color="k", ls="--", lw=1.2)
        a.set_title(f"{name}\nlowest foot {lowfoot(s)[f]:.2f} m"); a.set_aspect("equal")
        a.set_xlim(-0.6, 0.6); a.set_ylim(-0.9, 2.1); a.grid(alpha=0.3)
    fig.suptitle("E10 jump apex: dashed = 2D lowest-foot height, solid = floor (y = 0)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "e10_apex_skeletons.png"), dpi=110); plt.close(fig)


# =====================================================================
# main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Jump_Squats")
    a = ap.parse_args()
    base = a.base
    npz = os.path.join(ROOT, "data", "test_keypoints", f"{base}.npz")
    video = os.path.join(ROOT, "data", "raw_videos", "test", f"{base}.mp4")
    out_dir = os.path.join(ROOT, "data", "processed", "test")
    os.makedirs(out_dir, exist_ok=True)

    print("=== 0. 재현 검증 (기존 영상) ===")
    C0, M0, ver = verify_original()
    ver.to_csv(os.path.join(TAB, "e10_verification.csv"), index=False)

    print(f"\n=== 1. 테스트 영상: {base} ===")
    z = np.load(npz, allow_pickle=True)
    meta = json.load(open(os.path.join(ROOT, "data", "test_keypoints", f"{base}_meta.json"), encoding="utf-8"))
    C = build_context(npz, video)
    IMG, W, H = C["IMG"], C["W"], C["H"]
    out = (IMG[..., 0] < 0) | (IMG[..., 0] >= W) | (IMG[..., 1] < 0) | (IMG[..., 1] >= H)
    APEX = C["reps"].apex_f.values
    ext = {
        "resolution": f"{W}x{H}", "fps": C["FPS"], "n_frames": C["T"], "n_missing": int(meta["n_missing"]),
        "duration_s": C["T"] / C["FPS"], "stream": meta.get("stream", {}).get("resolution"),
        "frames_any_joint_offscreen": int(out.any(1).sum()),
        "frames_head_offscreen(0-10)": int(out[:, 0:11].any(1).sum()),
        "frames_feet_offscreen(27-32)": int(out[:, 27:33].any(1).sum()),
        "frames_hands_offscreen(15-22)": int(out[:, 15:23].any(1).sum()),
        "apex_frames_head_offscreen": f"{int(out[APEX][:, 0:11].any(1).sum())}/{len(APEX)}",
        "head_top_margin_px_min": float(np.nanmin(IMG[:, 0:11, 1])),
        "frames_head_vis<0.5": int((z["world"][..., 3][:, 0:11].min(1) < 0.5).sum()),
        "orig_frames_any_joint_offscreen": int(((C0["IMG"][..., 0] < 0) | (C0["IMG"][..., 0] >= C0["W"]) |
                                                (C0["IMG"][..., 1] < 0) | (C0["IMG"][..., 1] >= C0["H"])).any(1).sum()),
    }
    print(pd.Series(ext).to_string())
    pd.DataFrame([ext]).to_csv(os.path.join(TAB, "e10_extraction.csv"), index=False)

    info = C["info"]
    lab_info = {"scale": "hip_width (고정)", "cv_min_choice_E1_rule": info["cv_min_choice"],
                **{f"cv_{k}": v for k, v in info["cv"].items()},
                "m_per_unit": info["M_PER_UNIT"], "air_thr_cm": info["AIR_THR_cm"],
                "theta_cm": C["THETA"] * 100, "stand_h_unit": info["STAND_H"], "hip_thr_unit": info["HIP_THR"],
                "n_reps": len(C["reps"]), "n_prep_frames": int(C["prep"].sum()), "n_quiet_frames": int(C["quiet"].sum()),
                "stand_ref": C["stand_ref_name"], "quiet_used": C["quiet_name"], "n_quiet_used": int(C["quiet_used"].sum()),
                "fallbacks": "; ".join(C["fallbacks"]) or "none",
                "orig_theta_cm": C0["THETA"] * 100, "orig_air_thr_cm": C0["info"]["AIR_THR_cm"],
                "orig_m_per_unit": C0["info"]["M_PER_UNIT"]}
    print(pd.Series(lab_info).to_string())
    pd.DataFrame([lab_info]).to_csv(os.path.join(TAB, "e10_label_info.csv"), index=False)
    C["labels"].to_csv(os.path.join(TAB, "e10_frame_labels.csv"), index=False)
    C["labels"].to_csv(os.path.join(out_dir, f"{base}_labels.csv"), index=False)
    C["reps"].to_csv(os.path.join(TAB, "e10_reps.csv"), index=False)
    print(C["reps"].round(3).to_string(index=False))

    M, target, final, arm_info, w_arm = evaluate_all(C)
    for nm, s in (("raw", C["raw"]), ("target", target), ("refined_final", final)):
        np.save(os.path.join(out_dir, f"{base}_{nm}.npy"), s)
        export_unity_csv(s, os.path.join(out_dir, f"{base}_{nm}.csv"))

    rows = []
    for vid, MM in (("original", M0), ("test", M)):
        for v in ("raw", "provided", "final"):
            rows.append({"video": vid, "version": v, **MM[v]})
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(TAB, "e10_summary.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(summ.set_index(["video", "version"]).T.round(3).to_string())
    reach = arm_info["reach_L"][w_arm > 0], arm_info["reach_R"][w_arm > 0]
    print("IK unreachable L/R % (weighted frames):", [round((~r).mean() * 100, 2) if len(r) else None for r in reach])

    # 참고 분석: E1 방식으로 다시 잰 g (결정에는 쓰지 않음)
    g_test = float(C["reps"].g_est_hip_mps2.mean())
    final_g, *_ = final_pipeline(C, g=g_test)
    mg = evaluate(final_g, C)
    gref = pd.DataFrame([
        {"g": G_FIXED, "source": "fixed (original video, E3)", "apex_rise_m": M["final"]["apex_rise_m"],
         "apex_2d_m": M["final"]["apex_rise_2d_m"], "apex_err_pct": M["final"]["apex_err_pct"],
         "air_foot_rmse_m": M["final"]["air_foot_rmse_m"]},
        {"g": g_test, "source": "re-estimated on test video (E1 method, reference only)", "apex_rise_m": mg["apex_rise_m"],
         "apex_2d_m": mg["apex_rise_2d_m"], "apex_err_pct": mg["apex_err_pct"], "air_foot_rmse_m": mg["air_foot_rmse_m"]},
    ])
    gref["g_per_rep"] = ", ".join(f"{x:.2f}" for x in C["reps"].g_est_hip_mps2)
    gref.to_csv(os.path.join(TAB, "e10_g_reference.csv"), index=False)
    print(gref.round(3).to_string(index=False))

    # 진단: 최고점 오차 분해 (파이프라인은 바꾸지 않음)
    t0_final, *_ = final_pipeline(C0)
    dec = pd.concat([apex_decomposition(C0, t0_final, "original"), apex_decomposition(C, final, "test")])
    dec.to_csv(os.path.join(TAB, "e10_apex_decomposition.csv"), index=False)
    print(dec.round(3).to_string(index=False))

    fig_labels(C, base); fig_contact_sheet(C); fig_timeseries(C, target, final); fig_apex(C, target, final)
    print("saved: data/processed/test/, tables/e10_*.csv, figures/e10_*.png")


def apex_decomposition(C, s, name):
    """최고점 골반 상승 = 가장 낮은 발 높이 + (골반 − 가장 낮은 발 거리)의 서 있을 때 대비 변화.
    2D(px → m, 골반폭 환산)와 최종 3D를 같은 식으로 나눠, 오차가 점프 복원(발 높이) 쪽인지 자세(골반–발 거리) 쪽인지 본다."""
    st, R = C["stand_ref"], C["reps"]
    APEX = R.apex_f.values.astype(int)
    pf2d = C["hip2d"] - C["clear"]; pf3d = pel(s) - lowfoot(s)
    pf2d_rel, pf3d_rel = pf2d - np.median(pf2d[st]), pf3d - np.median(pf3d[st])
    ref_pel = C["hip2d"] - np.median(C["hip2d"][st]); P = pel(s); Pn = P - np.median(P[st])
    g_idx = np.flatnonzero(C["ground"])
    deep = g_idx[np.argmin(ref_pel[g_idx])]           # 2D에서 가장 깊게 앉은 땅 프레임
    return pd.DataFrame([{
        "video": name,
        "apex_rise_2d_m": ref_pel[APEX].mean(), "apex_rise_final_m": Pn[APEX].mean(),
        "apex_foot_2d_m": C["clear"][APEX].mean(), "apex_foot_final_m": lowfoot(s)[APEX].mean(),
        "apex_pelvis_foot_change_2d_m": pf2d_rel[APEX].mean(), "apex_pelvis_foot_change_final_m": pf3d_rel[APEX].mean(),
        "stand_pelvis_height_2d_m": np.median(C["hip2d"][st]), "stand_pelvis_height_3d_m": np.median(P[st]),
        "deepest_squat_2d_m": ref_pel[deep], "deepest_squat_final_m": Pn[deep], "deepest_frame": int(deep),
        "hip_width_px_median": float(np.median(C["labels"].scale_px)), "image_height_px": C["H"],
        "airtime_frames_mean": float(R.n_air_frames.mean()), "airtime_s_mean": float(R.n_air_frames.mean() / C["FPS"]),
        "ballistic_h_from_airtime_m": float(np.mean([G_FIXED * (t1 - t0) ** 2 / 8 for t0, t1 in C["TIMES"]])),
    }])


if __name__ == "__main__":
    main()
