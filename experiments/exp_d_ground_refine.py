"""실험 D (E4): H8 바닥값 foot_y 저역통과 / H9 바닥 기준 변경 / 최종 결합.

점프 복원은 E3 기본 설정으로 고정: 탄도 포물선, 골반 기준, t0/t1 = 2D 발 높이 θ(땅 중앙값+3σ) 통과 보간, g = 8.156, target 시작점.

실행 (프로젝트 루트에서):  python scripts/exp_d_ground_refine.py
출력: data/output/tables/e4_*.csv, data/output/figures/e4_*.png,
      data/processed/<base>_refined_e4.npy / .csv
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, create_height_corrected_target, recover_jump_ballistic, airborne_segments,
    contact_times_from_clearance, ground_correct, lowpass_1d, refine_sequence, export_unity_csv)
from experiments.experimental_methods import (  # noqa: E402
    estimate_floor_rotation, rotate_sequence, right_foot_bias, shift_joints_y)

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
PROC = os.path.join(ROOT, "data", "processed")

z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"]); DT = 1 / FPS
raw = load_raw_keypoints(NPZ)
target = create_height_corrected_target(raw)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
T = len(raw); t = np.arange(T) / FPS
state, rep_id = lab.state.values, lab.rep.values
air = state == "airborne"; prep = state == "prep"
hip2d = lab.hip_height_m.values; clear = lab.clearance_min_m.values
G_SKEL = float(reps.g_est_hip_mps2.mean())

# E3 기본 설정: 이륙·착지 시각
gnd_c = clear[~air]
THETA = np.median(gnd_c) + 3 * 1.4826 * np.median(np.abs(gnd_c - np.median(gnd_c)))
TIMES = contact_times_from_clearance(clear, air, FPS, THETA)
eval_mask = air.copy()
for t0_, t1_ in TIMES:
    eval_mask |= (t > t0_) & (t < t1_)
ground = ~eval_mask                       # 점프 복원이 건드리지 않는 프레임
eval_segs = airborne_segments(eval_mask)

# 정지 프레임 (E1 보완): prep + 쉬는 구간 중심부
since = np.full(T, np.inf); until = np.full(T, np.inf)
for f in range(T):
    p_ = reps[reps.end_f < f]; n_ = reps[reps.start_f > f]
    if len(p_): since[f] = (f - p_.end_f.max()) / FPS
    if len(n_): until[f] = (n_.start_f.min() - f) / FPS
quiet = prep | ((state == "ground") & (rep_id == 0) & (since > 0.3) & (until > 0.3))

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
ref_pel = hip2d - np.median(hip2d[prep])
HEAD, ARMS = list(range(0, 11)), list(range(11, 23))
BONES = {"shank_L 25-27": (25, 27), "shank_R 26-28": (26, 28),
         "heel-ankle_L 27-29": (27, 29), "heel-ankle_R 28-30": (28, 30),
         "heel-toe_L 29-31": (29, 31), "heel-toe_R 30-32": (30, 32),
         "ankle-toe_L 27-31": (27, 31), "ankle-toe_R 28-32": (28, 32)}


def acc1(y):
    a = np.full_like(y, np.nan, dtype=float)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


ACC_RAW = acc1(raw)
RAW_HEAD_Q = np.nanmean(np.abs(ACC_RAW[quiet][:, HEAD, 1]))
RAW_ARMS_Q = np.nanmean(np.abs(ACC_RAW[quiet][:, ARMS, 1]))
SQ_2D = [ref_pel[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()]


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x, ddof=1):.3f}"


def evaluate(seq):
    """E1–E3 지표를 한 번에 (땅 = 점프 복원이 안 건드린 프레임)"""
    A = acc1(seq)
    P = pel(seq); Pn = P - np.median(P[prep]); LF = lowfoot(seq)
    out = {
        "jitter_head_ratio_quiet": np.nanmean(np.abs(A[quiet][:, HEAD, 1])) / RAW_HEAD_Q,
        "jitter_arms_ratio_quiet": np.nanmean(np.abs(A[quiet][:, ARMS, 1])) / RAW_ARMS_Q,
        "ground_pelvis_rmse_m": np.sqrt(np.mean((Pn[ground] - ref_pel[ground]) ** 2)),
        "ground_lowfoot_median_cm": np.median(LF[ground]) * 100,
        "ground_lowfoot_p95_cm": np.percentile(LF[ground], 95) * 100,
        "below_floor_ratio_any_joint": float(np.mean(seq[:, :, 1].min(axis=1) < -0.01)),   # 1 cm 여유
        "below_floor_ratio_ground_feet": float(np.mean(seq[ground][:, 29:33, 1].min(axis=1) < -0.01)),
        "min_y_cm": seq[:, :, 1].min() * 100,
    }
    sq = [Pn[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()]
    out["squat_depth_m"] = np.mean(sq)
    out["squat_depth_err_vs_2d_m"] = np.mean(np.array(sq) - np.array(SQ_2D))
    fr, ap, tl, ll, = [], [], [], []
    for (s, e), (es, ee) in zip(airborne_segments(air), eval_segs):
        w = np.arange(es, ee + 1)
        fr.append(np.sqrt(np.mean((LF[w] - clear[w]) ** 2))); ap.append(LF[w].max() - clear[w].max())
        aP = acc1(P)
        tl.append(np.nansum(np.abs(aP[s - 3:s + 4])) * DT); ll.append(np.nansum(np.abs(aP[e - 2:e + 5])) * DT)
    out.update({"air_foot_rmse_m": np.mean(fr), "air_apex_foot_err_m": np.mean(ap),
                "air_pelvis_rmse_vs_2d_m": np.sqrt(np.mean((Pn[eval_mask] - ref_pel[eval_mask]) ** 2)),
                "takeoff_total_abs_dv": np.mean(tl), "landing_total_abs_dv": np.mean(ll),
                "air_nose_jerk_rms": np.sqrt(np.nanmean((np.diff(acc1(seq[:, 0, 1])) / DT)[eval_mask[:-1]] ** 2))})
    # 땅 구간 발 관절별 높이 (좌우)
    for j, nm in [(29, "L_heel"), (30, "R_heel"), (31, "L_toe"), (32, "R_toe")]:
        out[f"ground_{nm}_cm"] = np.median(seq[ground, j, 1]) * 100
    out["toe_R_minus_L_cm"] = out["ground_R_toe_cm"] - out["ground_L_toe_cm"]
    out["heel_R_minus_L_cm"] = out["ground_R_heel_cm"] - out["ground_L_heel_cm"]
    for bn, (a_, b_) in BONES.items():
        L0 = np.linalg.norm(raw[:, a_] - raw[:, b_], axis=1); L1 = np.linalg.norm(seq[:, a_] - seq[:, b_], axis=1)
        out[f"bone_change_%_{bn}"] = np.median((L1 - L0) / L0) * 100
    return out


# 기준 시퀀스
base_tgt, _ = ground_correct(raw, "min_toe", clamp=False)
E3_DEFAULT = recover_jump_ballistic(base_tgt, None, FPS, G_SKEL, times=TIMES)[0]
results = {"raw": evaluate(raw), "target (provided)": evaluate(target), "E3 default": evaluate(E3_DEFAULT)}

# =====================================================================
# H8: foot_y 저역통과 (관절은 건드리지 않음)
# =====================================================================
grid = [("none", None, None)]
grid += [("ma", w, None) for w in [3, 5, 7, 9, 11, 15, 21]]
grid += [("savgol", w, 2) for w in [5, 7, 9, 11, 15, 21, 31]]
grid += [("savgol", w, 3) for w in [7, 9, 11, 15, 21, 31]]
h8_rows = []
for mode in ["ground-segments", "global"]:
    fmask = ground if mode == "ground-segments" else None
    for method, w, order in grid:
        for fs in [False, True]:
            if method == "none" and (mode == "global" or fs):
                continue
            ff = None if method == "none" else dict(method=method, window=w, order=order or 2)
            seq = refine_sequence(raw, TIMES, FPS, G_SKEL, ref="min_toe", foot_filter=ff, filter_mask=fmask, floor_safe=fs)
            r = evaluate(seq)
            r.update({"filter": method, "window": w, "order": order, "mode": mode, "floor_safe": fs,
                      "window_s": (w / FPS) if w else 0})
            h8_rows.append(r)
h8 = pd.DataFrame(h8_rows)
base = h8[(h8["filter"] == "none")].iloc[0]
h8["squat_depth_change_cm"] = (h8.squat_depth_m - base.squat_depth_m) * 100
base = h8[(h8["filter"] == "none")].iloc[0]
h8.to_csv(os.path.join(TAB, "e4_h8_filter_grid.csv"), index=False)

# 선택 규칙(결과 보기 전에 정함):
#  1) 머리 배율 ≤ 1.2  2) 스쿼트 깊이 변화 |Δ| ≤ 1 cm  3) 땅 골반 RMSE ≤ 기준+0.002  4) 공중 발 RMSE ≤ 기준+0.002
#  만족하는 것 중 머리 배율이 가장 낮은 설정. 없으면 조건 1을 빼고 같은 방식.
#  (첫 실행: h8.mode 가 DataFrame.mode 메서드를 가리키는 버그로 후보가 0개 → h8["mode"]로 수정)
# 2단계(결과를 본 뒤 추가, EXPERIMENTS.md에 명시): 1단계 선택이 E1–E3 지표 '바닥 아래 비율 0'을 깨므로
#  5) 바닥 아래 비율(땅, 1 cm 여유) = 0 을 추가 → floor_safe 변형 중에서 같은 규칙으로 선택.
def select(df):
    ok = df[(df.squat_depth_change_cm.abs() <= 1.0) &
            (df.ground_pelvis_rmse_m <= base.ground_pelvis_rmse_m + 0.002) &
            (df.air_foot_rmse_m <= base.air_foot_rmse_m + 0.002)]
    ok1 = ok[ok.jitter_head_ratio_quiet <= 1.2]
    return (ok1 if len(ok1) else ok).sort_values("jitter_head_ratio_quiet").iloc[0], bool(len(ok1))


seg_only = h8[(h8["filter"] != "none") & (h8["mode"] == "ground-segments")]
chosen_stage1, H8_RULE_MET = select(seg_only[~seg_only.floor_safe])
chosen, _ = select(seg_only[seg_only.floor_safe & (seg_only.below_floor_ratio_ground_feet == 0)])
to_ff = lambda r: dict(method=r["filter"], window=int(r["window"]), order=int(r["order"]) if r["filter"] == "savgol" else 2)
H8_STAGE1 = to_ff(chosen_stage1)
H8_FILTER = to_ff(chosen)

# =====================================================================
# H9: 바닥 기준
# =====================================================================
R_floor, floor_info = estimate_floor_rotation(raw, quiet)
b_R = right_foot_bias(raw, quiet)
H9_CONFIGS = {
    "(1) min of toes (current)": dict(ref="min_toe"),
    "(2) mean of toes": dict(ref="mean_toe"),
    "(3) median of 4 foot joints": dict(ref="median_foot4"),
    "(4a) right bias −b_R on 30,32": dict(ref="min_toe", right_bias=b_R, right_joints=(30, 32)),
    "(4b) right bias −b_R on 28,30,32": dict(ref="min_toe", right_bias=b_R, right_joints=(28, 30, 32)),
    "(5) floor-plane leveling (rotation)": dict(ref="min_toe", floor_R=R_floor),
    "(5b) leveling + median of 4": dict(ref="median_foot4", floor_R=R_floor),
}
h9_rows = []
for name, kw in H9_CONFIGS.items():
    seq = refine_sequence(raw, TIMES, FPS, G_SKEL, **kw)
    r = evaluate(seq); r["config"] = name
    h9_rows.append(r)
h9 = pd.DataFrame(h9_rows)
h9.to_csv(os.path.join(TAB, "e4_h9_ground_reference.csv"), index=False)

# =====================================================================
# 최종 결합 (채택한 것만) — 채택 여부는 아래 출력과 EXPERIMENTS.md E4 근거 참고
# =====================================================================
# 채택: E3 점프 복원 + H8(foot_y Savitzky–Golay, 땅 구간별, floor-safe).  H9는 미채택(E4 근거) → 비교용 행만 계산
FINAL = dict(ref="min_toe", foot_filter=H8_FILTER, filter_mask=ground, floor_safe=True)
results["E4 final + H9(5) [not adopted]"] = evaluate(refine_sequence(raw, TIMES, FPS, G_SKEL, floor_R=R_floor, **FINAL))
# 진단: 회전이 jitter를 키우는 이유 — 축별 노이즈 (정지 프레임 평균 |a|, m/s²)
axis_noise = pd.DataFrame({ax_: {f"joint {j}": np.nanmean(np.abs(ACC_RAW[quiet][:, j, k])) for j in [0, 31, 32]}
                           for k, ax_ in enumerate(["x", "y", "z"])})
axis_noise.to_csv(os.path.join(TAB, "e4_axis_noise_quiet.csv"))
final = refine_sequence(raw, TIMES, FPS, G_SKEL, **FINAL)
results["E4 H8 stage1 (no floor-safe)"] = evaluate(refine_sequence(raw, TIMES, FPS, G_SKEL, foot_filter=H8_STAGE1, filter_mask=ground))
results["E4 H8 only (floor-safe)"] = evaluate(refine_sequence(raw, TIMES, FPS, G_SKEL, foot_filter=H8_FILTER, filter_mask=ground, floor_safe=True))
results["E4 H9(5) only"] = evaluate(refine_sequence(raw, TIMES, FPS, G_SKEL, floor_R=R_floor))
results["E4 final"] = evaluate(final)
comp = pd.DataFrame(results).T
comp.to_csv(os.path.join(TAB, "e4_final_comparison.csv"))

os.makedirs(PROC, exist_ok=True)
np.save(os.path.join(PROC, f"{NAME}_refined_e4.npy"), final)
export_unity_csv(final, os.path.join(PROC, f"{NAME}_refined_e4.csv"))
pd.Series({"theta_cm": THETA * 100, "g": G_SKEL, "times": str([(round(a * FPS, 2), round(b * FPS, 2)) for a, b in TIMES]),
           "floor_tilt_deg": floor_info["tilt_deg"], "floor_slope_dy_dx": floor_info["slope_dy_dx"],
           "floor_slope_dy_dz": floor_info["slope_dy_dz"], "floor_plane_resid_rms_cm": floor_info["plane_resid_rms_m"] * 100,
           "right_bias_cm": b_R * 100, "h8_filter_stage1": str(H8_STAGE1), "h8_filter_final(floor_safe)": str(H8_FILTER), "h8_rule_met(head<=1.2)": H8_RULE_MET,
           "R_floor": str(np.round(R_floor, 5).tolist())}).to_csv(os.path.join(TAB, "e4_final_settings.csv"))

# =====================================================================
# 그림
# =====================================================================
seg_df = h8[(h8["mode"] == "ground-segments") & ~h8.floor_safe]
fig, ax = plt.subplots(1, 4, figsize=(19, 4.5))
for (meth, order), c in [(("ma", None), "C0"), (("savgol", 2), "C1"), (("savgol", 3), "C2")]:
    d = seg_df[(seg_df["filter"] == meth) & ((seg_df.order == order) if order else seg_df.order.isna())].sort_values("window")
    lbl = "moving average" if meth == "ma" else f"Savitzky–Golay (order {order})"
    for a_, m in zip(ax, ["jitter_head_ratio_quiet", "squat_depth_change_cm", "ground_pelvis_rmse_m", "air_foot_rmse_m"]):
        a_.plot(d.window, d[m], "o-", color=c, label=lbl)
for a_, m, ttl in zip(ax, ["jitter_head_ratio_quiet", "squat_depth_change_cm", "ground_pelvis_rmse_m", "air_foot_rmse_m"],
                      ["(a) head jitter ratio (quiet)", "(b) squat depth change [cm]", "(c) ground pelvis RMSE vs 2D [m]",
                       "(d) airborne foot RMSE [m]"]):
    a_.axhline(base[m], color="k", ls=":", lw=1, label="no filter")
    a_.set_xlabel("window [frames]"); a_.set_title(ttl, fontsize=10); a_.grid(alpha=0.3)
ax[0].axhline(1.2, color="r", ls="--", lw=1, label="goal ×1.2")
ax[0].legend(fontsize=7)
fig.suptitle(f"E4-H8: low-pass on foot_y only (per ground segment). chosen: {H8_FILTER}", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e4_h8_filter_grid.png"), dpi=105); plt.close(fig)

fy0 = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
fy1 = np.minimum(lowpass_1d(fy0, mask=ground, **H8_FILTER), fy0)
fig, ax = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
ax[0].plot(t, fy0 * 100, "C7", lw=1, label="foot_y (min toe, raw)")
ax[0].plot(t, fy1 * 100, "C3", lw=1.5, label=f"foot_y filtered {H8_FILTER['method']} w={H8_FILTER['window']}")
ax[0].set_ylabel("cm"); ax[0].legend(fontsize=8); ax[0].set_title("(a) subtracted ground offset foot_y")
hd0 = acc1(E3_DEFAULT[:, 0, 1]); hd1 = acc1(final[:, 0, 1])
ax[1].plot(t, hd0, "C7", lw=1, label="E3 default nose a_y"); ax[1].plot(t, hd1, "C3", lw=1, label="E4 final nose a_y")
ax[1].set_ylim(-40, 40); ax[1].set_ylabel("m/s²"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8)
ax[1].set_title("(b) nose vertical acceleration")
for a_ in ax:
    for s, e in eval_segs:
        a_.axvspan(t[s], t[e], color="#9ecae1", alpha=0.4, lw=0)
    for s, e in airborne_segments(quiet):
        a_.axvspan(t[s], t[e], color="#c7e9c0", alpha=0.5, lw=0)
    a_.grid(alpha=0.3)
fig.suptitle("blue = airborne (E3 windows), green = quiet frames used for jitter", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e4_h8_foot_y.png"), dpi=105); plt.close(fig)

# H9: 발 높이 좌우 + 뼈 길이
fig, ax = plt.subplots(1, 3, figsize=(18, 5))
names = h9.config.tolist(); x = np.arange(len(names))
for k, (col, lbl) in enumerate([("ground_L_toe_cm", "L toe 31"), ("ground_R_toe_cm", "R toe 32"),
                                ("ground_L_heel_cm", "L heel 29"), ("ground_R_heel_cm", "R heel 30")]):
    ax[0].bar(x + (k - 1.5) * 0.2, h9[col], 0.2, label=lbl)
ax[0].axhline(0, color="k", lw=0.8); ax[0].set_xticks(x); ax[0].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
ax[0].set_ylabel("median height on ground [cm]"); ax[0].legend(fontsize=7); ax[0].set_title("(a) foot joint heights (ground frames)")
ax[1].bar(x, h9.below_floor_ratio_ground_feet * 100, color="C3"); ax[1].set_xticks(x)
ax[1].set_xticklabels(names, rotation=30, ha="right", fontsize=7); ax[1].set_ylabel("% ground frames, foot < −1 cm")
ax[1].set_title("(b) below-floor ratio")
bcols = [c for c in h9.columns if c.startswith("bone_change_%")]
for k, c in enumerate(bcols):
    ax[2].bar(x + (k - len(bcols) / 2) * 0.1, h9[c], 0.1, label=c.replace("bone_change_%_", ""))
ax[2].set_xticks(x); ax[2].set_xticklabels(names, rotation=30, ha="right", fontsize=7)
ax[2].set_ylabel("median bone length change vs raw [%]"); ax[2].legend(fontsize=6, ncol=2); ax[2].set_title("(c) side effect: bone lengths")
for a_ in ax:
    a_.grid(alpha=0.3, axis="y")
fig.suptitle(f"E4-H9 ground reference (floor tilt {floor_info['tilt_deg']:.1f}°, right bias {b_R*100:.1f} cm)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e4_h9_ground_reference.png"), dpi=105); plt.close(fig)

# 최종: 서 있는 프레임 스켈레톤 (정면 x–y, 측면 z–y) E3 기본 vs E4 최종
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402
f_q = int(np.flatnonzero(prep)[len(np.flatnonzero(prep)) // 2])
f_a = int(reps.apex_f.iloc[1])
leveled = refine_sequence(raw, TIMES, FPS, G_SKEL, floor_R=R_floor, **FINAL)
fig, ax = plt.subplots(1, 3, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})
for k, (seq, col, nm) in enumerate([(final, "C0", "E4 final (min toe)"), (leveled, "C3", "+ H9(5) leveling [not adopted]")]):
    for v, (i0, i1, vn) in enumerate([(0, 1, "front x–y"), (2, 1, "side z–y")]):
        a_ = ax[v]; p = seq[f_q].copy(); p[:, i0] += (k - 0.5) * 0.6
        for j1, j2 in POSE_CONNECTIONS:
            a_.plot([p[j1, i0], p[j2, i0]], [p[j1, i1], p[j2, i1]], color=col, lw=2)
        a_.scatter(p[[29, 31], i0], p[[29, 31], i1], s=25, color=col, marker="o", zorder=3)
        a_.scatter(p[[30, 32], i0], p[[30, 32], i1], s=40, color=col, marker="^", zorder=3)
        a_.text(p[:, i0].mean(), 2.05, nm, ha="center", fontsize=8, color=col)
        a_.axhline(0, color="k", lw=1); a_.set_aspect("equal"); a_.grid(alpha=0.3)
        a_.set_title(f"standing f={f_q} ({vn}); ● = L heel/toe, ▲ = R heel/toe", fontsize=9); a_.set_ylim(-0.1, 2.15)
for a_ in ax[:2]:
    a_.set_xlim(-0.75, 0.75)
zoom = ax[2]
for seq, col, nm in [(final, "C0", "E4 final"), (leveled, "C3", "+ leveling")]:
    zoom.plot(t, seq[:, 32, 1] * 100, color=col, lw=1.2, label=f"{nm}: R toe 32")
    zoom.plot(t, seq[:, 31, 1] * 100, color=col, lw=1.2, ls="--", label=f"{nm}: L toe 31")
zoom.set_xlim(0, t[reps.start_f.min()] + 0.5); zoom.set_ylim(-3, 10); zoom.axhline(0, color="k", lw=0.8)
zoom.set_xlabel("time [s]"); zoom.set_ylabel("toe height [cm]"); zoom.legend(fontsize=7); zoom.grid(alpha=0.3)
zoom.set_title("toe heights during prep", fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e4_final_skeleton.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_colwidth", 38)
print(f"theta={THETA*100:.2f} cm, times(frames)={[(round(a*FPS,2), round(b*FPS,2)) for a,b in TIMES]}")
print(f"floor: {floor_info}, right bias {b_R*100:.2f} cm")
cols8 = ["mode", "floor_safe", "filter", "window", "order", "jitter_head_ratio_quiet", "jitter_arms_ratio_quiet", "squat_depth_change_cm",
         "ground_pelvis_rmse_m", "ground_lowfoot_median_cm", "ground_lowfoot_p95_cm", "below_floor_ratio_ground_feet",
         "air_foot_rmse_m", "air_apex_foot_err_m", "takeoff_total_abs_dv", "landing_total_abs_dv", "air_nose_jerk_rms"]
print("\n[H8 grid]\n", h8[cols8].round(4).to_string(index=False))
print("\nchosen H8 stage1:", H8_STAGE1, " final (floor-safe):", H8_FILTER, " rule (head<=1.2) met:", H8_RULE_MET)
cols9 = ["config", "ground_L_toe_cm", "ground_R_toe_cm", "ground_L_heel_cm", "ground_R_heel_cm", "toe_R_minus_L_cm",
         "heel_R_minus_L_cm", "below_floor_ratio_ground_feet", "min_y_cm", "jitter_head_ratio_quiet", "ground_pelvis_rmse_m",
         "squat_depth_err_vs_2d_m", "air_foot_rmse_m", "air_apex_foot_err_m"] + [c for c in h9.columns if c.startswith("bone_change")]
print("\n[H9]\n", h9[cols9].round(3).T.to_string())
print("\n[final comparison]\n", comp.round(4).T.to_string())
print("\n[axis noise quiet |a| m/s²]\n", axis_noise.round(2).to_string())
print("\n[H8 chosen rows]\n", h8[(h8["mode"] == "ground-segments") & (h8["filter"] == "savgol") & (h8.window.isin([7, 11])) & (h8.order == 3)][cols8].round(4).to_string(index=False))
