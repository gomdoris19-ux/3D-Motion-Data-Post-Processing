"""실험 F (E6): E4 vs E5 — 스켈레톤과 독립적인 증거로 판단.

H19: 영상 배경의 직선(Canny + HoughLinesP, 사람 영역 마스킹)으로 카메라 roll(및 소실점 pitch) 측정
H16: 측정한 roll만큼 2D 좌표를 돌린 '중력 기준' 2D 높이로 E4, E5 재평가 (라벨은 그대로)
H20: 스쿼트 하강 중 오른발이 뜨는 원인 진단 (고치지 않음)
결정: EXPERIMENTS.md E6 '사전 판단 규칙'

실행 (프로젝트 루트에서):  python scripts/exp_f_camera_roll.py
출력: data/output/tables/e6_*.csv, e6_decision.json, data/output/figures/e6_*.png,
      data/processed/<base>_refined_final.npy/.csv
"""
import os
import sys
import json

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, airborne_segments, contact_times_from_clearance, export_unity_csv)

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
PROC = os.path.join(ROOT, "data", "processed")
E5_ROLL = 7.27
RNG = np.random.default_rng(0)

z_ = np.load(NPZ, allow_pickle=True)
FPS = float(z_["fps"]); DT = 1 / FPS
IMG = z_["image"][..., :2]; VIS = z_["world"][..., 3]
W, H = int(z_["width"]), int(z_["height"]); CX, CY = W / 2, H / 2
raw = load_raw_keypoints(NPZ)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
E1S = json.load(open(os.path.join(TAB, "e1_summary.json"), encoding="utf-8"))
M_PER_UNIT = float(E1S["m_per_unit"])
T = len(raw); t = np.arange(T) / FPS
state, rep_id = lab.state.values, lab.rep.values
air = state == "airborne"; prep = state == "prep"
E4 = np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy"))
E5 = np.load(os.path.join(PROC, f"{NAME}_refined_e5.npy"))
SEQS = {"E4": E4, "E5": E5}


def wmedian(x, w):
    o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]
    c = np.cumsum(w)
    return float(x[np.searchsorted(c, c[-1] / 2)])


# =====================================================================
# H19-1: 배경 직선 검출
# =====================================================================
FRAMES = np.linspace(5, T - 6, 24).astype(int)
cap = cv2.VideoCapture(VIDEO)
recs, frame_cache = [], {}
for f in FRAMES:
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, img = cap.read()
    gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    p = IMG[f]
    x0, x1 = int(max(0, p[:, 0].min() - 90)), int(min(W, p[:, 0].max() + 90))
    y0, y1 = int(max(0, p[:, 1].min() - 170)), int(min(H, p[:, 1].max() + 70))
    edges[y0:y1, x0:x1] = 0                                    # 사람 영역 마스킹 (2D 관절 bbox + 여유)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=60, minLineLength=100, maxLineGap=8)
    frame_cache[int(f)] = (img, (x0, y0, x1, y1), [] if lines is None else lines[:, 0, :])
    if lines is None:
        continue
    for xa, ya, xb, yb in lines[:, 0, :]:
        dX, dY = xb - xa, -(yb - ya)                           # 위쪽이 + 인 좌표
        L = float(np.hypot(dX, dY))
        if dY < 0:
            dX, dY = -dX, -dY
        phi = np.degrees(np.arctan2(dX, dY))                   # 수직선 기울기 (위로 갈수록 오른쪽 = +)
        hx, hy = (dX, dY) if dX >= 0 else (-dX, -dY)
        th = np.degrees(np.arctan2(hy, hx))                    # 수평선 기울기 (오른쪽으로 갈수록 위 = +)
        recs.append({"frame": int(f), "xa": xa, "ya": ya, "xb": xb, "yb": yb, "len": L, "phi_v": phi, "theta_h": th,
                     "xmid": (xa + xb) / 2, "ymid": (ya + yb) / 2,
                     "kind": "vertical" if abs(phi) <= 25 else ("horizontal" if abs(th) <= 15 else "other")})
cap.release()
lines = pd.DataFrame(recs)
lines.to_csv(os.path.join(TAB, "e6_lines.csv"), index=False)
V = lines[lines.kind == "vertical"]; Hh = lines[lines.kind == "horizontal"]


def boot_frames(df, stat, n=2000):
    fr = df.frame.unique(); out = []
    for _ in range(n):
        pick = RNG.choice(fr, len(fr), replace=True)
        d = pd.concat([df[df.frame == q] for q in pick])
        out.append(stat(d))
    return np.percentile(out, [2.5, 97.5])


phi_bg = wmedian(V.phi_v, V.len)
ci_frames = boot_frames(V, lambda d: wmedian(d.phi_v, d.len))
li = np.arange(len(V)); bl = [wmedian(V.phi_v.values[s], V.len.values[s]) for s in (RNG.choice(li, len(li)) for _ in range(2000))]
ci_lines = np.percentile(bl, [2.5, 97.5])
per_frame = pd.Series({f: wmedian(d.phi_v, d.len) for f, d in V.groupby("frame")})
roll_h = -wmedian(Hh.theta_h, Hh.len) if len(Hh) else np.nan        # 수평선이 오른쪽으로 내려가면(θ<0) 수직선은 오른쪽으로 기움
ci_h = boot_frames(Hh, lambda d: -wmedian(d.theta_h, d.len)) if len(Hh) > 5 else [np.nan, np.nan]


# 소실점 (수직선): 동차 좌표 직선 l = p1 × p2 를 길이 가중으로 모아 SVD 최소 특이벡터
def vanishing_point(df):
    Ls = []
    for r in df.itertuples():
        p1 = np.array([r.xa - CX, -(r.ya - CY), 1.0]); p2 = np.array([r.xb - CX, -(r.yb - CY), 1.0])
        l = np.cross(p1, p2); l /= np.linalg.norm(l[:2])
        Ls.append(l * np.sqrt(r.len))
    _, _, vt = np.linalg.svd(np.array(Ls))
    return vt[-1]


def vp_angles(v, f_px):
    X, Y, w = v
    if abs(w) < 1e-12:
        dX, dY = X, Y; d = np.inf
    else:
        dX, dY = X / w, Y / w; d = np.hypot(dX, dY)
    up = dY >= 0
    roll = np.degrees(np.arctan2(dX if up else -dX, dY if up else -dY))
    pitch = np.degrees(np.arctan2(f_px, d)) * (1 if up else -1) if np.isfinite(d) else 0.0   # + = 위로 올려다봄
    return roll, pitch, d, up


F_RANGE = {"HFOV 75° (f=704 px)": (W / 2) / np.tan(np.radians(37.5)), "HFOV 65° (f=848 px)": (W / 2) / np.tan(np.radians(32.5))}
vp = vanishing_point(V)
vp_rows = []
for nm, fpx in F_RANGE.items():
    rr, pp, d, up = vp_angles(vp, fpx)
    bs = []
    fr = V.frame.unique()
    for _ in range(500):
        pick = RNG.choice(fr, len(fr), replace=True)
        bs.append(vp_angles(vanishing_point(pd.concat([V[V.frame == q] for q in pick])), fpx)[:2])
    bs = np.array(bs)
    vp_rows.append({"focal": nm, "f_px": fpx, "vp_distance_px": d, "vp_above_center": up, "roll_vp_deg": rr,
                    "roll_vp_CI": f"[{np.percentile(bs[:, 0], 2.5):.2f}, {np.percentile(bs[:, 0], 97.5):.2f}]",
                    "pitch_deg (+ = looking up)": pp,
                    "pitch_CI": f"[{np.percentile(bs[:, 1], 2.5):.2f}, {np.percentile(bs[:, 1], 97.5):.2f}]"})
vp_df = pd.DataFrame(vp_rows)

roll_summary = {
    "n_vertical_lines": int(len(V)), "n_frames_with_vertical": int(V.frame.nunique()),
    "phi_bg_deg (weighted median)": phi_bg, "CI95_frame_bootstrap": list(ci_frames), "CI95_line_bootstrap": list(ci_lines),
    "per_frame_median_sd_deg": float(per_frame.std(ddof=1)), "per_frame_median_range": [float(per_frame.min()), float(per_frame.max())],
    "n_horizontal_lines": int(len(Hh)), "roll_from_horizontal_deg": roll_h, "CI95_horizontal": list(ci_h),
}
# 같은 구조물이 매 프레임 반복 검출되므로, x 위치(60 px 단위)로 묶어 독립 구조물별 기울기를 따로 봄
V = V.assign(struct=(V.xmid // 60).astype(int))
struct = pd.DataFrame([{"x_px": f"{int(k) * 60}-{int(k) * 60 + 60}", "n_lines": len(d), "n_frames": d.frame.nunique(),
                        "total_len_px": d.len.sum(), "tilt_deg": wmedian(d.phi_v, d.len)} for k, d in V.groupby("struct")])
struct.to_csv(os.path.join(TAB, "e6_vertical_structures.csv"), index=False)
main_struct = struct[struct.n_frames >= 5]
roll_summary["n_structures (x-bins, >=5 frames)"] = int(len(main_struct))
roll_summary["structure tilts (>=5 frames)"] = [round(v, 2) for v in main_struct.tilt_deg]
VALID = (roll_summary["n_vertical_lines"] >= 20 and roll_summary["n_frames_with_vertical"] >= 10
         and roll_summary["per_frame_median_sd_deg"] <= 1.0)

# =====================================================================
# H19-2: 부호 확인 (2D 어깨선 vs 3D 어깨선, 2D 몸통 vs 3D 몸통)
# =====================================================================
X2, Y2 = IMG[..., 0] - CX, -(IMG[..., 1] - CY)
sh2 = np.degrees(np.arctan2(Y2[:, 11] - Y2[:, 12], X2[:, 11] - X2[:, 12]))
sh3 = np.degrees(np.arctan2(raw[:, 11, 1] - raw[:, 12, 1], raw[:, 11, 0] - raw[:, 12, 0]))
mid = lambda A, a, b: (A[:, a] + A[:, b]) / 2
tr2 = np.degrees(np.arctan2(mid(X2, 11, 12) - mid(X2, 23, 24), mid(Y2, 11, 12) - mid(Y2, 23, 24)))
tr3 = np.degrees(np.arctan2(mid(raw[..., 0], 11, 12) - mid(raw[..., 0], 23, 24), mid(raw[..., 1], 11, 12) - mid(raw[..., 1], 23, 24)))
sign_df = pd.DataFrame([
    {"pair": "shoulder line tilt (L−R)", "2D median deg": np.median(sh2), "3D median deg": np.median(sh3),
     "pearson r": pearsonr(sh2, sh3)[0], "median(3D−2D) deg": np.median(sh3 - sh2)},
    {"pair": "trunk lean (hip→shoulder)", "2D median deg": np.median(tr2), "3D median deg": np.median(tr3),
     "pearson r": pearsonr(tr2, tr3)[0], "median(3D−2D) deg": np.median(tr3 - tr2)}])
# 사전 규칙: 상관이 음수(반대 방향)일 때만 부호를 뒤집는다.
#   (첫 실행: 'r > 0.5 모두'로 잘못 구현 → 어깨선 r=+0.22(약한 양수) 때문에 부호를 뒤집었음 → 규칙대로 수정)
SIGN_SAME = bool((sign_df["pearson r"] > 0).all())
phi_cmp = phi_bg if SIGN_SAME else -phi_bg
R1 = VALID and abs(phi_cmp - E5_ROLL) <= 2.0

# =====================================================================
# H16: 보정된 축의 2D 기준 (E1 절차 재구현)
# =====================================================================
FOOT = [29, 30, 31, 32]


def make_ref(roll_deg):
    a = np.radians(roll_deg)
    Xr = X2 * np.cos(a) - Y2 * np.sin(a); Yr = X2 * np.sin(a) + Y2 * np.cos(a)
    v = -Yr + CY
    scale_raw = np.hypot(Xr[:, 23] - Xr[:, 24], Yr[:, 23] - Yr[:, 24])
    scale = median_filter(scale_raw, size=int(round(3.0 * FPS)) | 1, mode="nearest")
    gw = int(round(4.0 * FPS)) | 1
    gv = np.stack([median_filter(v[:, j], size=gw, mode="nearest") for j in FOOT], axis=1)
    clear = ((gv - v[:, FOOT]) / scale[:, None]).min(axis=1) * M_PER_UNIT
    hipv = (v[:, 23] + v[:, 24]) / 2
    hip = (gv[:, 2:].mean(axis=1) - hipv) / scale * M_PER_UNIT
    cl_R = ((gv[:, [1, 3]] - v[:, [30, 32]]) / scale[:, None]).min(axis=1) * M_PER_UNIT
    cl_L = ((gv[:, [0, 2]] - v[:, [29, 31]]) / scale[:, None]).min(axis=1) * M_PER_UNIT
    return hip, clear, cl_R, cl_L


hip0, clear0, clR0, clL0 = make_ref(0.0)
REPRO = {"hip max |Δ| vs E1 labels (m)": float(np.abs(hip0 - lab.hip_height_m.values).max()),
         "clearance max |Δ| vs E1 labels (m)": float(np.abs(clear0 - lab.clearance_min_m.values).max())}

gc = lab.clearance_min_m.values[~air]
THETA = np.median(gc) + 3 * 1.4826 * np.median(np.abs(gc - np.median(gc)))
TIMES = contact_times_from_clearance(lab.clearance_min_m.values, air, FPS, THETA)
eval_mask = air.copy()
for t0_, t1_ in TIMES:
    eval_mask |= (t > t0_) & (t < t1_)
ground = ~eval_mask
eval_segs = airborne_segments(eval_mask)
APEX = reps.apex_f.values
pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)


def metrics(s, hip, clear):
    rp = hip - np.median(hip[prep]); P = pel(s); Pn = P - np.median(P[prep]); LF = lowfoot(s)
    sq = np.mean([Pn[r.start_f:r.takeoff_f].min() - rp[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()])
    return {"ground pelvis RMSE [m]": np.sqrt(np.mean((Pn[ground] - rp[ground]) ** 2)),
            "squat depth error [cm]": sq * 100,
            "apex rise error [cm]": np.mean(Pn[APEX] - rp[APEX]) * 100,
            "airborne foot RMSE [m]": np.mean([np.sqrt(np.mean((LF[a:b + 1] - clear[a:b + 1]) ** 2)) for a, b in eval_segs]),
            "ref apex rise [m]": np.mean(rp[APEX])}


ROLL_EVAL = phi_cmp
hipC, clearC, _, _ = make_ref(ROLL_EVAL)
ax_rows = []
for axis_name, (hp, cl) in {"original 2D axis (camera)": (hip0, clear0),
                            f"corrected 2D axis (roll {ROLL_EVAL:+.2f}°)": (hipC, clearC)}.items():
    for v in ["E4", "E5"]:
        r = metrics(SEQS[v], hp, cl); r.update({"axis": axis_name, "version": v}); ax_rows.append(r)
ax_df = pd.DataFrame(ax_rows)
c4 = ax_df[(ax_df.version == "E4") & ax_df.axis.str.startswith("corrected")].iloc[0]
c5 = ax_df[(ax_df.version == "E5") & ax_df.axis.str.startswith("corrected")].iloc[0]
R2_detail = {
    "ground pelvis RMSE": bool(c5["ground pelvis RMSE [m]"] <= c4["ground pelvis RMSE [m]"] + 0.001),
    "|squat depth error|": bool(abs(c5["squat depth error [cm]"]) <= abs(c4["squat depth error [cm]"]) + 0.3),
    "|apex rise error|": bool(abs(c5["apex rise error [cm]"]) <= abs(c4["apex rise error [cm]"]) + 0.3),
    "airborne foot RMSE": bool(c5["airborne foot RMSE [m]"] <= c4["airborne foot RMSE [m]"] + 0.001)}
R2 = all(R2_detail.values())
FINAL = "E5" if (R1 and R2) else "E4"

# 민감도: 평가 축 각도를 바꿔가며 E4, E5 비교 (결정에는 쓰지 않음)
sweep = []
for ang in np.arange(-2, 10.01, 0.5):
    hp, cl, _, _ = make_ref(ang)
    for v in ["E4", "E5"]:
        r = metrics(SEQS[v], hp, cl); r.update({"eval_roll_deg": ang, "version": v}); sweep.append(r)
sweep = pd.DataFrame(sweep)
sweep.to_csv(os.path.join(TAB, "e6_eval_axis_sweep.csv"), index=False)

# =====================================================================
# H20: 스쿼트 하강 중 오른발 뜸 진단
# =====================================================================
quiet = prep | ((state == "ground") & (rep_id == 0))
desc = np.zeros(T, bool)
for _, r in reps.iterrows():
    desc[r.start_f:r.squat_bottom_f + 1] = True
desc &= ground


def knee_angle(s, h, k, a):
    v1, v2 = s[:, h] - s[:, k], s[:, a] - s[:, k]
    return np.degrees(np.arccos(np.clip((v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1), -1, 1)))


h20_rows, h20_series = [], {}
for side, (hp_, kn, an, feet) in {"R": (24, 26, 28, [30, 32]), "L": (23, 25, 27, [29, 31])}.items():
    for v in ["E4", "E5"]:
        s = SEQS[v]
        low = s[:, feet, 1].min(axis=1)
        excess = low - np.median(low[quiet])
        zf = raw[:, feet, 2].mean(axis=1); zf = zf - np.median(zf[quiet])
        flex = 180 - knee_angle(raw, hp_, kn, an)                      # 무릎 굽힘 = 180 − 관절 각도
        vis = VIS[:, [kn, an] + feet].mean(axis=1)
        cl2d = (clR0 if side == "R" else clL0)
        row = {"side": side, "version": v, "n_frames": int(desc.sum()),
               "excess height median [cm]": np.median(excess[desc]) * 100,
               "excess height p90 [cm]": np.percentile(excess[desc], 90) * 100,
               "2D foot clearance median [cm]": np.median(cl2d[desc]) * 100,
               "2D foot clearance p90 [cm]": np.percentile(cl2d[desc], 90) * 100}
        for nm, x in [("foot z (depth)", zf), ("knee flexion", flex), ("visibility", vis), ("2D clearance", cl2d)]:
            row[f"pearson r | {nm}"] = pearsonr(excess[desc], x[desc])[0]
            row[f"spearman ρ | {nm}"] = spearmanr(excess[desc], x[desc])[0]
        h20_rows.append(row)
        if v == "E4":
            h20_series[side] = dict(excess=excess, zf=zf, flex=flex, vis=vis, cl2d=cl2d)
# 탐색적 분석 (사전 규칙 밖, 판정에 쓰지 않음): 하강 구간만이 아니라 rep 안의 모든 땅 프레임
rep_ground = (rep_id > 0) & ground
S_ = h20_series["R"]
for nm, x in [("foot z (depth)", S_["zf"]), ("knee flexion", S_["flex"]), ("visibility", S_["vis"])]:
    h20_rows.append({"side": "R", "version": "E4 [exploratory: all ground frames in reps]", "n_frames": int(rep_ground.sum()),
                     f"spearman ρ | {nm}": spearmanr(S_["excess"][rep_ground], x[rep_ground])[0],
                     f"pearson r | {nm}": pearsonr(S_["excess"][rep_ground], x[rep_ground])[0]})
h20 = pd.DataFrame(h20_rows).groupby(["side", "version"], sort=False).first().reset_index()
r4 = h20[(h20.side == "R") & (h20.version == "E4")].iloc[0]
geo = max(abs(r4["spearman ρ | foot z (depth)"]), abs(r4["spearman ρ | knee flexion"]))
H20_CONCL = ("3D depth / joint-angle estimation error" if (r4["2D foot clearance p90 [cm]"] < 1.0 and geo >= 0.5) else
             ("occlusion" if abs(r4["spearman ρ | visibility"]) >= 0.5 else "undetermined"))

# =====================================================================
# 저장
# =====================================================================
pd.DataFrame([roll_summary]).T.to_csv(os.path.join(TAB, "e6_roll_measurement.csv"), header=["value"])
vp_df.to_csv(os.path.join(TAB, "e6_vanishing_point.csv"), index=False)
sign_df.to_csv(os.path.join(TAB, "e6_sign_check.csv"), index=False)
ax_df.to_csv(os.path.join(TAB, "e6_axis_comparison.csv"), index=False)
h20.to_csv(os.path.join(TAB, "e6_h20_right_foot.csv"), index=False)
decision = {"VALID": VALID, "sign_same": SIGN_SAME, "phi_bg": phi_bg, "phi_compared": phi_cmp, "E5_roll": E5_ROLL,
            "R1": R1, "R2": R2, "R2_detail": R2_detail, "FINAL": FINAL, "H20": H20_CONCL, "repro_check": REPRO}
json.dump(decision, open(os.path.join(TAB, "e6_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False, default=float)
final_seq = SEQS[FINAL]
np.save(os.path.join(PROC, f"{NAME}_refined_final.npy"), final_seq)
export_unity_csv(final_seq, os.path.join(PROC, f"{NAME}_refined_final.csv"))

# =====================================================================
# 그림
# =====================================================================
# (1) 검출 선 오버레이 (2장)
show = [int(FRAMES[2]), int(FRAMES[len(FRAMES) // 2])]
fig, axs = plt.subplots(1, 2, figsize=(14, 12))
for a_, f in zip(axs, show):
    img, (x0, y0, x1, y1), ls = frame_cache[f]
    a_.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    a_.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="r", lw=2, ls="--"))
    d = lines[lines.frame == f]
    for r in d.itertuples():
        col = {"vertical": "#00e676", "horizontal": "#2979ff", "other": "#bdbdbd"}[r.kind]
        a_.plot([r.xa, r.xb], [r.ya, r.yb], color=col, lw=3 if r.kind != "other" else 1, alpha=0.95 if r.kind != "other" else 0.6)
    a_.set_title(f"frame {f}: green = near-vertical (used), blue = near-horizontal (cross-check)\ngray = other, red box = masked person", fontsize=10)
    a_.axis("off")
fig.suptitle(f"E6-H19 background lines (all {len(FRAMES)} frames: {len(V)} vertical, {len(Hh)} horizontal)", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(FIG, "e6_lines_overlay.png"), dpi=90); plt.close(fig)

# (2) 기울기 분포 + 프레임 일관성 + 평가축 민감도
fig, ax = plt.subplots(1, 3, figsize=(20, 5))
ax[0].hist(V.phi_v, bins=np.arange(-25, 25.5, 1), weights=V.len, color="#00a152", alpha=0.8)
ax[0].axvline(phi_bg, color="k", lw=2, label=f"weighted median {phi_bg:+.2f}°")
ax[0].axvspan(*ci_frames, color="k", alpha=0.15, label=f"95% CI (frame bootstrap) [{ci_frames[0]:+.2f}, {ci_frames[1]:+.2f}]")
ax[0].axvline(E5_ROLL if SIGN_SAME else -E5_ROLL, color="C3", ls="--", lw=2, label=f"E5 roll ({E5_ROLL}°)")
ax[0].axvspan((E5_ROLL if SIGN_SAME else -E5_ROLL) - 2, (E5_ROLL if SIGN_SAME else -E5_ROLL) + 2, color="C3", alpha=0.08, label="R1 band ±2°")
ax[0].set_xlabel("near-vertical line tilt φ [deg] (+ = leans right going up)"); ax[0].set_ylabel("total line length [px]")
ax[0].legend(fontsize=8); ax[0].set_title("(a) background vertical-line tilt")
ax[1].plot(per_frame.index / FPS, per_frame.values, "o-", color="#00a152")
ax[1].axhline(phi_bg, color="k", lw=1); ax[1].axhline(E5_ROLL if SIGN_SAME else -E5_ROLL, color="C3", ls="--")
ax[1].set_xlabel("time [s]"); ax[1].set_ylabel("per-frame median tilt [deg]")
ax[1].set_title(f"(b) frame consistency (SD {roll_summary['per_frame_median_sd_deg']:.2f}°)")
for v, c in [("E4", "#1f77b4"), ("E5", "#9467bd")]:
    d = sweep[sweep.version == v]
    ax[2].plot(d.eval_roll_deg, d["squat depth error [cm]"].abs(), "-", color=c, label=f"{v} |squat depth error| [cm]")
    ax[2].plot(d.eval_roll_deg, d["ground pelvis RMSE [m]"] * 100, "--", color=c, label=f"{v} ground pelvis RMSE [cm]")
ax[2].axvline(ROLL_EVAL, color="k", lw=1.5, label="measured roll")
ax[2].axvline(E5_ROLL, color="C3", ls="--", lw=1.5, label="E5 roll")
ax[2].set_xlabel("evaluation axis roll [deg]"); ax[2].set_ylabel("error"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) which version looks better depends on the evaluation axis")
for a_ in ax:
    a_.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e6_roll_measurement.png"), dpi=105); plt.close(fig)

# (3) H20
fig, axs = plt.subplots(2, len(reps), figsize=(4.4 * len(reps), 7.5), sharey="row")
S = h20_series["R"]
for i, (_, r) in enumerate(reps.iterrows()):
    w = np.arange(r.start_f - 10, r.landing_f + 10)
    a_ = axs[0, i]
    a_.plot(t[w], S["excess"][w] * 100, "C3", lw=2, label="3D R foot excess height (E4) [cm]")
    a_.plot(t[w], S["cl2d"][w] * 100, "k", lw=2, label="2D R foot clearance [cm]")
    a_.plot(t[w], S["zf"][w] * 100, "C0", lw=1.5, ls="--", label="3D R foot depth z (rel.) [cm]")
    a_.axvspan(t[r.start_f], t[r.squat_bottom_f], color="#fdd49e", alpha=0.5, lw=0)
    a_.axvspan(t[r.takeoff_f], t[r.landing_f], color="#9ecae1", alpha=0.5, lw=0)
    a_.set_ylim(-15, 15); a_.grid(alpha=0.3); a_.set_title(f"rep {r.rep} (orange = squat descent)", fontsize=10)
    b_ = axs[1, i]
    b_.plot(t[w], S["flex"][w], "C2", lw=2, label="R knee flexion [deg]")
    b_.plot(t[w], S["vis"][w] * 100, "C7", lw=1.5, label="R leg visibility ×100")
    b_.axvspan(t[r.start_f], t[r.squat_bottom_f], color="#fdd49e", alpha=0.5, lw=0)
    b_.grid(alpha=0.3); b_.set_xlabel("time [s]")
axs[0, 0].legend(fontsize=7); axs[1, 0].legend(fontsize=7)
fig.suptitle(f"E6-H20: right foot lifts in 3D during squat descent while 2D shows it on the floor → {H20_CONCL}", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e6_h20_right_foot.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("repro check:", REPRO)
print(json.dumps(roll_summary, indent=1, default=float))
print("VALID:", VALID)
print("\n[vertical structures]\n", struct.round(2).to_string(index=False))
print("\n[vanishing point]\n", vp_df.round(3).to_string(index=False))
print("\n[sign check]\n", sign_df.round(3).to_string(index=False))
print("\n[axis comparison]\n", ax_df.round(4).to_string(index=False))
print("\nR1:", R1, " R2:", R2, R2_detail, " FINAL:", FINAL)
print("\n[H20]\n", h20.round(3).T.to_string())
print("H20 conclusion:", H20_CONCL)
