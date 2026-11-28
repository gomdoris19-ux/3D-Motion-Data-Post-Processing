"""실험 A (E1): 제공된 후처리(create_height_corrected_target)의 문제점 진단.

[1] 기준(정답) 라벨: 2D 이미지 좌표로 프레임별 상태(prep / ground / airborne / end)와 점프 회차(rep)를 만든다.
[2] H1–H4 측정: raw(골반 원점 3D)와 target(p1_2 결과)을 같은 기준으로 비교한다.

실행 (프로젝트 루트에서):  python scripts/exp_a_problem_analysis.py
출력:
  data/output/tables/e1_*.csv   (e1_frame_labels.csv = 이후 모든 실험의 정답 라벨)
  data/output/figures/e1_*.png
"""
import os
import sys
import json

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import load_raw_keypoints, create_height_corrected_target  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

# ---- 파라미터 (근거는 EXPERIMENTS.md E1 참고) ----
GROUND_WIN_S = 4.0      # 2D 바닥선: 발 관절 v의 이동 중앙값 창 (점프 주기 ~2.6 s보다 길게, 공중 비율 < 50%)
SCALE_WIN_S = 3.0       # 몸 크기: 이동 중앙값 창 (자세에 따른 변동 주기 ~2.6 s를 제거)
AIR_K_SIGMA = 5.0       # airborne 임계값 = 바닥 노이즈 robust σ × 5
HIP_K_SIGMA = 5.0       # 운동 구간(active) 임계값 = 서 있을 때 골반 높이 노이즈 robust σ × 5
MIN_AIR_FRAMES = 2      # 1프레임짜리 airborne은 노이즈로 간주
G = 9.81

FOOT = [29, 30, 31, 32]           # L heel, R heel, L toe(foot_index), R toe
L_TOE, R_TOE, L_HEEL, R_HEEL = 31, 32, 29, 30
BONES = {"thigh_L": (23, 25), "thigh_R": (24, 26), "shank_L": (25, 27), "shank_R": (26, 28),
         "upperarm_L": (11, 13), "upperarm_R": (12, 14)}
GROUPS = {"head(0-10)": list(range(0, 11)), "arms(11-22)": list(range(11, 23)), "hips(23-24)": [23, 24],
          "legs(25-28)": list(range(25, 29)), "feet(29-32)": list(range(29, 33))}
STATE_COLORS = {"prep": "#d9d9d9", "end": "#d9d9d9", "airborne": "#9ecae1"}


def robust_sigma(x):
    x = np.asarray(x, float)
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def runs(mask):
    """True가 연속된 구간 [(start, end_inclusive), ...]"""
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def shade(ax, labels, t):
    """prep/end 회색, airborne 파란색 배경 + rep 경계"""
    for state, color in STATE_COLORS.items():
        for s, e in runs(labels["state"].values == state):
            ax.axvspan(t[s] - 0.5 / FPS, t[e] + 0.5 / FPS, color=color, alpha=0.5, lw=0, zorder=0)
    for _, r in REPS.iterrows():
        ax.axvline(t[r.start_f], color="k", ls=":", lw=0.8, zorder=1)
        ax.text(t[r.start_f], 1.0, f" rep{r.rep}", transform=ax.get_xaxis_transform(), fontsize=7, va="top")


def mean_sd(x):
    x = np.asarray(x, float)
    return f"{np.mean(x):.3f} ± {np.std(x, ddof=1) if len(x) > 1 else 0:.3f}"


# =====================================================================
# 0. 데이터
# =====================================================================
z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"])
DT = 1.0 / FPS
IMG = z["image"][..., :2]                 # (T,33,2) px, v는 아래가 +
W3 = z["world"][..., :3]
raw = load_raw_keypoints(NPZ)             # (T,33,3) p1_2와 동일한 로더
assert np.allclose(raw, W3)
target = create_height_corrected_target(raw)   # 원본 p1_2 결과
T = len(raw)
t = np.arange(T) / FPS
fr = np.arange(T)

# =====================================================================
# 1. 기준 라벨 (2D)
# =====================================================================
# 1-a) 몸 크기 후보: 변동계수(CV)가 가장 작은 것을 선택
mid = lambda a, b: (IMG[:, a] + IMG[:, b]) / 2
cand = {
    "shoulder_width": np.linalg.norm(IMG[:, 11] - IMG[:, 12], axis=1),
    "hip_width": np.linalg.norm(IMG[:, 23] - IMG[:, 24], axis=1),
    "torso_length": np.linalg.norm(mid(11, 12) - mid(23, 24), axis=1),
}
scale_rows = []
for k, v in cand.items():
    scale_rows.append({"candidate": k, "median_px": np.median(v), "cv_all": v.std() / v.mean(),
                       "min_px": v.min(), "max_px": v.max()})
scale_df = pd.DataFrame(scale_rows).sort_values("cv_all")
SCALE_NAME = scale_df.iloc[0]["candidate"]
scale_raw = cand[SCALE_NAME]
scale = median_filter(scale_raw, size=int(round(SCALE_WIN_S * FPS)) | 1, mode="nearest")
scale_df["chosen"] = scale_df["candidate"] == SCALE_NAME
scale_df.to_csv(os.path.join(TAB, "e1_scale_candidates.csv"), index=False)

# 2D 정규화 단위(어깨폭 등) → 근사 미터: 3D world 같은 부위 길이의 중앙값
pair3 = {"shoulder_width": (11, 12), "hip_width": (23, 24)}
if SCALE_NAME in pair3:
    a, b = pair3[SCALE_NAME]
    M_PER_UNIT = float(np.median(np.linalg.norm(W3[:, a] - W3[:, b], axis=1)))
else:
    M_PER_UNIT = float(np.median(np.linalg.norm((W3[:, 11] + W3[:, 12]) / 2 - (W3[:, 23] + W3[:, 24]) / 2, axis=1)))

# 1-b) 2D 바닥선: 발 관절별 v의 이동 중앙값 (카메라 쪽으로 이동하면 바닥 접점 v도 변하므로 프레임별로 추적)
gw = int(round(GROUND_WIN_S * FPS)) | 1
ground_v = np.stack([median_filter(IMG[:, j, 1], size=gw, mode="nearest") for j in FOOT], axis=1)  # (T,4)
clear = (ground_v - IMG[:, FOOT, 1]) / scale[:, None]      # 위로 + , 몸 크기 단위
clear_min = clear.min(axis=1)                               # 4개 발 관절 중 가장 낮은 것 = 발 전체가 떴는지

air_sigma = robust_sigma(clear_min)
AIR_THR = AIR_K_SIGMA * air_sigma
air_raw_mask = clear_min > AIR_THR
airborne = np.zeros(T, bool)
n_blips = 0
for s, e in runs(air_raw_mask):
    if e - s + 1 >= MIN_AIR_FRAMES:
        airborne[s:e + 1] = True
    else:
        n_blips += 1

# 1-c) 골반 높이(바닥선 기준, 몸 크기 단위) → 운동 구간(active)
toe_ground_v = ground_v[:, 2:].mean(axis=1)                 # 발끝 바닥선
hip_v = mid(23, 24)[:, 1]
hip_h = (toe_ground_v - hip_v) / scale                      # 위로 +
hist, edges = np.histogram(hip_h, bins=np.arange(hip_h.min(), hip_h.max() + 0.05, 0.05))
STAND_H = float((edges[np.argmax(hist)] + edges[np.argmax(hist) + 1]) / 2)   # 최빈값 = 서 있는 높이
near = np.abs(hip_h - STAND_H) < 0.3
HIP_SIGMA = robust_sigma(hip_h[near])
HIP_THR = HIP_K_SIGMA * HIP_SIGMA
in_band = np.abs(hip_h - STAND_H) <= HIP_THR               # 서 있는 높이 범위 안
hip_hs = median_filter(hip_h, size=5, mode="nearest")

# 1-d) rep: airborne 구간마다
#   시작 = 이륙 전 스쿼트 최저점에서 거꾸로 가며 골반이 '서 있는 높이' 범위에 마지막으로 있던 프레임 + 1
#   끝   = 착지 후 흡수 최저점에서 앞으로 가며 범위로 처음 돌아온 프레임 − 1 (영상이 먼저 끝나면 마지막 프레임)
#   (첫 시도: 'active 연속 구간'으로 잘랐더니 밀어 올리는 도중 골반이 범위를 통과하며 구간이 끊겨 스쿼트가 빠짐)
air_runs = runs(airborne)
rep_id = np.zeros(T, int)
rep_rows = []
prev_end = -1
for k, (a_s, a_e) in enumerate(air_runs, start=1):
    nxt = air_runs[k][0] if k < len(air_runs) else T
    pre = np.arange(prev_end + 1, a_s)
    bottom = pre[np.argmin(hip_h[pre])]
    before = np.flatnonzero(in_band[prev_end + 1:bottom]) + prev_end + 1
    r_s = before[-1] + 1 if len(before) else prev_end + 1
    # 착지 흡수 최저점 = 착지 후 골반이 내려가다 처음 멈추는 지점(첫 국소 최저점, 5프레임 중앙값으로 노이즈 제거)
    #   (두 번째 시도: 착지 후 1.5 s 창의 최솟값 → 다음 rep의 스쿼트 최저점을 잡는 오류)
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
    n_air = a_e - a_s + 1
    h_rise_takeoff = (hip_h[apex] - hip_h[a_s]) * M_PER_UNIT
    # 중력 검증: 공중에서는 자유낙하 → 2D 골반 높이(unit)가 포물선 h = c2 t² + c1 t + c0, 가속도 = 2 c2 = −g
    tt = t[seg] - t[seg].mean()
    coef = np.polyfit(tt, hip_h[seg], 2)
    c2 = coef[0]
    resid = hip_h[seg] - np.polyval(coef, tt)
    r2 = 1 - resid.var() / hip_h[seg].var()
    trunk_h = (toe_ground_v[seg] - (mid(11, 12)[seg, 1] + hip_v[seg]) / 2) / scale[seg]
    c2_trunk = np.polyfit(tt, trunk_h, 2)[0]
    rep_rows.append({
        "rep": k, "start_f": r_s, "squat_bottom_f": bottom, "takeoff_f": a_s, "apex_f": apex,
        "landing_f": a_e + 1, "landing_bottom_f": land_bottom, "end_f": r_e,
        "g_est_hip_mps2": -2 * c2 * M_PER_UNIT, "g_est_trunk_mps2": -2 * c2_trunk * M_PER_UNIT,
        "m_per_unit_from_gravity_hip": G / (-2 * c2), "parabola_r2_hip": r2,
        "start_s": t[r_s], "takeoff_s": t[a_s], "landing_s": t[min(a_e + 1, T - 1)], "end_s": t[r_e],
        "rep_duration_s": (r_e - r_s + 1) / FPS,
        "n_air_frames": n_air, "airtime_s": n_air / FPS,
        "squat_depth_m": (STAND_H - hip_h[bottom]) * M_PER_UNIT,
        "hip_rise_stand_to_apex_m": (hip_h[apex] - STAND_H) * M_PER_UNIT,
        "hip_rise_takeoff_to_apex_m": h_rise_takeoff,
        "max_foot_clearance_m": clear_min[seg].max() * M_PER_UNIT,
        "physics_h_from_airtime_m": G * (n_air / FPS) ** 2 / 8,
        "physics_h_range_m": f"{G * ((n_air - 1) / FPS) ** 2 / 8:.3f}-{G * ((n_air + 1) / FPS) ** 2 / 8:.3f}",
    })
REPS = pd.DataFrame(rep_rows)
REPS.to_csv(os.path.join(TAB, "e1_reps.csv"), index=False)

first_rep, last_rep = REPS.start_f.min(), REPS.end_f.max()
state = np.where(airborne, "airborne", "ground").astype(object)
state[:first_rep] = "prep"
state[last_rep + 1:] = "end"
labels = pd.DataFrame({
    "frame": fr, "time_s": t, "state": state, "rep": rep_id,
    "scale_px": scale, "clearance_min_unit": clear_min, "hip_height_unit": hip_h,
    "clearance_min_m": clear_min * M_PER_UNIT, "hip_height_m": hip_h * M_PER_UNIT,
})
labels.to_csv(os.path.join(TAB, "e1_frame_labels.csv"), index=False)

# 임계값 민감도: 라벨이 임계값 선택에 얼마나 민감한가
sens = []
for thr_unit in sorted({0.05, 0.1, 0.15, 0.2, 0.3, 0.5, round(AIR_THR, 4)}):
    m = clear_min > thr_unit
    rr = [(s, e) for s, e in runs(m) if e - s + 1 >= MIN_AIR_FRAMES]
    sens.append({"threshold_unit": thr_unit, "threshold_m": thr_unit * M_PER_UNIT,
                 "chosen": np.isclose(thr_unit, round(AIR_THR, 4)),
                 "n_segments": len(rr), "airborne_frames": int(sum(e - s + 1 for s, e in rr)),
                 "airtime_per_rep_s": mean_sd([(e - s + 1) / FPS for s, e in rr]) if rr else ""})
pd.DataFrame(sens).to_csv(os.path.join(TAB, "e1_threshold_sensitivity.csv"), index=False)

print(f"[labels] fps={FPS:.3f}  scale={SCALE_NAME} (1 unit ≈ {M_PER_UNIT:.3f} m)  "
      f"scale f0={scale[0]:.1f}px f{T-1}={scale[-1]:.1f}px ({(scale[-1]/scale[0]-1)*100:+.1f}%)")
print(f"[labels] airborne thr = {AIR_K_SIGMA}σ = {AIR_THR:.4f} unit ({AIR_THR*M_PER_UNIT*100:.2f} cm), blips removed={n_blips}")
print(f"[labels] stand hip height = {STAND_H:.3f} unit, hip σ={HIP_SIGMA:.4f}, active thr={HIP_THR:.3f} unit")
print(f"[labels] states: " + ", ".join(f"{s}={int((state == s).sum())}" for s in ["prep", "ground", "airborne", "end"]))
print(REPS[["rep", "start_f", "squat_bottom_f", "takeoff_f", "apex_f", "landing_f", "landing_bottom_f", "end_f",
            "n_air_frames", "hip_rise_takeoff_to_apex_m", "physics_h_from_airtime_m", "max_foot_clearance_m",
            "g_est_hip_mps2", "g_est_trunk_mps2", "m_per_unit_from_gravity_hip", "parabola_r2_hip"]].round(3).to_string(index=False))
alt = np.median(np.linalg.norm(W3[:, 11] - W3[:, 12], axis=1)) / np.median(cand["shoulder_width"]) * np.median(cand[SCALE_NAME])
print(f"[scale→m] 3D {SCALE_NAME}: {M_PER_UNIT:.3f} m/unit | via shoulder ratio: {alt:.3f} m/unit | "
      f"via gravity fit (hip): {REPS.m_per_unit_from_gravity_hip.mean():.3f} ± {REPS.m_per_unit_from_gravity_hip.std():.3f} m/unit")

# ---- 그림: 라벨 신호 ----
fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for k, v in cand.items():
    ax[0].plot(t, v / np.median(v), lw=1, label=f"{k} (CV {v.std()/v.mean():.3f})")
ax[0].plot(t, scale / np.median(scale), "k", lw=2, label=f"chosen: {SCALE_NAME}, rolling median {SCALE_WIN_S}s")
ax[0].set_ylabel("size / median"); ax[0].legend(fontsize=7, loc="lower left")
ax[0].set_title("(a) body-size candidates (2D px, normalized by median)")
ax[1].plot(t, clear_min, "C0", lw=1.2, label="lowest foot point clearance (min of heels/toes)")
ax[1].axhline(AIR_THR, color="r", ls="--", lw=1, label=f"airborne threshold {AIR_K_SIGMA:g}σ = {AIR_THR:.3f}")
ax[1].set_ylabel("clearance [body units]"); ax[1].legend(fontsize=7); ax[1].set_title("(b) 2D foot clearance above ground line")
ax[2].plot(t, hip_h, "C2", lw=1.2, label="hip height above ground line")
ax[2].axhline(STAND_H, color="k", lw=0.8, label=f"standing level (mode) {STAND_H:.2f}")
ax[2].axhspan(STAND_H - HIP_THR, STAND_H + HIP_THR, color="g", alpha=0.12, label=f"±{HIP_THR:.2f} (not active)")
ax[2].set_ylabel("hip height [body units]"); ax[2].set_xlabel("time [s]"); ax[2].legend(fontsize=7)
ax[2].set_title("(c) 2D hip height → active (rep) segments")
for a in ax:
    shade(a, labels, t); a.grid(alpha=0.3)
fig.suptitle("E1 labels from 2D: gray = prep/end, blue = airborne, dotted = rep start", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_label_signals.png"), dpi=110); plt.close(fig)

# ---- 그림: 눈으로 확인 (rep별 airborne 최고점 + ground(스쿼트 최저점)) ----
cap = cv2.VideoCapture(VIDEO)
picks = []
for _, r in REPS.iterrows():
    picks.append((r.apex_f, f"rep{r.rep} AIRBORNE apex f={r.apex_f}\nfoot clear {clear_min[r.apex_f]*M_PER_UNIT*100:.0f} cm"))
    picks.append((r.squat_bottom_f, f"rep{r.rep} GROUND squat bottom f={r.squat_bottom_f}\nfoot clear {clear_min[r.squat_bottom_f]*M_PER_UNIT*100:.1f} cm"))
fig, axs = plt.subplots(2, len(REPS), figsize=(3.2 * len(REPS), 11))
for i, (f, title) in enumerate(picks):
    a = axs[i % 2, i // 2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(f)); ok, frame = cap.read()
    a.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    p = IMG[f]
    for j, k in POSE_CONNECTIONS:
        a.plot([p[j, 0], p[k, 0]], [p[j, 1], p[k, 1]], color="#f5c518", lw=1.5)
    a.axhline(toe_ground_v[f], color="r", ls="--", lw=1.2)
    a.scatter(p[FOOT, 0], p[FOOT, 1], s=12, c="r", zorder=3)
    color = "#1f77b4" if labels.state[f] == "airborne" else "#2ca02c"
    a.set_title(f"{title}\nlabel = {labels.state[f]}", fontsize=8, color=color)
    a.set_xlim(250, 1080 - 150); a.set_ylim(1750, 150); a.axis("off")
cap.release()
fig.suptitle("E1 label check: red dashed = estimated ground line (toes), red dots = heels/toes", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_label_check.png"), dpi=100); plt.close(fig)

# =====================================================================
# 2. H1–H4 (raw vs target)
# =====================================================================
is_air = labels.state.values == "airborne"
is_prep = labels.state.values == "prep"
quiet = (labels.state.values == "prep") | ((labels.state.values == "ground") & (rep_id == 0))  # 운동 안 하고 서 있는 프레임
pelvis_raw = (raw[:, 23, 1] + raw[:, 24, 1]) / 2
pelvis_tgt = (target[:, 23, 1] + target[:, 24, 1]) / 2
foot_raw_min = raw[:, FOOT, 1].min(axis=1)
foot_tgt_min = target[:, FOOT, 1].min(axis=1)
hip_2d_m = hip_h * M_PER_UNIT
clear_2d_m = clear_min * M_PER_UNIT

# ---- H1 ----
h1_rows = []
for _, r in REPS.iterrows():
    seg = np.arange(r.takeoff_f, r.landing_f)
    ap = r.apex_f
    h1_rows.append({
        "rep": r.rep,
        "2D_hip_rise_m": hip_2d_m[ap] - np.median(hip_2d_m[is_prep]),
        "raw_pelvis_rise_m": pelvis_raw[ap] - np.median(pelvis_raw[is_prep]),
        "target_pelvis_rise_m": pelvis_tgt[ap] - np.median(pelvis_tgt[is_prep]),
        "2D_max_foot_clearance_m": clear_2d_m[seg].max(),
        "target_max_lowest_foot_y_m": foot_tgt_min[seg].max(),
        "raw_lowest_foot_rel_to_pelvis_change_m": foot_raw_min[ap] - np.median(foot_raw_min[is_prep]),
    })
h1 = pd.DataFrame(h1_rows)
h1.to_csv(os.path.join(TAB, "e1_h1_per_rep.csv"), index=False)
h1_air = {"target_airborne_frames_with_lowest_foot_at_0": float(np.mean(np.isclose(foot_tgt_min[is_air], 0))),
          "raw_pelvis_y_abs_max_all_frames_m": float(np.abs(pelvis_raw).max())}
# 2D 기준과의 골반 높이 오차: 땅(ground/prep/end) vs 공중(airborne)
ref2d = hip_2d_m - np.median(hip_2d_m[is_prep])
h1_err = []
for sname, seq_p in [("raw", pelvis_raw - np.median(pelvis_raw[is_prep])),
                     ("target", pelvis_tgt - np.median(pelvis_tgt[is_prep]))]:
    for fname, m in [("on ground (not airborne)", ~is_air), ("airborne", is_air)]:
        e = seq_p[m] - ref2d[m]
        h1_err.append({"seq": sname, "frames": fname, "rmse_m": float(np.sqrt(np.mean(e ** 2))),
                       "mean_err_m": float(e.mean()), "corr": float(np.corrcoef(seq_p[m], ref2d[m])[0, 1])
                       if seq_p[m].std() > 1e-6 else np.nan,
                       "rmse_per_rep": mean_sd([np.sqrt(np.mean((seq_p - ref2d)[r.start_f:r.end_f + 1][m[r.start_f:r.end_f + 1]] ** 2))
                                                for _, r in REPS.iterrows()])})
h1_err = pd.DataFrame(h1_err)
h1_err.to_csv(os.path.join(TAB, "e1_h1_error_vs_2d.csv"), index=False)

fig, ax = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
ax[0].plot(t, hip_2d_m - np.median(hip_2d_m[is_prep]), "k", lw=2, label="2D hip height (body-size normalized, ≈m) — reference")
ax[0].plot(t, pelvis_tgt - np.median(pelvis_tgt[is_prep]), "C0", lw=1.5, label="target 3D pelvis y")
ax[0].plot(t, pelvis_raw - np.median(pelvis_raw[is_prep]), "C3", lw=2, ls="--", label="raw 3D pelvis y (always 0)")
ax[0].set_ylabel("pelvis height − standing [m]"); ax[0].legend(fontsize=8, loc="lower left")
ax[0].set_title("(a) H1 pelvis height: 2D shows the jump; raw is fixed at 0; target?")
ax[1].plot(t, clear_2d_m, "k", lw=2, label="2D lowest foot clearance (≈m) — reference")
ax[1].plot(t, foot_tgt_min, "C0", lw=1.5, label="target lowest foot y")
ax[1].plot(t, foot_raw_min - np.median(foot_raw_min[is_prep]), "C3", lw=1.2, ls="--",
           label="raw lowest foot y − standing (relative to pelvis = leg tuck)")
ax[1].set_ylabel("lowest foot height [m]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8, loc="upper left")
ax[1].set_title("(b) H1 lowest foot height above ground")
for a in ax:
    shade(a, labels, t); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_h1_heights.png"), dpi=110); plt.close(fig)

# ---- H2 ----
ref = np.where(raw[:, L_TOE, 1] <= raw[:, R_TOE, 1], L_TOE, R_TOE)
foot_y = np.minimum(raw[:, L_TOE, 1], raw[:, R_TOE, 1])           # p1_2가 빼는 값
d_off = np.abs(np.diff(foot_y)) * 100                            # 전신 y 변화량 (cm/frame)
sw = np.flatnonzero(ref[1:] != ref[:-1]) + 1                     # 기준 발이 바뀐 프레임
is_sw = np.zeros(T - 1, bool); is_sw[sw - 1] = True
toe_gap = np.abs(raw[:, L_TOE, 1] - raw[:, R_TOE, 1]) * 100
h2_rows = []
for name, m in [("all", np.ones(T - 1, bool)), ("ground", labels.state.values[1:] == "ground"),
                ("airborne", labels.state.values[1:] == "airborne"), ("quiet", quiet[1:])]:
    a, b = d_off[m & is_sw], d_off[m & ~is_sw]
    h2_rows.append({"frames": name, "n_switches": int(a.size),
                    "jump_at_switch_cm_mean": a.mean() if a.size else np.nan,
                    "jump_at_switch_cm_max": a.max() if a.size else np.nan,
                    "change_non_switch_cm_mean": b.mean(), "change_non_switch_cm_p95": np.percentile(b, 95)})
h2 = pd.DataFrame(h2_rows)
h2.to_csv(os.path.join(TAB, "e1_h2_switch_summary.csv"), index=False)
h2_rep = pd.DataFrame([{"rep": r.rep, "n_switches": int(np.sum((sw >= r.start_f) & (sw <= r.end_f))),
                        "left_ref_ratio": float(np.mean(ref[r.start_f:r.end_f + 1] == L_TOE))} for _, r in REPS.iterrows()])
h2_rep.to_csv(os.path.join(TAB, "e1_h2_per_rep.csv"), index=False)
ref_ratio_left = float(np.mean(ref == L_TOE))
# 기준이 아닌 발이 target에서 바닥 위에 떠 있는 높이 (땅에 있는 프레임)
on_ground = ~is_air
float_rows = []
for j in [L_TOE, R_TOE, L_HEEL, R_HEEL]:
    y = target[on_ground, j, 1] * 100
    float_rows.append({"joint": j, "target_y_on_ground_cm_median": np.median(y), "p10": np.percentile(y, 10),
                       "p90": np.percentile(y, 90),
                       "quiet_median_cm": np.median(target[quiet, j, 1] * 100),
                       "per_rep_median_cm": mean_sd([np.median(target[r.start_f:r.end_f + 1][on_ground[r.start_f:r.end_f + 1], j, 1] * 100)
                                                     for _, r in REPS.iterrows()])})
h2_float = pd.DataFrame(float_rows)
h2_float.to_csv(os.path.join(TAB, "e1_h2_foot_float.csv"), index=False)
toe_gap_quiet = float(np.median((raw[quiet, R_TOE, 1] - raw[quiet, L_TOE, 1]) * 100))

fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
ax[0].plot(t, raw[:, L_TOE, 1], "C0", lw=1.2, label="raw L toe (31) y")
ax[0].plot(t, raw[:, R_TOE, 1], "C1", lw=1.2, label="raw R toe (32) y")
ax[0].scatter(t[sw], foot_y[sw], c="r", s=18, zorder=4, label=f"reference switch (n={len(sw)})")
ax[0].set_ylabel("y [m] (pelvis origin)"); ax[0].legend(fontsize=8); ax[0].set_title("(a) H2 which toe is the ground reference (min)")
ax[1].step(t, (ref == L_TOE).astype(int), where="mid", color="k"); ax[1].set_yticks([0, 1]); ax[1].set_yticklabels(["R(32)", "L(31)"])
ax[1].set_title(f"(b) reference foot per frame (L ratio {ref_ratio_left:.2f})")
ax[2].plot(t[1:], d_off, "C7", lw=1, label="|Δ whole-body offset| per frame")
ax[2].scatter(t[sw], d_off[sw - 1], c="r", s=18, zorder=4, label="at switch frames")
ax[2].set_ylabel("cm / frame"); ax[2].set_xlabel("time [s]"); ax[2].legend(fontsize=8)
ax[2].set_title("(c) whole-body vertical shift caused by the per-frame ground correction")
for a in ax:
    shade(a, labels, t); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_h2_reference_foot.png"), dpi=110); plt.close(fig)

# ---- H3 ----
pre = raw[:, :, 1] - foot_y[:, None]                 # clamp 직전 (p1_2의 52행과 동일)
assert np.allclose(np.maximum(pre, 0), target[:, :, 1])
neg = pre < 0
h3_rows = []
for j in range(33):
    if neg[:, j].any():
        h3_rows.append({"joint": j, "clamped_frame_ratio": neg[:, j].mean(),
                        "clamped_ratio_ground": neg[labels.state.values == "ground", j].mean(),
                        "clamped_ratio_airborne": neg[is_air, j].mean(),
                        "mean_depth_cm": -pre[neg[:, j], j].mean() * 100, "max_depth_cm": -pre[:, j].min() * 100})
h3 = pd.DataFrame(h3_rows)
h3.to_csv(os.path.join(TAB, "e1_h3_clamp_by_joint.csv"), index=False)
bone_rows = []
for a_, b_ in POSE_CONNECTIONS:
    lr = np.linalg.norm(raw[:, a_] - raw[:, b_], axis=1)
    lt = np.linalg.norm(target[:, a_] - target[:, b_], axis=1)
    rel = np.abs(lt - lr) / lr
    bone_rows.append({"bone": f"{a_}-{b_}", "distorted_frame_ratio": float(np.mean(rel > 1e-9)),
                      "mean_rel_error_when_distorted_%": float(rel[rel > 1e-9].mean() * 100) if (rel > 1e-9).any() else 0.0,
                      "max_rel_error_%": float(rel.max() * 100)})
h3_bones = pd.DataFrame(bone_rows)
h3_bones.to_csv(os.path.join(TAB, "e1_h3_bone_distortion.csv"), index=False)
h3_rep = pd.DataFrame([{"rep": r.rep,
                        "heel_clamped_ratio": float(neg[r.start_f:r.end_f + 1][:, [L_HEEL, R_HEEL]].any(axis=1).mean()),
                        "any_joint_clamped_ratio": float(neg[r.start_f:r.end_f + 1].any(axis=1).mean())}
                       for _, r in REPS.iterrows()])
h3_rep.to_csv(os.path.join(TAB, "e1_h3_per_rep.csv"), index=False)

fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for j, c in [(L_HEEL, "C0"), (R_HEEL, "C1"), (27, "C2"), (28, "C4")]:
    ax[0].plot(t, pre[:, j] * 100, c, lw=1, label=f"joint {j} before clamp")
ax[0].axhline(0, color="r", lw=1); ax[0].set_ylim(-15, 30)
ax[0].set_ylabel("y before clamp [cm]"); ax[0].legend(fontsize=8, ncol=4)
ax[0].set_title("(a) H3 heel/ankle height before clamp (< 0 → clamped to 0)")
ax[1].plot(t, neg.sum(axis=1), "k", lw=1); ax[1].set_ylabel("# joints clamped"); ax[1].set_xlabel("time [s]")
ax[1].set_title("(b) number of clamped joints per frame")
for a in ax:
    shade(a, labels, t); a.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_h3_clamp.png"), dpi=110); plt.close(fig)

# ---- H4: jitter = 2차 차분 가속도 ----
def accel(seq):
    a = np.full_like(seq, np.nan)
    a[1:-1] = (seq[2:] - 2 * seq[1:-1] + seq[:-2]) / DT ** 2
    return a

acc_raw, acc_tgt = accel(raw), accel(target)
valid = np.zeros(T, bool); valid[1:-1] = True
h4_rows = []
for fname, fm in [("quiet(standing)", quiet & valid), ("ground", (labels.state.values == "ground") & valid),
                  ("airborne", is_air & valid), ("all", valid)]:
    for g, js in GROUPS.items():
        ry = np.abs(acc_raw[fm][:, js, 1]).mean(); ty = np.abs(acc_tgt[fm][:, js, 1]).mean()
        r3 = np.linalg.norm(acc_raw[fm][:, js], axis=2).mean(); t3 = np.linalg.norm(acc_tgt[fm][:, js], axis=2).mean()
        h4_rows.append({"frames": fname, "group": g, "raw_|a_y|": ry, "target_|a_y|": ty, "ratio_y": ty / ry,
                        "raw_|a|3D": r3, "target_|a|3D": t3, "ratio_3D": t3 / r3})
h4 = pd.DataFrame(h4_rows)
h4.to_csv(os.path.join(TAB, "e1_h4_jitter.csv"), index=False)
h4_rep = []
for _, r in REPS.iterrows():
    m = np.zeros(T, bool); m[r.start_f:r.end_f + 1] = True; m &= valid
    h4_rep.append({"rep": r.rep,
                   "raw_|a|3D_all_joints": np.linalg.norm(acc_raw[m], axis=2).mean(),
                   "target_|a|3D_all_joints": np.linalg.norm(acc_tgt[m], axis=2).mean(),
                   "raw_|a_y|_head": np.abs(acc_raw[m][:, GROUPS["head(0-10)"], 1]).mean(),
                   "target_|a_y|_head": np.abs(acc_tgt[m][:, GROUPS["head(0-10)"], 1]).mean()})
h4_rep = pd.DataFrame(h4_rep)
h4_rep["ratio_3D"] = h4_rep["target_|a|3D_all_joints"] / h4_rep["raw_|a|3D_all_joints"]
h4_rep["ratio_head_y"] = h4_rep["target_|a_y|_head"] / h4_rep["raw_|a_y|_head"]
h4_rep.to_csv(os.path.join(TAB, "e1_h4_per_rep.csv"), index=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.1, 2]})
q = h4[h4.frames == "quiet(standing)"]
x = np.arange(len(q))
ax[0].bar(x - 0.2, q["raw_|a_y|"], 0.4, label="raw", color="C3")
ax[0].bar(x + 0.2, q["target_|a_y|"], 0.4, label="target", color="C0")
ax[0].set_xticks(x); ax[0].set_xticklabels(q.group, rotation=20, fontsize=8)
ax[0].set_ylabel("mean |a_y| [m/s²]"); ax[0].legend(); ax[0].set_title("(a) H4 vertical jitter while standing still")
ax[1].plot(t, acc_raw[:, 0, 1], "C3", lw=1, label="raw nose (0) a_y")
ax[1].plot(t, acc_tgt[:, 0, 1], "C0", lw=1, alpha=0.8, label="target nose (0) a_y")
ax[1].set_ylabel("a_y [m/s²]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8)
ax[1].set_title("(b) vertical acceleration of the nose (2nd difference, dt = 1/29.97 s)")
shade(ax[1], labels, t); ax[1].grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1_h4_jitter.png"), dpi=110); plt.close(fig)

# ---- 추가: 뼈 길이 CV, 바닥 아래 프레임 비율 ----
bone_cv = []
for bname, (a_, b_) in BONES.items():
    for sname, seq in [("raw", raw), ("target", target)]:
        L = np.linalg.norm(seq[:, a_] - seq[:, b_], axis=1)
        per_rep = [L[r.start_f:r.end_f + 1].std() / L[r.start_f:r.end_f + 1].mean() for _, r in REPS.iterrows()]
        bone_cv.append({"bone": bname, "seq": sname, "mean_len_m": L.mean(), "cv_all": L.std() / L.mean(),
                        "cv_per_rep_mean": np.mean(per_rep), "cv_per_rep_sd": np.std(per_rep, ddof=1)})
bone_cv = pd.DataFrame(bone_cv)
bone_cv.to_csv(os.path.join(TAB, "e1_bone_length_cv.csv"), index=False)

floor_raw = np.median(foot_raw_min[is_prep])          # raw: 준비 구간 서 있을 때의 발 높이를 바닥으로 가정
below = []
for sname, ymin, floor in [("raw (fixed floor = standing foot level)", foot_raw_min, floor_raw),
                           ("target before clamp", pre.min(axis=1), 0.0),
                           ("target after clamp", target[:, :, 1].min(axis=1), 0.0)]:
    for tol_cm in [0.0, 1.0]:
        m = ymin < floor - tol_cm / 100
        below.append({"seq": sname, "tolerance_cm": tol_cm, "below_floor_frame_ratio": m.mean(),
                      "ratio_ground": m[labels.state.values == "ground"].mean(),
                      "ratio_airborne": m[is_air].mean(),
                      "per_rep": mean_sd([m[r.start_f:r.end_f + 1].mean() for _, r in REPS.iterrows()])})
below = pd.DataFrame(below)
below.to_csv(os.path.join(TAB, "e1_below_floor.csv"), index=False)

# ---- 요약 ----
summary = {
    "fps": FPS, "scale": SCALE_NAME, "m_per_unit": M_PER_UNIT,
    "scale_change_f0_to_last_%": float((scale[-1] / scale[0] - 1) * 100),
    "air_threshold_unit": AIR_THR, "air_threshold_cm": AIR_THR * M_PER_UNIT * 100,
    "stand_hip_unit": STAND_H, "hip_active_threshold_unit": HIP_THR,
    "n_reps": int(len(REPS)), "states": {s: int((state == s).sum()) for s in ["prep", "ground", "airborne", "end"]},
    "airtime_s": mean_sd(REPS.airtime_s), "hip_rise_takeoff_to_apex_m": mean_sd(REPS.hip_rise_takeoff_to_apex_m),
    "physics_h_from_airtime_m": mean_sd(REPS.physics_h_from_airtime_m),
    "H1": {c: mean_sd(h1[c]) for c in h1.columns if c != "rep"} | h1_air,
    "H2": {"n_switches_total": int(len(sw)), "left_ref_ratio": ref_ratio_left,
           "switches_per_rep": mean_sd(h2_rep.n_switches), "quiet_R_minus_L_toe_gap_cm": toe_gap_quiet},
    "H1_rmse_vs_2d": {f"{r.seq}/{r.frames}": round(r.rmse_m, 4) for r in h1_err.itertuples()},
    "H3_heel_clamped_ratio_per_rep": mean_sd(h3_rep.heel_clamped_ratio),
    "H4_ratio_3D_per_rep": mean_sd(h4_rep.ratio_3D), "H4_ratio_head_y_per_rep": mean_sd(h4_rep.ratio_head_y),
}
with open(os.path.join(TAB, "e1_summary.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

pd.set_option("display.width", 200); pd.set_option("display.max_columns", 20)
print("\n[scale]\n", scale_df.to_string(index=False))
print("\n[threshold sensitivity]\n", pd.DataFrame(sens).to_string(index=False))
print("\n[H1 per rep]\n", h1.round(3).to_string(index=False)); print(h1_air)
print(h1_err.round(3).to_string(index=False))
print("\n[H2]\n", h2.round(3).to_string(index=False)); print(h2_rep.to_string(index=False)); print("L ratio", ref_ratio_left)
print(h2_float.round(2).to_string(index=False)); print("quiet R-L toe gap (raw) cm:", round(toe_gap_quiet, 2))
print("\n[H3 joints]\n", h3.round(3).to_string(index=False))
print(h3_bones[h3_bones.distorted_frame_ratio > 0].round(3).to_string(index=False)); print(h3_rep.round(3).to_string(index=False))
print("\n[H4]\n", h4.round(2).to_string(index=False)); print(h4_rep.round(2).to_string(index=False))
print("\n[bone CV]\n", bone_cv.round(4).to_string(index=False))
print("\n[below floor]\n", below.round(3).to_string(index=False))
print("\n[summary]\n", json.dumps(summary, indent=1, ensure_ascii=False, default=float))
