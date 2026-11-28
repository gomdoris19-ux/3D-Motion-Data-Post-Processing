"""E1 보완: (1) H4 jitter 배율의 '정지 프레임' 정의 민감도, (2) 왼쪽 위팔 CV/좌우 비대칭과 visibility의 관계.

실행 (프로젝트 루트에서):  python scripts/exp_a_supplement.py
입력: data/output/tables/e1_frame_labels.csv (E1 정답 라벨)
출력: data/output/tables/e1s_*.csv, data/output/figures/e1s_*.png
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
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

z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"]); DT = 1 / FPS
raw = load_raw_keypoints(NPZ)
target = create_height_corrected_target(raw)
VIS_W = z["world"][..., 3]
VIS_I = z["image"][..., 2]
IMG = z["image"][..., :2]
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
T = len(raw); t = np.arange(T) / FPS
state, rep = lab.state.values, lab.rep.values

GROUPS = {"head(0-10)": list(range(0, 11)), "arms(11-22)": list(range(11, 23)), "hips(23-24)": [23, 24],
          "legs(25-28)": list(range(25, 29)), "feet(29-32)": list(range(29, 33))}


def accel(seq):
    a = np.full_like(seq, np.nan)
    a[1:-1] = (seq[2:] - 2 * seq[1:-1] + seq[:-2]) / DT ** 2
    return a


acc_raw, acc_tgt = accel(raw), accel(target)
valid = np.zeros(T, bool); valid[1:-1] = True

# 2D 골반 높이(골격 단위 m)의 가속도: 실제 상하 움직임의 참고값 (2D 픽셀 노이즈 포함)
hip_m = lab.hip_height_m.values
acc_2d_hip = np.full(T, np.nan); acc_2d_hip[1:-1] = (hip_m[2:] - 2 * hip_m[1:-1] + hip_m[:-2]) / DT ** 2

# 직전 rep이 끝난 뒤 경과 시간
since_rep = np.full(T, np.nan)
for f in range(T):
    prev = reps[reps.end_f < f]
    if len(prev):
        since_rep[f] = (f - prev.end_f.max()) / FPS

prep = state == "prep"
rest = (state == "ground") & (rep == 0)
DEFS = {"prep only": prep, "rest between reps only": rest, "prep + rest (E1)": prep | rest}

# =====================================================================
# (1) H4: 정지 프레임 정의별 배율
# =====================================================================
rows = []
for dname, m0 in DEFS.items():
    m = m0 & valid
    for g, js in GROUPS.items():
        ry = np.abs(acc_raw[m][:, js, 1]).mean(); ty = np.abs(acc_tgt[m][:, js, 1]).mean()
        rows.append({"definition": dname, "n_frames": int(m.sum()), "group": g,
                     "raw_|a_y|": ry, "target_|a_y|": ty, "ratio_y": ty / ry})
h4def = pd.DataFrame(rows)
h4def.to_csv(os.path.join(TAB, "e1s_h4_quiet_definitions.csv"), index=False)

# 원인 분석: 각 정의에서 '바닥 보정값' foot_y(=왼발끝 y)의 가속도, 2D 골반 실제 가속도, raw 머리 가속도
foot_y = np.minimum(raw[:, 31, 1], raw[:, 32, 1])
acc_foot = np.full(T, np.nan); acc_foot[1:-1] = (foot_y[2:] - 2 * foot_y[1:-1] + foot_y[:-2]) / DT ** 2
cause = []
for dname, m0 in DEFS.items():
    m = m0 & valid
    cause.append({"definition": dname, "n_frames": int(m.sum()),
                  "|a| foot_y (offset) m/s2": np.abs(acc_foot[m]).mean(),
                  "|a_y| raw head": np.abs(acc_raw[m][:, GROUPS["head(0-10)"], 1]).mean(),
                  "|a_y| target head": np.abs(acc_tgt[m][:, GROUPS["head(0-10)"], 1]).mean(),
                  "|a| 2D hip height (real motion + 2D noise)": np.nanmean(np.abs(acc_2d_hip[m])),
                  "std 2D hip height cm": np.std(hip_m[m0]) * 100,
                  "std target pelvis y cm": np.std(((target[:, 23, 1] + target[:, 24, 1]) / 2)[m0]) * 100})
cause = pd.DataFrame(cause)
cause.to_csv(os.path.join(TAB, "e1s_h4_cause.csv"), index=False)

# 쉬는 구간을 '직전 rep 종료 후 경과 시간'으로 나눠서 배율 비교 (착지 후 흔들림이 섞였는지)
bins = [(0, 0.3), (0.3, 0.6), (0.6, 10)]
rest_rows = []
for lo, hi in bins:
    m = rest & valid & (since_rep > lo) & (since_rep <= hi)
    if m.sum() == 0:
        continue
    js = GROUPS["head(0-10)"]
    ry = np.abs(acc_raw[m][:, js, 1]).mean(); ty = np.abs(acc_tgt[m][:, js, 1]).mean()
    rest_rows.append({"time_since_rep_end_s": f"{lo}-{hi if hi < 10 else 'end'}", "n_frames": int(m.sum()),
                      "raw_head_|a_y|": ry, "target_head_|a_y|": ty, "ratio_head_y": ty / ry,
                      "|a| foot_y": np.abs(acc_foot[m]).mean(),
                      "|a| 2D hip": np.nanmean(np.abs(acc_2d_hip[m]))})
# 다음 rep 시작까지 남은 시간도 고려: 쉬는 구간의 양 끝(착지 직후 / 다음 스쿼트 직전)을 제외한 '중심부'
until_next = np.full(T, np.nan)
for f in range(T):
    nxt = reps[reps.start_f > f]
    if len(nxt):
        until_next[f] = (nxt.start_f.min() - f) / FPS
for lo_cut in [0.3]:
    for name, m0 in [(f"rest: ≤{lo_cut}s after rep end", rest & (since_rep <= lo_cut)),
                     (f"rest: ≤{lo_cut}s before next rep", rest & (until_next <= lo_cut) & (since_rep > lo_cut)),
                     (f"rest core (>{lo_cut}s from both)", rest & (since_rep > lo_cut) & (until_next > lo_cut))]:
        m = m0 & valid
        js = GROUPS["head(0-10)"]
        ry = np.abs(acc_raw[m][:, js, 1]).mean(); ty = np.abs(acc_tgt[m][:, js, 1]).mean()
        rest_rows.append({"time_since_rep_end_s": name, "n_frames": int(m.sum()),
                          "raw_head_|a_y|": ry, "target_head_|a_y|": ty, "ratio_head_y": ty / ry,
                          "|a| foot_y": np.abs(acc_foot[m]).mean(), "|a| 2D hip": np.nanmean(np.abs(acc_2d_hip[m]))})
rest_by_gap = pd.DataFrame(rest_rows)
rest_by_gap.to_csv(os.path.join(TAB, "e1s_h4_rest_time_since_rep.csv"), index=False)

# rest 구간별(각 rep 사이) 배율
gap_rows = []
for k in range(len(reps) - 1):
    a, b = reps.end_f[k] + 1, reps.start_f[k + 1] - 1
    m = np.zeros(T, bool); m[a:b + 1] = True; m &= valid
    js = GROUPS["head(0-10)"]
    gap_rows.append({"rest": f"rep{k+1}→rep{k+2}", "frames": f"{a}-{b}", "n": int(m.sum()),
                     "raw_head": np.abs(acc_raw[m][:, js, 1]).mean(), "target_head": np.abs(acc_tgt[m][:, js, 1]).mean(),
                     "ratio": np.abs(acc_tgt[m][:, js, 1]).mean() / np.abs(acc_raw[m][:, js, 1]).mean(),
                     "|a| foot_y": np.abs(acc_foot[m]).mean()})
gap_df = pd.DataFrame(gap_rows)
gap_df.to_csv(os.path.join(TAB, "e1s_h4_rest_segments.csv"), index=False)

fig, ax = plt.subplots(3, 1, figsize=(13, 9), sharex=True)
for a_ in ax:
    for s, e in [(0, reps.start_f.min() - 1)]:
        a_.axvspan(t[s], t[e], color="#d9d9d9", alpha=0.6, lw=0)
    for k in range(len(reps) - 1):
        a_.axvspan(t[reps.end_f[k] + 1], t[reps.start_f[k + 1] - 1], color="#c7e9c0", alpha=0.6, lw=0)
    a_.grid(alpha=0.3)
ax[0].plot(t, np.abs(acc_raw[:, 0, 1]), "C3", lw=0.9, label="raw nose |a_y|")
ax[0].plot(t, np.abs(acc_tgt[:, 0, 1]), "C0", lw=0.9, label="target nose |a_y|")
ax[0].set_ylim(0, 30); ax[0].set_ylabel("m/s²"); ax[0].legend(fontsize=8)
ax[0].set_title("(a) nose vertical |acceleration|: gray = prep, green = rest between reps")
ax[1].plot(t, np.abs(acc_foot), "k", lw=0.9, label="|a| of subtracted ground offset foot_y (L toe)")
ax[1].set_ylim(0, 30); ax[1].set_ylabel("m/s²"); ax[1].legend(fontsize=8)
ax[1].set_title("(b) acceleration of the per-frame ground offset (added to every joint in target)")
ax[2].plot(t, (hip_m - np.median(hip_m[prep])) * 100, "k", lw=1.2, label="2D hip height − standing (cm)")
ax[2].plot(t, (((target[:, 23, 1] + target[:, 24, 1]) / 2) - np.median(((target[:, 23, 1] + target[:, 24, 1]) / 2)[prep])) * 100,
           "C0", lw=1, label="target pelvis − standing (cm)")
ax[2].set_ylim(-25, 15); ax[2].set_ylabel("cm"); ax[2].set_xlabel("time [s]"); ax[2].legend(fontsize=8)
ax[2].set_title("(c) real vertical motion during rest: hip still settling after landing?")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1s_h4_quiet_definitions.png"), dpi=110); plt.close(fig)

# =====================================================================
# (2) 왼쪽 위팔: visibility vs 길이
# =====================================================================
print("world vs image visibility identical:", np.allclose(VIS_W, VIS_I))
VIS = VIS_W
J = {"shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16)}
vis_rows = []
for name, (l, r) in J.items():
    for side, j in [("L", l), ("R", r)]:
        v = VIS[:, j]
        vis_rows.append({"joint": f"{name}_{side}({j})", "mean": v.mean(), "median": np.median(v), "min": v.min(),
                         "frac<0.5": (v < 0.5).mean(), "frac<0.8": (v < 0.8).mean(),
                         "mean_prep": v[prep].mean(), "mean_rep": v[rep > 0].mean(),
                         "mean_airborne": v[state == "airborne"].mean()})
vis_df = pd.DataFrame(vis_rows)
vis_df.to_csv(os.path.join(TAB, "e1s_arm_visibility.csv"), index=False)

L_up = np.linalg.norm(raw[:, 11] - raw[:, 13], axis=1)
R_up = np.linalg.norm(raw[:, 12] - raw[:, 14], axis=1)
L_fore = np.linalg.norm(raw[:, 13] - raw[:, 15], axis=1)
R_fore = np.linalg.norm(raw[:, 14] - raw[:, 16], axis=1)
L_up2d = np.linalg.norm(IMG[:, 11] - IMG[:, 13], axis=1)
R_up2d = np.linalg.norm(IMG[:, 12] - IMG[:, 14], axis=1)
corr_rows = []
for side, length, js in [("L upper arm 11-13", L_up, (11, 13)), ("R upper arm 12-14", R_up, (12, 14)),
                         ("L forearm 13-15", L_fore, (13, 15)), ("R forearm 14-16", R_fore, (14, 16))]:
    for vname, v in [("elbow vis", VIS[:, js[1]] if js[1] in (13, 14) else VIS[:, js[0]]),
                     ("min vis of 2 ends", np.minimum(VIS[:, js[0]], VIS[:, js[1]]))]:
        pr, pp = pearsonr(v, length); sr, sp = spearmanr(v, length)
        corr_rows.append({"bone": side, "visibility": vname, "mean_len_m": length.mean(), "cv": length.std() / length.mean(),
                          "pearson_r": pr, "pearson_p": pp, "spearman_rho": sr, "spearman_p": sp})
corr_df = pd.DataFrame(corr_rows)
corr_df.to_csv(os.path.join(TAB, "e1s_arm_vis_length_corr.csv"), index=False)

# 가시성 높은 프레임만 쓰면 CV/비대칭이 줄어드는가
thr_rows = []
for thr in [0.0, 0.5, 0.8, 0.9, 0.95]:
    mL = VIS[:, 13] >= thr; mR = VIS[:, 14] >= thr
    thr_rows.append({"elbow_vis_threshold": thr, "L_frames": int(mL.sum()), "R_frames": int(mR.sum()),
                     "L_upper_mean_m": L_up[mL].mean() if mL.any() else np.nan,
                     "L_upper_cv": L_up[mL].std() / L_up[mL].mean() if mL.sum() > 2 else np.nan,
                     "R_upper_mean_m": R_up[mR].mean() if mR.any() else np.nan,
                     "R_upper_cv": R_up[mR].std() / R_up[mR].mean() if mR.sum() > 2 else np.nan})
thr_df = pd.DataFrame(thr_rows)
thr_df.to_csv(os.path.join(TAB, "e1s_arm_vis_threshold.csv"), index=False)

# 2D에서도 좌우 위팔 길이가 다른가 (3D 깊이 추정 문제인지, 2D 위치부터 틀렸는지)
arm2d = {"L_upper_2d_px_median": float(np.median(L_up2d)), "R_upper_2d_px_median": float(np.median(R_up2d)),
         "L_upper_2d_cv": float(L_up2d.std() / L_up2d.mean()), "R_upper_2d_cv": float(R_up2d.std() / R_up2d.mean()),
         "L_upper_3d_median": float(np.median(L_up)), "R_upper_3d_median": float(np.median(R_up)),
         "L_dz_shoulder_elbow_median_m": float(np.median(np.abs(raw[:, 11, 2] - raw[:, 13, 2]))),
         "R_dz_shoulder_elbow_median_m": float(np.median(np.abs(raw[:, 12, 2] - raw[:, 14, 2]))),
         "L_upper_xy_only_median_m": float(np.median(np.linalg.norm(raw[:, 11, :2] - raw[:, 13, :2], axis=1))),
         "R_upper_xy_only_median_m": float(np.median(np.linalg.norm(raw[:, 12, :2] - raw[:, 14, :2], axis=1))),
         # 3D 길이가 2D 투영 길이를 그대로 따라가는가 (깊이 보정 실패 여부)
         "corr_L_2d_vs_3d_length": float(pearsonr(L_up2d, L_up)[0]),
         "corr_R_2d_vs_3d_length": float(pearsonr(R_up2d, R_up)[0]),
         # 몸이 비스듬한 정도: 어깨선의 수평면 각도 (z = 깊이, + = 카메라에서 먼 쪽)
         "shoulder_dz_L_minus_R_median_m": float(np.median(raw[:, 11, 2] - raw[:, 12, 2])),
         "shoulder_yaw_deg_median": float(np.degrees(np.median(np.arctan2(raw[:, 11, 2] - raw[:, 12, 2],
                                                                           raw[:, 11, 0] - raw[:, 12, 0])))),
         "elbow_z_minus_shoulder_z_L_median_m": float(np.median(raw[:, 13, 2] - raw[:, 11, 2])),
         "elbow_z_minus_shoulder_z_R_median_m": float(np.median(raw[:, 14, 2] - raw[:, 12, 2]))}
pd.DataFrame([arm2d]).to_csv(os.path.join(TAB, "e1s_arm_2d_vs_3d.csv"), index=False)

# 상태별 위팔 길이 / 2D 길이 / 팔꿈치 깊이 / visibility
st_rows = []
for sname, m in [("prep", prep), ("ground (in rep)", (state == "ground") & (rep > 0)), ("rest", rest),
                 ("airborne", state == "airborne"), ("all", np.ones(T, bool))]:
    st_rows.append({"state": sname, "n": int(m.sum()),
                    "L_len_m": L_up[m].mean(), "L_cv": L_up[m].std() / L_up[m].mean(),
                    "R_len_m": R_up[m].mean(), "R_cv": R_up[m].std() / R_up[m].mean(),
                    "L_len_2d_px": L_up2d[m].mean(), "R_len_2d_px": R_up2d[m].mean(),
                    "L_vis13": VIS[m, 13].mean(), "R_vis14": VIS[m, 14].mean()})
st_df = pd.DataFrame(st_rows)
st_df.to_csv(os.path.join(TAB, "e1s_arm_by_state.csv"), index=False)

# 그림
fig = plt.figure(figsize=(15, 10))
gs = fig.add_gridspec(3, 4)
a0 = fig.add_subplot(gs[0, :3])
for j, c, ls in [(11, "C0", "-"), (13, "C0", "--"), (15, "C0", ":"), (12, "C1", "-"), (14, "C1", "--"), (16, "C1", ":")]:
    a0.plot(t, VIS[:, j], c, ls=ls, lw=1, label=f"{j}")
a0.set_ylabel("visibility"); a0.legend(ncol=6, fontsize=7, title="blue = L(11,13,15), orange = R(12,14,16)", title_fontsize=7)
a0.set_title("(a) arm landmark visibility")
a1 = fig.add_subplot(gs[1, :3], sharex=a0)
a1.plot(t, L_up, "C0", lw=1.2, label="L upper arm 11-13 (3D m)"); a1.plot(t, R_up, "C1", lw=1.2, label="R upper arm 12-14 (3D m)")
a1.set_ylabel("length [m]"); a1.set_xlabel("time [s]"); a1.legend(fontsize=8); a1.set_title("(b) upper-arm length (raw 3D)")
for a_ in (a0, a1):
    for _, r in reps.iterrows():
        a_.axvspan(t[r.takeoff_f], t[r.landing_f - 1], color="#9ecae1", alpha=0.4, lw=0)
    a_.grid(alpha=0.3)
a2 = fig.add_subplot(gs[0:2, 3])
a2.scatter(VIS[:, 13], L_up, s=8, c="C0", alpha=0.6, label="L (vis13, len 11-13)")
a2.scatter(VIS[:, 14], R_up, s=8, c="C1", alpha=0.6, label="R (vis14, len 12-14)")
lr = corr_df[(corr_df.bone == "L upper arm 11-13") & (corr_df.visibility == "elbow vis")].iloc[0]
rr = corr_df[(corr_df.bone == "R upper arm 12-14") & (corr_df.visibility == "elbow vis")].iloc[0]
a2.set_xlabel("elbow visibility"); a2.set_ylabel("upper-arm length [m]")
a2.set_title(f"(c) L ρ={lr.spearman_rho:.2f}, R ρ={rr.spearman_rho:.2f} (Spearman)", fontsize=9); a2.legend(fontsize=7)
# 길이가 가장 짧은/긴 프레임 영상
cap = cv2.VideoCapture(VIDEO)
for i, (f, ttl) in enumerate([(int(np.argmin(L_up)), "L upper arm shortest"), (int(np.argmax(L_up)), "L upper arm longest"),
                               (int(np.argmin(VIS[:, 13])), "L elbow vis lowest"), (int(np.argmax(VIS[:, 13])), "L elbow vis highest")]):
    a_ = fig.add_subplot(gs[2, i])
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
    a_.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    p = IMG[f]
    for j, k in [(11, 13), (13, 15)]:
        a_.plot([p[j, 0], p[k, 0]], [p[j, 1], p[k, 1]], color="C0", lw=2.5)
    for j, k in [(12, 14), (14, 16)]:
        a_.plot([p[j, 0], p[k, 0]], [p[j, 1], p[k, 1]], color="C1", lw=2.5)
    a_.scatter(p[[11, 13, 15], 0], p[[11, 13, 15], 1], c="C0", s=15, zorder=3)
    cy = p[[11, 12], 1].mean()
    a_.set_xlim(p[[11, 12], 0].mean() - 260, p[[11, 12], 0].mean() + 260); a_.set_ylim(cy + 330, cy - 200)
    a_.set_title(f"{ttl} f={f}\nL len {L_up[f]:.3f} m, vis13 {VIS[f, 13]:.2f} | R len {R_up[f]:.3f}", fontsize=8)
    a_.axis("off")
cap.release()
fig.suptitle("E1 supplement: left upper arm (blue = person's L, image right) vs right (orange)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e1s_arm_visibility.png"), dpi=100); plt.close(fig)

pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("\n[H4 by quiet definition]\n", h4def.round(2).to_string(index=False))
print("\n[H4 cause]\n", cause.round(2).to_string(index=False))
print("\n[rest by time since rep end]\n", rest_by_gap.round(2).to_string(index=False))
print("\n[rest segments]\n", gap_df.round(2).to_string(index=False))
print("\n[visibility]\n", vis_df.round(3).to_string(index=False))
print("\n[corr]\n", corr_df.round(3).to_string(index=False))
print("\n[vis threshold]\n", thr_df.round(3).to_string(index=False))
print("\n[2D vs 3D]\n", pd.Series(arm2d).round(3).to_string())
print("\n[arm by state]\n", st_df.round(3).to_string(index=False))
