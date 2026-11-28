"""실험 B (E2): H7 점프 복원 비교.

방법: target(제공 함수 결과) / (a) 2D 골반 오프셋 / (b) 탄도 포물선(골격 g, 9.81) / (b-feet) 비교용
평가: 각 방법을 만들 때 쓰지 않은 지표로 평가 (순환 여부는 EXPERIMENTS.md E2 표 참고)

실행 (프로젝트 루트에서):  python scripts/exp_b_jump_recovery.py
입력: data/raw_keypoints/*.npz, data/output/tables/e1_frame_labels.csv, e1_reps.csv
출력: data/output/tables/e2_*.csv, data/output/figures/e2_*.png
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, create_height_corrected_target, recover_jump_ballistic, airborne_segments)
from experiments.experimental_methods import recover_jump_2d  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")

z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"]); DT = 1 / FPS
IMG = z["image"][..., :2]
raw = load_raw_keypoints(NPZ)
target = create_height_corrected_target(raw)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
T = len(raw); t = np.arange(T) / FPS
state, rep_id = lab.state.values, lab.rep.values
air = state == "airborne"
prep = state == "prep"
hip2d = lab.hip_height_m.values          # 2D 골반 높이 (골격 단위)
foot2d = lab.clearance_min_m.values      # 2D 가장 낮은 발 높이 (골격 단위)
G_SKEL = float(reps.g_est_hip_mps2.mean())   # E1 중력 검증 (골격 단위)
G_SI = 9.81
segs = airborne_segments(air)
assert len(segs) == len(reps)

# 정지 프레임 (E1 보완): prep + 쉬는 구간 중심부(직전 rep 종료 후 > 0.3 s, 다음 rep 시작 전 > 0.3 s)
since = np.full(T, np.inf); until = np.full(T, np.inf)
for f in range(T):
    p = reps[reps.end_f < f]; n = reps[reps.start_f > f]
    if len(p): since[f] = (f - p.end_f.max()) / FPS
    if len(n): until[f] = (n.start_f.min() - f) / FPS
rest = (state == "ground") & (rep_id == 0)
quiet = prep | (rest & (since > 0.3) & (until > 0.3))

# ---------------------------------------------------------------------
# 방법별 시퀀스
# ---------------------------------------------------------------------
B_SKEL, B_SI = f"(b) g={G_SKEL:.2f}", "(b) g=9.81"
METHODS = {
    "target": target,
    "(a) pad=0": recover_jump_2d(target, air, hip2d, n_ref=1, pad=0)[0],
    "(a) pad=3": recover_jump_2d(target, air, hip2d, n_ref=1, pad=3)[0],
    B_SKEL: recover_jump_ballistic(target, air, FPS, G_SKEL)[0],
    B_SI: recover_jump_ballistic(target, air, FPS, G_SI)[0],
    # 비교용(ablation)
    "(a) n_ref=3 [1st try]": recover_jump_2d(target, air, hip2d, n_ref=3, pad=0)[0],
    f"(b-feet) g={G_SKEL:.2f} [ablation]": recover_jump_ballistic(target, air, FPS, G_SKEL, anchor="feet")[0],
}
COLORS = {"target": "C7", "(a) pad=0": "C0", "(a) pad=3": "C9", B_SKEL: "C2", B_SI: "C1"}
MAIN = list(COLORS)

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)


def acc1(y):
    a = np.full_like(y, np.nan)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


def mean_sd(x):
    x = np.asarray(x, float)
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


# 땅 프레임은 그대로인지 (pad>0 인 (a)만 경계 근처 땅 프레임을 바꿈)
changed_ground = {k: int((~np.isclose(s[:, :, 1], target[:, :, 1]).all(axis=1) & ~air).sum()) for k, s in METHODS.items()}
print("ground frames changed:", changed_ground)

ref_pel = hip2d - np.median(hip2d[prep])          # 2D 골반 (서 있을 때 기준)
acc_hip2d = acc1(hip2d)

rows = []
for mname, s in METHODS.items():
    P = pel(s); LF = lowfoot(s); A = acc1(P)
    Pn = P - np.median(P[prep])
    acc_head_q = np.abs(acc1(s[:, 0, 1]))
    for (sf, ef), (_, r) in zip(segs, reps.iterrows()):
        n = ef - sf + 1
        Tair = n / FPS
        seg = np.arange(sf, ef + 1)
        # 1) 체공시간 점프 높이 vs 복원 골반(최고점) − 골반(이륙 순간)
        p_takeoff = (P[sf - 1] + P[sf]) / 2            # 이륙 순간 = s−0.5 프레임
        rise = P[seg].max() - p_takeoff
        h_skel = G_SKEL * Tair ** 2 / 8
        h_si = G_SI * Tair ** 2 / 8
        # 2) airborne 골반 가속도, 포물선 R²
        a_in = A[sf + 1:ef]                             # 양 끝 제외(경계 차분이 땅 프레임을 포함)
        tt = t[seg] - t[seg].mean()
        coef = np.polyfit(tt, P[seg], 2)
        res = P[seg] - np.polyval(coef, tt)
        r2 = 1 - res.var() / P[seg].var() if P[seg].var() > 0 else np.nan
        # 3) 2D 발 높이 vs 3D 가장 낮은 발 높이 (airborne)
        fe = LF[seg] - foot2d[seg]
        # 4) 경계: 속도 변화(Δv = 경계 프레임의 2차 차분 × dt), 전후 3프레임 최대 |a|
        dv_to = A[sf - 1] * DT
        dv_ld = A[ef] * DT
        dv_to_2d = acc_hip2d[sf - 1] * DT
        dv_ld_2d = acc_hip2d[ef] * DT
        amax_to = np.nanmax(np.abs(A[sf - 3:sf + 3]))
        amax_ld = np.nanmax(np.abs(A[ef - 2:ef + 4]))
        # 참고: airborne 골반 RMSE vs 2D
        rmse2d = np.sqrt(np.mean((Pn[seg] - ref_pel[seg]) ** 2))
        rows.append({
            "method": mname, "rep": r.rep, "n_air": n, "airtime_s": Tair,
            "M1_rise_apex_minus_takeoff_m": rise,
            "M1_h_airtime_gskel_m": h_skel, "M1_h_airtime_g981_m": h_si,
            "M1_err_vs_gskel_m": rise - h_skel, "M1_err_vs_g981_m": rise - h_si,
            "M2_mean_a_y_airborne": np.nanmean(a_in), "M2_g_fit": -2 * coef[0], "M2_parabola_r2": r2,
            "M3_foot_rmse_m": np.sqrt(np.mean(fe ** 2)), "M3_foot_mean_err_m": fe.mean(),
            "M3_foot_peak_3d_m": LF[seg].max(), "M3_foot_peak_2d_m": foot2d[seg].max(),
            "M3_foot_peak_err_m": LF[seg].max() - foot2d[seg].max(),
            "M4_dv_takeoff_mps": dv_to, "M4_dv_landing_mps": dv_ld,
            "M4_dv_takeoff_2dref_mps": dv_to_2d, "M4_dv_landing_2dref_mps": dv_ld_2d,
            "M4_amax_takeoff_pm3": amax_to, "M4_amax_landing_pm3": amax_ld,
            "REF_airborne_pelvis_rmse_vs_2d_m": rmse2d,
            "below0_airborne_lowfoot_ratio": float(np.mean(LF[seg] < -1e-9)),
        })
per_rep = pd.DataFrame(rows)
per_rep.to_csv(os.path.join(TAB, "e2_per_rep.csv"), index=False)

# 5) 땅 구간 성능 유지 + 전체 지표 (방법별 1개 값)
glob_rows = []
for mname, s in METHODS.items():
    P = pel(s); Pn = P - np.median(P[prep])
    g_err = Pn[~air] - ref_pel[~air]
    head_q = np.nanmean(np.abs(acc1(s[:, 0:11, 1])[quiet]))
    head_q_raw = np.nanmean(np.abs(acc1(raw[:, 0:11, 1])[quiet]))
    LFg = lowfoot(s)[~air]
    glob_rows.append({
        "method": mname, "ground_frames_changed": changed_ground[mname],
        "M5_ground_pelvis_rmse_m": np.sqrt(np.mean(g_err ** 2)),
        "M5_ground_lowfoot_mean_cm": LFg.mean() * 100, "M5_ground_lowfoot_max_cm": LFg.max() * 100,
        "M5_below_floor_any_joint_ratio": float(np.mean(s[:, :, 1].min(axis=1) < -1e-9)),
        "M5_below_floor_airborne_ratio": float(np.mean(s[air, :, 1].min(axis=1) < -1e-9)),
        "M5_jitter_head_ratio_quiet": head_q / head_q_raw,
        "REF_airborne_pelvis_rmse_vs_2d_m": np.sqrt(np.mean((Pn[air] - ref_pel[air]) ** 2)),
        "M3_foot_rmse_all_airborne_m": np.sqrt(np.mean((lowfoot(s)[air] - foot2d[air]) ** 2)),
        # 공중 구간 떨림: 코(0) y 가속도의 프레임 간 변화량 RMS (매끄러울수록 작음)
        "airborne_nose_jerk_rms": np.sqrt(np.nanmean((np.diff(acc1(s[:, 0, 1])) / DT)[air[:-1]] ** 2)),
    })
glob = pd.DataFrame(glob_rows)
glob.to_csv(os.path.join(TAB, "e2_global.csv"), index=False)

# rep별 평균 ± SD 요약
summ_cols = ["M1_rise_apex_minus_takeoff_m", "M1_err_vs_gskel_m", "M1_err_vs_g981_m",
             "M2_mean_a_y_airborne", "M2_g_fit", "M2_parabola_r2",
             "M3_foot_rmse_m", "M3_foot_peak_err_m",
             "M4_dv_takeoff_mps", "M4_dv_landing_mps", "M4_amax_takeoff_pm3", "M4_amax_landing_pm3",
             "REF_airborne_pelvis_rmse_vs_2d_m", "below0_airborne_lowfoot_ratio"]
summary = per_rep.groupby("method", sort=False)[summ_cols].agg(lambda x: mean_sd(x)).T
summary.to_csv(os.path.join(TAB, "e2_summary_mean_sd.csv"))
ref_rows = {"h_airtime_gskel_m": mean_sd(per_rep[per_rep.method == "target"].M1_h_airtime_gskel_m),
            "h_airtime_g981_m": mean_sd(per_rep[per_rep.method == "target"].M1_h_airtime_g981_m),
            "2D foot peak": mean_sd(per_rep[per_rep.method == "target"].M3_foot_peak_2d_m),
            "2D hip dv takeoff": mean_sd(per_rep[per_rep.method == "target"].M4_dv_takeoff_2dref_mps),
            "2D hip dv landing": mean_sd(per_rep[per_rep.method == "target"].M4_dv_landing_2dref_mps)}

# 2D 골반 자체의 경계 |a| (참고: 실제 움직임 + 2D 노이즈)
ref_amax = [(np.nanmax(np.abs(acc_hip2d[sf - 3:sf + 3])), np.nanmax(np.abs(acc_hip2d[ef - 2:ef + 4]))) for sf, ef in segs]
ref_rows["2D hip amax takeoff ±3"] = mean_sd([a for a, _ in ref_amax])
ref_rows["2D hip amax landing ±3"] = mean_sd([b for _, b in ref_amax])
pd.Series(ref_rows).to_csv(os.path.join(TAB, "e2_reference_values.csv"))

# ---------------------------------------------------------------------
# 그림 1: 시계열
# ---------------------------------------------------------------------
def shade(ax):
    for sf, ef in segs:
        ax.axvspan(t[sf] - DT / 2, t[ef] + DT / 2, color="#9ecae1", alpha=0.45, lw=0)
    ax.axvspan(0, t[reps.start_f.min()], color="#d9d9d9", alpha=0.5, lw=0)
    ax.grid(alpha=0.3)


fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax[0].plot(t, ref_pel, "k", lw=2.2, label="2D hip (reference)")
for m in MAIN:
    P = pel(METHODS[m]); ax[0].plot(t, P - np.median(P[prep]), color=COLORS[m], lw=1.3, label=m)
ax[0].set_ylabel("pelvis height − standing [skeleton m]"); ax[0].legend(fontsize=8, ncol=5, loc="lower left")
ax[0].set_title("(a) pelvis height")
ax[1].plot(t, foot2d, "k", lw=2.2, label="2D lowest foot (reference)")
for m in MAIN:
    ax[1].plot(t, lowfoot(METHODS[m]), color=COLORS[m], lw=1.3, label=m)
ax[1].set_ylabel("lowest foot height [skeleton m]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8, ncol=5)
ax[1].set_title("(b) lowest foot height above floor (y=0)")
for a_ in ax:
    shade(a_)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e2_timeseries.png"), dpi=110); plt.close(fig)

# 그림 2: rep별 확대 (골반·발, 경계 표시)
fig, axs = plt.subplots(2, len(segs), figsize=(4.2 * len(segs), 7.5), sharey="row")
for i, (sf, ef) in enumerate(segs):
    w = np.arange(sf - 12, min(T, ef + 13))
    for row, (getter, ref, ttl) in enumerate([(lambda s: pel(s) - np.median(pel(s)[prep]), ref_pel, "pelvis − standing"),
                                              (lowfoot, foot2d, "lowest foot")]):
        a_ = axs[row, i]
        a_.plot(t[w], ref[w], "k", lw=2.2, label="2D ref")
        for m in MAIN:
            a_.plot(t[w], getter(METHODS[m])[w], ".-", color=COLORS[m], lw=1.1, ms=3, label=m)
        a_.axvspan(t[sf] - DT / 2, t[ef] + DT / 2, color="#9ecae1", alpha=0.45, lw=0)
        a_.axvline((sf - 0.5) * DT, color="r", ls=":", lw=1); a_.axvline((ef + 0.5) * DT, color="r", ls=":", lw=1)
        a_.set_title(f"rep{i+1} {ttl}", fontsize=9); a_.grid(alpha=0.3)
        if i == 0:
            a_.set_ylabel("skeleton m")
axs[0, 0].legend(fontsize=7)
fig.suptitle("E2 per-rep zoom: red dotted = takeoff / landing instant", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e2_rep_zoom.png"), dpi=105); plt.close(fig)

# 그림 3: 최고점 스켈레톤 비교 (앞에서 본 x–y)
cap = cv2.VideoCapture(VIDEO)
fig, axs = plt.subplots(2, len(segs), figsize=(4.2 * len(segs), 10))
for i, (_, r) in enumerate(reps.iterrows()):
    f = int(r.apex_f)
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
    a_ = axs[0, i]; a_.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    a_.set_xlim(250, 930); a_.set_ylim(1700, 150); a_.axis("off")
    a_.set_title(f"rep{r.rep} apex f={f}  (2D foot {foot2d[f]:.2f} m)", fontsize=9)
    a_ = axs[1, i]
    for k, m in enumerate(MAIN):
        p = METHODS[m][f].copy(); p[:, 0] += (k - 2) * 0.5
        for j1, j2 in POSE_CONNECTIONS:
            a_.plot([p[j1, 0], p[j2, 0]], [p[j1, 1], p[j2, 1]], color=COLORS[m], lw=2)
        a_.scatter(p[:, 0], p[:, 1], s=6, color=COLORS[m])
        a_.text(p[:, 0].mean(), -0.12, m.replace(" ", "\n", 1), ha="center", fontsize=7, color=COLORS[m])
    a_.axhline(0, color="k", lw=1.2); a_.axhline(foot2d[f], color="k", ls="--", lw=0.8)
    a_.text(-1.1, foot2d[f] + 0.02, "2D foot height", fontsize=7)
    a_.set_xlim(-1.3, 1.3); a_.set_ylim(-0.2, 2.2); a_.set_aspect("equal"); a_.grid(alpha=0.3)
    if i == 0:
        a_.set_ylabel("y [skeleton m]  (floor = 0)")
cap.release()
fig.suptitle("E2 apex skeletons (front view, side by side): target / (a) pad=0 / (a) pad=3 / (b) g_skel / (b) 9.81", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e2_apex_skeletons.png"), dpi=100); plt.close(fig)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(f"G_SKEL = {G_SKEL:.3f}")
print("\n[summary mean ± SD over reps]\n", summary.to_string())
print("\n[global]\n", glob.round(4).to_string(index=False))
print("\n[reference]\n", pd.Series(ref_rows).to_string())
print("\n[per rep: M1, M3, M4]\n", per_rep[["method", "rep", "M1_rise_apex_minus_takeoff_m", "M1_h_airtime_gskel_m",
                                         "M3_foot_peak_3d_m", "M3_foot_peak_2d_m", "M4_dv_takeoff_mps",
                                         "M4_dv_landing_mps", "M4_dv_takeoff_2dref_mps", "M4_dv_landing_2dref_mps"]].round(3).to_string(index=False))
