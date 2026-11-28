"""실험 C (E3): H11 이륙·착지 순간의 소수 프레임 추정, H12 '9.81이 이긴 이유' 요인 분석.

H11: 2D 발 높이가 임계값을 지나는 시점을 프레임 사이 선형 보간 → t0, t1 (임계값 민감도 포함)
     독립 확인: 2D 골반 가속도(착지 감속 피크, −g/2 통과 시점)
H12: (T: 라벨 / 보간) × (g: 골격 / 9.81) × (시작점: target 골반 / 2D 골반 1프레임) = 8조합 비교, 요인 효과(main effect)

실행 (프로젝트 루트에서):  python scripts/exp_c_contact_timing.py
출력: data/output/tables/e3_*.csv, data/output/figures/e3_*.png
"""
import os
import sys
import itertools

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (load_raw_keypoints, create_height_corrected_target,  # noqa: E402
                                          recover_jump_ballistic, airborne_segments)

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")

z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"]); DT = 1 / FPS
raw = load_raw_keypoints(NPZ)
target = create_height_corrected_target(raw)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
T = len(raw); t = np.arange(T) / FPS
state = lab.state.values
air = state == "airborne"; prep = state == "prep"
hip2d = lab.hip_height_m.values
clear = lab.clearance_min_m.values
G_SKEL = float(reps.g_est_hip_mps2.mean()); G_SI = 9.81
segs = airborne_segments(air)
pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)


def acc1(y):
    a = np.full_like(y, np.nan, dtype=float)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.3f} ± {np.nanstd(x, ddof=1):.3f}"


def refine_peak(a, k):
    """정수 프레임 k의 피크를 이웃 3점 포물선으로 소수 프레임 보정"""
    if 0 < k < len(a) - 1 and np.isfinite(a[k - 1:k + 2]).all():
        den = a[k - 1] - 2 * a[k] + a[k + 1]
        if den != 0:
            return k + 0.5 * (a[k - 1] - a[k + 1]) / den
    return float(k)


A2 = acc1(hip2d)
A2s = pd.Series(A2).rolling(3, center=True, min_periods=1).mean().values   # 3프레임 이동평균(2D 노이즈 완화)

# =====================================================================
# 0) 검토 내용 재현: 착지 부근 한 프레임 Δv
# =====================================================================
b981_label = recover_jump_ballistic(target, air, FPS, G_SI)[0]
Ab = acc1(pel(b981_label))
rows = []
for k, name in [(-1, "last airborne − 1"), (0, "last airborne (E2 metric)"), (1, "first ground"), (2, "first ground + 1")]:
    rows.append({"frame": name, "(b) 9.81 label-T dv": ms([Ab[e + k] * DT for s, e in segs]),
                 "2D hip dv": ms([A2[e + k] * DT for s, e in segs])})
single_dv = pd.DataFrame(rows)
single_dv.to_csv(os.path.join(TAB, "e3_singleframe_dv.csv"), index=False)

# =====================================================================
# 1) H11: 임계값 통과 시점 (선형 보간)
# =====================================================================
def crossing_times(c, s, e, thr):
    """2D 발 높이 c가 thr를 위로/아래로 지나는 시점(소수 프레임). 정점 기준 가장 가까운 통과."""
    apex = s + int(np.argmax(c[s:e + 1]))
    k = apex
    while k > 0 and c[k] > thr:
        k -= 1
    f0 = k + (thr - c[k]) / (c[k + 1] - c[k])            # c[k] <= thr < c[k+1]
    k = apex
    while k < len(c) - 1 and c[k] > thr:
        k += 1
    f1 = (k - 1) + (c[k - 1] - thr) / (c[k - 1] - c[k])  # c[k-1] > thr >= c[k]
    return f0, f1


ground_noise_cm = 1.4826 * np.median(np.abs(clear[~air] - np.median(clear[~air]))) * 100
ground_median_cm = np.median(clear[~air]) * 100
# 사전에 정한 규칙: 땅 구간 발 높이 분포의 중앙값 + 3σ (평가 지표로 고르지 않음)
#   (첫 시도: 0 + 3σ = 1.51 cm → 땅 중앙값이 −0.82 cm라 실제로는 중앙값 + 4.6σ 였음 → 수정)
NEW_THR_CM = ground_median_cm + 3 * ground_noise_cm
THRS = sorted({round(ground_median_cm, 2), -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.3, 5.0, 8.0, round(NEW_THR_CM, 2)})

sweep, sweep_rep = [], []
for thr in THRS:
    f0s, f1s = [], []
    for i, (s, e) in enumerate(segs):
        f0, f1 = crossing_times(clear, s, e, thr / 100)
        f0s.append(f0); f1s.append(f1)
        sweep_rep.append({"thr_cm": thr, "rep": i + 1, "t0_frame": f0, "t1_frame": f1, "T_s": (f1 - f0) / FPS,
                          "t0_shift_vs_label": f0 - (s - 0.5), "t1_shift_vs_label": f1 - (e + 0.5)})
    f0s, f1s = np.array(f0s), np.array(f1s)
    Ts = (f1s - f0s) / FPS
    sweep.append({"thr_cm": thr, "rule": "median+3σ (chosen)" if np.isclose(thr, round(NEW_THR_CM, 2)) else
                  ("E1 label" if thr == 3.3 else ("ground median (noise level)" if np.isclose(thr, round(ground_median_cm, 2)) else "")),
                  "t0_shift_frames": ms(f0s - np.array([s - 0.5 for s, e in segs])),
                  "t1_shift_frames": ms(f1s - np.array([e + 0.5 for s, e in segs])),
                  "T_s": ms(Ts), "T_frames": ms(Ts * FPS),
                  "h_g8.16_m": ms(G_SKEL * Ts ** 2 / 8), "h_g9.81_m": ms(G_SI * Ts ** 2 / 8)})
sweep = pd.DataFrame(sweep); sweep_rep = pd.DataFrame(sweep_rep)
label_T = np.array([(e - s + 1) / FPS for s, e in segs])
sweep.to_csv(os.path.join(TAB, "e3_threshold_sweep.csv"), index=False)
sweep_rep.to_csv(os.path.join(TAB, "e3_threshold_per_rep.csv"), index=False)

# 독립 확인: 2D 골반 가속도 이벤트
G2 = G_SKEL  # 2D 골반에서 잰 중력 (같은 신호의 단위)
ev = []
for i, (s, e) in enumerate(segs):
    apex = s + int(np.argmax(hip2d[s:e + 1]))
    # 착지 감속 피크: 라벨 착지 프레임(e+1) ±3 프레임 창의 최대 가속도
    w = np.arange(e + 1 - 3, e + 1 + 4)
    kpk = w[np.nanargmax(A2[w])]; kpk_s = w[np.nanargmax(A2s[w])]
    # −g/2 통과(평활 가속도). 공중 노이즈를 피하려고 '힘이 큰 지점'에서 출발해 공중 쪽으로 따라감:
    #   착지 = 감속 피크에서 거꾸로 가며 처음 −g/2 아래로 내려가는 지점, 이륙 = 이륙 전 추진 피크에서 앞으로 가며 처음 −g/2 아래
    #   (첫 시도: 정점에서 출발 → 공중 노이즈가 −g/2를 넘나들어 T = 0.336 s 같은 엉뚱한 값)
    lv = -G2 / 2
    k = kpk_s
    while k > apex and not (A2s[k - 1] <= lv < A2s[k]):
        k -= 1
    ld_a = (k - 1) + (lv - A2s[k - 1]) / (A2s[k] - A2s[k - 1]) if k > apex else np.nan
    wp = np.arange(s - 8, s + 1)
    kp = wp[np.nanargmax(A2s[wp])]
    k = kp
    while k < apex and not (A2s[k] > lv >= A2s[k + 1]):
        k += 1
    to_a = k + (A2s[k] - lv) / (A2s[k] - A2s[k + 1]) if k < apex else np.nan
    ev.append({"rep": i + 1, "label_t0": s - 0.5, "label_t1": e + 0.5,
               "2D_decel_peak_frame_raw": refine_peak(A2, kpk), "2D_decel_peak_frame_smooth": refine_peak(A2s, kpk_s),
               "2D_takeoff_a_cross_-g/2": to_a, "2D_landing_a_cross_-g/2": ld_a})
ev = pd.DataFrame(ev)
TN = round(NEW_THR_CM, 2); TM = round(ground_median_cm, 2)
for thr in [3.3, TN, TM]:
    sr = sweep_rep[np.isclose(sweep_rep.thr_cm, thr)].reset_index(drop=True)
    ev[f"t0_thr{thr}"] = sr.t0_frame; ev[f"t1_thr{thr}"] = sr.t1_frame
ev.to_csv(os.path.join(TAB, "e3_events_2d.csv"), index=False)
ev_cmp = pd.DataFrame([{
    "comparison (frames)": name, "mean ± SD": ms(vals)} for name, vals in [
    ("2D decel peak (raw) − label t1", ev["2D_decel_peak_frame_raw"] - ev.label_t1),
    ("2D decel peak (smooth) − label t1", ev["2D_decel_peak_frame_smooth"] - ev.label_t1),
    ("2D a −g/2 crossing before decel peak (landing onset) − label t1", ev["2D_landing_a_cross_-g/2"] - ev.label_t1),
    (f"   … − t1(median+3σ = {TN} cm)", ev["2D_landing_a_cross_-g/2"] - ev[f"t1_thr{TN}"]),
    (f"   … − t1(median = {TM} cm)", ev["2D_landing_a_cross_-g/2"] - ev[f"t1_thr{TM}"]),
    ("2D a −g/2 crossing after push peak (takeoff) − label t0", ev["2D_takeoff_a_cross_-g/2"] - ev.label_t0),
    (f"   … − t0(median+3σ)", ev["2D_takeoff_a_cross_-g/2"] - ev[f"t0_thr{TN}"]),
    (f"   … − t0(median)", ev["2D_takeoff_a_cross_-g/2"] - ev[f"t0_thr{TM}"]),
    ("T from 2D accel crossings (s)", (ev["2D_landing_a_cross_-g/2"] - ev["2D_takeoff_a_cross_-g/2"]) / FPS),
]])
ev_cmp.to_csv(os.path.join(TAB, "e3_events_comparison.csv"), index=False)

NEW_TIMES = [(f0 / FPS, f1 / FPS) for f0, f1 in
             sweep_rep[np.isclose(sweep_rep.thr_cm, round(NEW_THR_CM, 2))][["t0_frame", "t1_frame"]].values]
LABEL_TIMES = [((s - 0.5) / FPS, (e + 0.5) / FPS) for s, e in segs]

# =====================================================================
# 2) H12: 8조합 비교
# =====================================================================
c_ground = np.median((hip2d - pel(target))[~air])
hip2d_t = hip2d - c_ground                        # 2D 골반을 target 골반 좌표계로 (땅 구간 중앙값 차이만큼 이동)
ref_pel = hip2d - np.median(hip2d[prep])

# 평가 프레임: 라벨 airborne ∪ 새 t0–t1 구간 (모든 조합에 같은 프레임)
eval_mask = air.copy()
for t0_, t1_ in NEW_TIMES:
    eval_mask |= (t > t0_) & (t < t1_)
eval_segs = airborne_segments(eval_mask)

quiet_like = prep  # jitter는 E2에서 모든 방법이 동일(×2.08)했으므로 여기서는 땅 프레임 변경 여부로 확인


def boundary_metrics(y, c, peak=False):
    """경계 프레임 c 기준 ±3 프레임: 순 속도 변화(Σa·dt), 총 변화(Σ|a|·dt), 감속 피크 시점"""
    a = acc1(y)
    w = np.arange(c - 3, c + 4)
    out = {"net_dv": np.nansum(a[w]) * DT, "total_abs_dv": np.nansum(np.abs(a[w])) * DT}
    if peak:
        k = w[np.nanargmax(a[w])]
        out["decel_peak_frame"] = refine_peak(a, k)
    return out


CONFIGS = []
for (tname, times), (gname, g), (aname, ap) in itertools.product(
        [("T_label", LABEL_TIMES), ("T_interp", NEW_TIMES)],
        [("g8.16", G_SKEL), ("g9.81", G_SI)],
        [("anchor_target", None), ("anchor_2D", hip2d_t)]):
    seq = recover_jump_ballistic(target, air, FPS, g, times=times, anchor_pelvis=ap)[0]
    CONFIGS.append((f"{tname} | {gname} | {aname}", tname, gname, aname, seq))

ref2d_land = [boundary_metrics(hip2d, e + 1, peak=True) for s, e in segs]
ref2d_to = [boundary_metrics(hip2d, s) for s, e in segs]
fr_rows = []
for cname, tname, gname, aname, seq in CONFIGS:
    P = pel(seq); Pn = P - np.median(P[prep]); LF = lowfoot(seq)
    changed_ground = int((~np.isclose(seq[:, :, 1], target[:, :, 1]).all(axis=1) & ~air).sum())
    jerk = np.sqrt(np.nanmean((np.diff(acc1(seq[:, 0, 1])) / DT)[eval_mask[:-1]] ** 2))
    for i, ((s, e), (es, ee)) in enumerate(zip(segs, eval_segs)):
        w = np.arange(es, ee + 1)
        bl = boundary_metrics(P, e + 1, peak=True); bt = boundary_metrics(P, s)
        fr_rows.append({
            "config": cname, "T": tname, "g": gname, "anchor": aname, "rep": i + 1,
            "foot_rmse_m": np.sqrt(np.mean((LF[w] - clear[w]) ** 2)),
            "apex_foot_err_m": LF[w].max() - clear[w].max(),
            "pelvis_rmse_vs_2d_m": np.sqrt(np.mean((Pn[w] - ref_pel[w]) ** 2)),
            "pelvis_apex_err_vs_2d_m": Pn[w].max() - ref_pel[w].max(),
            "land_net_dv": bl["net_dv"], "land_total_abs_dv": bl["total_abs_dv"],
            "land_peak_frame_err_vs_2d": bl["decel_peak_frame"] - ref2d_land[i]["decel_peak_frame"],
            "takeoff_net_dv": bt["net_dv"], "takeoff_total_abs_dv": bt["total_abs_dv"],
            "pos_jump_takeoff_cm": abs((P[es] - P[es - 1]) - (P[es - 1] - P[es - 2])) * 100,
            "ground_frames_changed": changed_ground, "airborne_nose_jerk_rms": jerk,
        })
fr = pd.DataFrame(fr_rows)
fr.to_csv(os.path.join(TAB, "e3_factorial_per_rep.csv"), index=False)
METRICS = ["foot_rmse_m", "apex_foot_err_m", "pelvis_rmse_vs_2d_m", "pelvis_apex_err_vs_2d_m",
           "land_net_dv", "land_total_abs_dv", "land_peak_frame_err_vs_2d",
           "takeoff_net_dv", "takeoff_total_abs_dv", "pos_jump_takeoff_cm", "ground_frames_changed",
           "airborne_nose_jerk_rms"]
fsum = fr.groupby("config", sort=False)[METRICS].agg(ms)
fsum.to_csv(os.path.join(TAB, "e3_factorial_summary.csv"))
ref_summary = pd.Series({
    "2D land_net_dv": ms([r["net_dv"] for r in ref2d_land]), "2D land_total_abs_dv": ms([r["total_abs_dv"] for r in ref2d_land]),
    "2D land_peak_frame (rel. label t1)": ms([r["decel_peak_frame"] - (e + 0.5) for r, (s, e) in zip(ref2d_land, segs)]),
    "2D takeoff_net_dv": ms([r["net_dv"] for r in ref2d_to]), "2D takeoff_total_abs_dv": ms([r["total_abs_dv"] for r in ref2d_to])})
ref_summary.to_csv(os.path.join(TAB, "e3_reference_2d.csv"))

# 요인 효과 (2^3 설계): 각 요인을 바꿨을 때 지표 평균 변화 (나머지 두 요인의 4조합 평균)
cm = fr.groupby(["T", "g", "anchor"])[METRICS].mean().reset_index()
me_rows = []
for factor, lo, hi in [("T", "T_label", "T_interp"), ("g", "g8.16", "g9.81"), ("anchor", "anchor_target", "anchor_2D")]:
    row = {"factor": f"{factor}: {lo} → {hi}"}
    for m in METRICS:
        row[m] = cm[cm[factor] == hi][m].mean() - cm[cm[factor] == lo][m].mean()
    me_rows.append(row)
me = pd.DataFrame(me_rows)
me.to_csv(os.path.join(TAB, "e3_main_effects.csv"), index=False)

# g 효과를 (T, 시작점) 조건별로: 9.81 − 8.16
ge_rows = []
for tn in ["T_label", "T_interp"]:
    for an in ["anchor_target", "anchor_2D"]:
        sub = fr[(fr["T"] == tn) & (fr.anchor == an)]
        a8 = sub[sub.g == "g8.16"].set_index("rep"); a9 = sub[sub.g == "g9.81"].set_index("rep")
        ge_rows.append({"T": tn, "anchor": an,
                        "foot_rmse g8.16": ms(a8.foot_rmse_m), "foot_rmse g9.81": ms(a9.foot_rmse_m),
                        "Δfoot_rmse (9.81−8.16)": ms(a9.foot_rmse_m - a8.foot_rmse_m),
                        "apex_foot_err g8.16": ms(a8.apex_foot_err_m), "apex_foot_err g9.81": ms(a9.apex_foot_err_m),
                        "pelvis_rmse g8.16": ms(a8.pelvis_rmse_vs_2d_m), "pelvis_rmse g9.81": ms(a9.pelvis_rmse_vs_2d_m),
                        "winner (foot rmse)": "9.81" if (a9.foot_rmse_m.mean() < a8.foot_rmse_m.mean()) else "8.16"})
ge = pd.DataFrame(ge_rows)
ge.to_csv(os.path.join(TAB, "e3_g_effect_by_condition.csv"), index=False)

# =====================================================================
# 그림
# =====================================================================
# (1) 임계값 → T, 경계 확대
fig = plt.figure(figsize=(15, 9))
gs = fig.add_gridspec(2, 4)
a0 = fig.add_subplot(gs[0, 0:2])
for i in range(len(segs)):
    sr = sweep_rep[sweep_rep.rep == i + 1]
    a0.plot(sr.thr_cm, sr.T_s * FPS, "o-", lw=1, ms=3, label=f"rep{i+1}")
a0.axvline(3.3, color="k", ls=":", lw=1); a0.text(3.4, a0.get_ylim()[0], " E1 label 5σ", fontsize=8)
a0.axvline(NEW_THR_CM, color="r", ls="--", lw=1); a0.text(NEW_THR_CM + 0.1, a0.get_ylim()[1] * 0.995, f" median+3σ={NEW_THR_CM:.2f}", fontsize=8, color="r", va="top")
a0.set_xlabel("threshold on 2D lowest-foot height [cm]"); a0.set_ylabel("flight time T [frames]")
a0.set_title("(a) H11 flight time vs threshold (linear interpolation)"); a0.legend(fontsize=8); a0.grid(alpha=0.3)
a1 = fig.add_subplot(gs[0, 2:4])
xs = sweep.thr_cm.values
Tm = np.array([float(v.split(" ± ")[0]) for v in sweep.T_s])
a1.plot(xs, G_SKEL * Tm ** 2 / 8, "C2o-", label="g = 8.16  (g·T²/8)")
a1.plot(xs, G_SI * Tm ** 2 / 8, "C1o-", label="g = 9.81")
a1.axhline(0.298, color="C0", ls="--", lw=1, label="2D hip rise takeoff→apex (E2 (a)) 0.298")
a1.set_xlabel("threshold [cm]"); a1.set_ylabel("predicted jump height [skeleton m]"); a1.legend(fontsize=8); a1.grid(alpha=0.3)
a1.set_title("(b) predicted height from flight time")
for i, (s, e) in enumerate(segs):
    a_ = fig.add_subplot(gs[1, i])
    w = np.arange(e - 4, e + 7)
    a_.plot(w, clear[w] * 100, "k.-", label="2D lowest foot [cm]")
    a_.axhline(3.3, color="k", ls=":", lw=0.8); a_.axhline(NEW_THR_CM, color="r", ls="--", lw=0.8)
    a_.axvline(e + 0.5, color="k", ls=":", lw=1, label="label t1")
    sr = sweep_rep[(sweep_rep.rep == i + 1) & np.isclose(sweep_rep.thr_cm, round(NEW_THR_CM, 2))]
    a_.axvline(sr.t1_frame.values[0], color="r", ls="--", lw=1, label="t1 (median+3σ interp)")
    ax2 = a_.twinx()
    ax2.plot(w, A2[w], "C0.-", lw=1, alpha=0.7, label="2D hip a (raw)")
    ax2.plot(w, A2s[w], "C0-", lw=2, label="2D hip a (3-frame avg)")
    if np.isfinite(ev["2D_landing_a_cross_-g/2"][i]): ax2.axvline(ev["2D_landing_a_cross_-g/2"][i], color="C0", ls="-.", lw=1)
    ax2.axvline(ev["2D_decel_peak_frame_smooth"][i], color="C0", ls=":", lw=1.5)
    ax2.set_ylabel("m/s²", color="C0", fontsize=8)
    a_.set_ylim(-2, 30); a_.set_title(f"rep{i+1} landing", fontsize=9); a_.grid(alpha=0.3); a_.set_xlabel("frame")
    if i == 0:
        a_.legend(fontsize=6, loc="upper right"); ax2.legend(fontsize=6, loc="center right")
fig.suptitle("E3-H11: contact timing. blue dash-dot = 2D hip a crosses −g/2 (contact onset), blue dotted = decel peak", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e3_contact_timing.png"), dpi=105); plt.close(fig)

# (2) 8조합 막대
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
order = [c[0] for c in CONFIGS]
for a_, m, ttl in [(ax[0], "foot_rmse_m", "foot RMSE vs 2D foot [m] (independent)"),
                   (ax[1], "apex_foot_err_m", "apex foot error [m] (signed)"),
                   (ax[2], "pelvis_rmse_vs_2d_m", "pelvis RMSE vs 2D hip [m] (independent for b)")]:
    mean = fr.groupby("config", sort=False)[m].mean().reindex(order)
    sd = fr.groupby("config", sort=False)[m].std().reindex(order)
    cols = ["C2" if "g8.16" in o else "C1" for o in order]
    hatch = ["//" if "anchor_2D" in o else "" for o in order]
    bars = a_.barh(range(len(order)), mean, xerr=sd, color=cols, alpha=[0.5 if "T_label" in o else 1 for o in order][0])
    for b_, h_, o in zip(bars, hatch, order):
        b_.set_hatch(h_); b_.set_alpha(0.55 if "T_label" in o else 1.0)
    a_.set_yticks(range(len(order))); a_.set_yticklabels(order if a_ is ax[0] else [""] * len(order), fontsize=7)
    a_.axvline(0, color="k", lw=0.8); a_.set_title(ttl, fontsize=9); a_.grid(alpha=0.3, axis="x")
fig.suptitle("E3-H12: 8 configs (green = g 8.16, orange = 9.81; faded = label T; hatched = 2D anchor)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e3_factorial.png"), dpi=105); plt.close(fig)

# (3) 착지 경계 가속도 비교 (rep별)
show = ["T_label | g9.81 | anchor_target", "T_interp | g8.16 | anchor_target", "T_interp | g9.81 | anchor_target",
        "T_interp | g8.16 | anchor_2D"]
seqs = {c[0]: c[4] for c in CONFIGS}
fig, axs = plt.subplots(2, len(segs), figsize=(4.2 * len(segs), 7.5), sharey="row")
for i, (s, e) in enumerate(segs):
    w = np.arange(s - 8, min(T, e + 10))
    for row, (getter, ttl) in enumerate([(lambda y: y - np.median(y[prep]), "pelvis − standing [m]"), (acc1, "pelvis a_y [m/s²]")]):
        a_ = axs[row, i]
        a_.plot(t[w], getter(hip2d)[w], "k", lw=2.2, label="2D hip")
        for k, cnm in enumerate(show):
            a_.plot(t[w], getter(pel(seqs[cnm]))[w], ".-", lw=1, ms=3, color=f"C{k}", label=cnm)
        a_.axvline((e + 0.5) * DT, color="k", ls=":", lw=1)
        a_.axvline(NEW_TIMES[i][1], color="r", ls="--", lw=1)
        a_.axvline((s - 0.5) * DT, color="k", ls=":", lw=1); a_.axvline(NEW_TIMES[i][0], color="r", ls="--", lw=1)
        a_.set_title(f"rep{i+1} {ttl}", fontsize=9); a_.grid(alpha=0.3)
axs[1, 0].set_ylim(-40, 60)
axs[0, 0].legend(fontsize=6)
fig.suptitle("E3 boundaries: black dotted = label t0/t1, red dashed = interpolated t0/t1 (median+3σ)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e3_boundary_compare.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 40)
print(f"G_SKEL={G_SKEL:.3f}  ground clearance median={ground_median_cm:.2f} cm, robust σ={ground_noise_cm:.3f} cm → 3σ={NEW_THR_CM:.2f} cm")
print("\n[single-frame dv]\n", single_dv.to_string(index=False))
print("\n[threshold sweep]\n", sweep.to_string(index=False))
print("\n[2D accel events]\n", ev.round(2).to_string(index=False))
print("\n", ev_cmp.to_string(index=False))
print(f"\nlabel T: {ms(label_T)} s;  new T: {ms([b - a for a, b in NEW_TIMES])} s")
print("\n[2D reference]\n", ref_summary.to_string())
print("\n[factorial summary]\n", fsum.T.to_string())
print("\n[main effects]\n", me.round(4).T.to_string())
print("\n[g effect by condition]\n", ge.T.to_string())
