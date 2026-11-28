"""실험 H (E8, H22′): 땅 구간만 자세 스무딩 (공중 구간 ± k 프레임 제외, 코사인 ramp로 섞기) → E4 파이프라인.

규칙: EXPERIMENTS.md E8 '사전 규칙' (선택·교체 규칙 = E7과 동일)
실행 (프로젝트 루트에서):  python scripts/exp_h_ground_only_smoothing.py
출력: data/output/tables/e8_*.csv, e8_decision.json, final_decision.json, data/output/figures/e8_*.png,
      data/processed/<base>_refined_e8.npy/.csv, (교체 시) <base>_refined_final.npy/.csv
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, airborne_segments, contact_times_from_clearance, refine_sequence, smooth_pose,
    airborne_blend_weight, smooth_pose_masked, POSE_TREE, export_unity_csv)
from scripts.eval_common import bone_length_change_stats  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
PROC = os.path.join(ROOT, "data", "processed")

z_ = np.load(NPZ, allow_pickle=True)
FPS = float(z_["fps"]); DT = 1 / FPS
IMG = z_["image"][..., :2]; W, H = int(z_["width"]), int(z_["height"])
raw = load_raw_keypoints(NPZ)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
E1S = json.load(open(os.path.join(TAB, "e1_summary.json"), encoding="utf-8"))
E6D = json.load(open(os.path.join(TAB, "e6_decision.json"), encoding="utf-8"))
T = len(raw); t = np.arange(T) / FPS
state, rep_id = lab.state.values, lab.rep.values
air = state == "airborne"; prep = state == "prep"
hip2d = lab.hip_height_m.values; clear = lab.clearance_min_m.values
G = float(reps.g_est_hip_mps2.mean())
gc = clear[~air]
THETA = np.median(gc) + 3 * 1.4826 * np.median(np.abs(gc - np.median(gc)))
TIMES = contact_times_from_clearance(clear, air, FPS, THETA)
eval_mask = air.copy()
for t0_, t1_ in TIMES:
    eval_mask |= (t > t0_) & (t < t1_)
ground = ~eval_mask
eval_segs = airborne_segments(eval_mask)
since = np.full(T, np.inf); until = np.full(T, np.inf)
for f in range(T):
    p_ = reps[reps.end_f < f]; n_ = reps[reps.start_f > f]
    if len(p_): since[f] = (f - p_.end_f.max()) / FPS
    if len(n_): until[f] = (n_.start_f.min() - f) / FPS
quiet = prep | ((state == "ground") & (rep_id == 0) & (since > 0.3) & (until > 0.3))
APEX = reps.apex_f.values
E4_KW = dict(ref="min_toe", foot_filter=dict(method="savgol", window=7, order=3), filter_mask=ground, floor_safe=True)


def refine(pose):
    return refine_sequence(pose, TIMES, FPS, G, **E4_KW)


E4 = refine(raw)
assert np.allclose(E4, np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy")))
E7_POSE = smooth_pose(raw, FPS, "butter", mode="position", cutoff_hz=8, order=2)
E7 = refine(E7_POSE)
assert np.allclose(E7, np.load(os.path.join(PROC, f"{NAME}_refined_e7.npy")))

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
rel = lambda s: s - (s[:, 23:24] + s[:, 24:25]) / 2


# ---------------------------------------------------------------------
# E6 보정 축(−0.84°) 2D 기준 (exp_f와 같은 절차)
# ---------------------------------------------------------------------
def make_ref(roll_deg):
    CX, CY = W / 2, H / 2
    X2, Y2 = IMG[..., 0] - CX, -(IMG[..., 1] - CY)
    a = np.radians(roll_deg)
    Xr = X2 * np.cos(a) - Y2 * np.sin(a); Yr = X2 * np.sin(a) + Y2 * np.cos(a)
    v = -Yr + CY
    scale = median_filter(np.hypot(Xr[:, 23] - Xr[:, 24], Yr[:, 23] - Yr[:, 24]), size=int(round(3.0 * FPS)) | 1, mode="nearest")
    gw = int(round(4.0 * FPS)) | 1
    gv = np.stack([median_filter(v[:, j], size=gw, mode="nearest") for j in (29, 30, 31, 32)], axis=1)
    m = float(E1S["m_per_unit"])
    return (gv[:, 2:].mean(axis=1) - (v[:, 23] + v[:, 24]) / 2) / scale * m, ((gv - v[:, 29:33]) / scale[:, None]).min(axis=1) * m


REFS = {"": (hip2d, clear), "corr_": make_ref(E6D["phi_compared"])}
assert np.allclose(make_ref(0.0)[0], hip2d)


def acc(x):
    a = np.full_like(x, np.nan, dtype=float)
    a[1:-1] = (x[2:] - 2 * x[1:-1] + x[:-2]) / DT ** 2
    return a


def knee_flex(s):
    def ang(h, k, a):
        v1, v2 = s[:, h] - s[:, k], s[:, a] - s[:, k]
        return np.degrees(np.arccos(np.clip((v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1), -1, 1)))
    return 180 - (ang(23, 25, 27) + ang(24, 26, 28)) / 2


def lag_frames(x, ref, maxlag=10):
    x = x - x.mean(); ref = ref - ref.mean()
    lags = np.arange(-maxlag, maxlag + 1)
    cc = np.array([np.sum(x[max(0, l):T + min(0, l)] * ref[max(0, -l):T + min(0, -l)]) for l in lags])
    k = int(np.argmax(cc))
    if 0 < k < len(lags) - 1:
        den = cc[k - 1] - 2 * cc[k] + cc[k + 1]
        return lags[k] + (0.5 * (cc[k - 1] - cc[k + 1]) / den if den != 0 else 0.0)
    return float(lags[k])


CONS_J = [15, 16, 13, 14, 25, 26, 27, 28, 0]
I2 = np.stack([IMG[..., 0], -IMG[..., 1]], axis=-1); I2 = I2 - (I2[:, 23:24] + I2[:, 24:25]) / 2


def cons_2d(pose):
    r = rel(pose)
    return np.mean([np.corrcoef(r[:, j, k], I2[:, j, k])[0, 1] for j in CONS_J for k in range(2)])


RAW_A = acc(raw)
GRP = {"wrists": [15, 16], "elbows": [13, 14], "knees": [25, 26], "ankles": [27, 28], "head": list(range(11))}
RAW_Q = {g: np.nanmean(np.linalg.norm(RAW_A[quiet][:, js], axis=2)) for g, js in GRP.items()}
RAW_HEAD_Y = np.nanmean(np.abs(RAW_A[quiet][:, 0:11, 1]))
RAW_FLEX = knee_flex(raw)
RAW_CONS = cons_2d(raw)
REF_TO = np.mean([np.nansum(np.abs(acc(hip2d)[s - 3:s + 4])) * DT for s, e in airborne_segments(air)])
REF_LD = np.mean([np.nansum(np.abs(acc(hip2d)[e - 2:e + 5])) * DT for s, e in airborne_segments(air)])


def arm_range(pose):
    r = rel(pose)
    return np.mean([np.linalg.norm(np.ptp(r[rr.start_f:rr.end_f + 1, j], axis=0)) for _, rr in reps.iterrows() for j in (15, 16)])


RAW_ARM = arm_range(raw)


def boundary_frames(w):
    """w가 0 → >0 또는 >0 → 0 으로 바뀌는 지점(섞기 경계)"""
    on = w > 0
    return np.flatnonzero(on[1:] != on[:-1]) + 1


def evaluate(seq, pose, w=None):
    A = acc(seq)
    out = {f"jitter_{g}_x_raw": np.nanmean(np.linalg.norm(A[quiet][:, js], axis=2)) / RAW_Q[g] for g, js in GRP.items()}
    out["jitter_wk_abs"] = np.nanmean(np.linalg.norm(A[quiet][:, [15, 16, 25, 26]], axis=2))
    out["head_y_jitter_x_raw"] = np.nanmean(np.abs(A[quiet][:, 0:11, 1])) / RAW_HEAD_Y
    jerk = np.diff(A, axis=0) / DT
    out["jerk_rms_all"] = np.sqrt(np.nanmean(np.linalg.norm(jerk, axis=2) ** 2))
    jr = np.diff(acc(rel(pose)), axis=0) / DT               # 자세(골반 기준) jerk
    out["air_jerk_wk"] = np.sqrt(np.nanmean(np.linalg.norm(jr[eval_mask[:-1]][:, [15, 16, 25, 26]], axis=2) ** 2))
    P = pel(seq); Pn = P - np.median(P[prep]); LF = lowfoot(seq)
    fl = knee_flex(pose)
    for pre, (hp, cl) in REFS.items():
        rp = hp - np.median(hp[prep])
        out[f"{pre}squat_depth_err_cm"] = np.mean([Pn[r.start_f:r.takeoff_f].min() - rp[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()]) * 100
        out[f"{pre}apex_err_cm"] = np.mean(Pn[APEX] - rp[APEX]) * 100
        out[f"{pre}air_foot_rmse_m"] = np.mean([np.sqrt(np.mean((LF[a:b + 1] - cl[a:b + 1]) ** 2)) for a, b in eval_segs])
        out[f"{pre}ground_pelvis_rmse_m"] = np.sqrt(np.mean((Pn[ground] - rp[ground]) ** 2))
    out.update({
        "squat_depth_m": np.mean([Pn[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()]),
        "knee_flex_max_deg": np.mean([fl[r.start_f:r.takeoff_f].max() for _, r in reps.iterrows()]),
        "knee_lag_frames": lag_frames(fl, RAW_FLEX),
        "arm_range_loss_%": (1 - arm_range(pose) / RAW_ARM) * 100,
        "apex_rise_m": Pn[APEX].mean(),
        "below_floor_%": np.mean(seq[:, :, 1].min(axis=1) < -0.01) * 100,
        "ground_foot_p95_cm": np.percentile(LF[ground], 95) * 100,
        "R_minus_L_toe_cm": (np.median(seq[ground, 32, 1]) - np.median(seq[ground, 31, 1])) * 100,
        "cons_2d": cons_2d(pose), "cons_2d_drop": RAW_CONS - cons_2d(pose),
    })
    aP = acc(P)
    out["takeoff_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[s - 3:s + 4])) * DT for s, e in airborne_segments(air)]) - REF_TO)
    out["landing_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[e - 2:e + 5])) * DT for s, e in airborne_segments(air)]) - REF_LD)
    b = bone_length_change_stats(seq, raw, POSE_CONNECTIONS)
    out["bone_change_max_%"] = b["median_max_%"]; out["bone_median_max_bone"] = b["median_max_bone"]
    out["bone_p95_max_%"] = b["p95_max_%"]; out["bone_frame_max_%"] = b["frame_max_%"]
    out["bone_frame_max_bone"] = b["frame_max_bone"]; out["bone_frame_max_cm"] = b["frame_max_abs_cm"]
    tv = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    out["trunk_tilt_deg"] = np.median(np.degrees(np.arccos(tv[quiet, 1] / np.linalg.norm(tv[quiet], axis=1))))
    # 섞기 경계 ±5 프레임의 최대 |Δv| (손목·무릎·발목, 골반 기준 자세)
    if w is not None:
        bf = boundary_frames(w)
        dv = np.linalg.norm(acc(rel(pose)) * DT, axis=2)            # |Δv| per frame
        dv0 = np.linalg.norm(acc(rel(raw)) * DT, axis=2)
        idx = np.unique(np.clip((bf[:, None] + np.arange(-5, 6)[None, :]).ravel(), 1, T - 2))
        js = [15, 16, 25, 26, 27, 28]
        out["boundary_max_dv"] = float(np.nanmax(dv[idx][:, js])); out["boundary_max_dv_raw"] = float(np.nanmax(dv0[idx][:, js]))
        out["boundary_mean_dv"] = float(np.nanmean(dv[idx][:, js])); out["boundary_mean_dv_raw"] = float(np.nanmean(dv0[idx][:, js]))
    return out


BASE = evaluate(E4, raw)
E7R = evaluate(E7, E7_POSE)

FILTERS = [("BW 8 Hz", "butter", dict(cutoff_hz=8, order=2)), ("BW 6 Hz", "butter", dict(cutoff_hz=6, order=2)),
           ("SG o2 w5", "sg", dict(window=5, order=2)), ("SG o2 w7", "sg", dict(window=7, order=2))]
rows, POSES = [], {}
for fname, method, prm in FILTERS:
    for k in (0, 2, 3, 5):
        for ramp in (3, 5, 8):
            w = airborne_blend_weight(T, FPS, TIMES, k=k, ramp=ramp)
            for mode in ("position", "direction"):
                pose = smooth_pose_masked(raw, FPS, method, w, mode=mode, **prm)
                seq = refine(pose)
                r = evaluate(seq, pose, w)
                key = f"{fname} k{k} r{ramp} ({mode})"
                rows.append(dict(config=key, filter=fname, k=k, ramp=ramp, mode=mode, **r))
                POSES[key] = (pose, seq, w)
c = pd.DataFrame(rows)
c["jitter_reduction_%"] = (1 - c.jitter_wk_abs / BASE["jitter_wk_abs"]) * 100
c["squat_depth_change_cm"] = (c.squat_depth_m - BASE["squat_depth_m"]) * 100
c["knee_flex_loss_deg"] = BASE["knee_flex_max_deg"] - c.knee_flex_max_deg
c["apex_change_cm"] = (c.apex_rise_m - BASE["apex_rise_m"]) * 100
c["air_jerk_wk_x_E4"] = c.air_jerk_wk / BASE["air_jerk_wk"]

checks = {
    "1 jitter ≥30%": c["jitter_reduction_%"] >= 30,
    "2 |lag| ≤1": c.knee_lag_frames.abs() <= 1,
    "3a squat depth ≤1cm": c.squat_depth_change_cm.abs() <= 1,
    "3b knee flex loss ≤2°": c.knee_flex_loss_deg <= 2,
    "4 arm range loss ≤5%": c["arm_range_loss_%"] <= 5,
    "5a apex ≤1cm": c.apex_change_cm.abs() <= 1,
    "5b air foot ≤E4+0.002": c.air_foot_rmse_m <= BASE["air_foot_rmse_m"] + 0.002,
    "6 below floor 0": c["below_floor_%"] == 0,
    "7 2D drop ≤0.02": c.cons_2d_drop <= 0.02,
}
for kk, v in checks.items():
    c[kk] = v
c["PASS"] = c[list(checks)].all(axis=1)

TOL = [("ground_pelvis_rmse_m", "le", 0.001), ("squat_depth_err_cm", "abs_le", 0.3), ("apex_err_cm", "abs_le", 0.3),
       ("air_foot_rmse_m", "le", 0.001), ("below_floor_%", "zero", 0), ("ground_foot_p95_cm", "le", 0.5),
       ("bone_change_max_%", "max", 0.5), ("R_minus_L_toe_cm", "le", 0.5), ("takeoff_dv_dist_2d", "le", 0.2),
       ("landing_dv_dist_2d", "le", 0.2), ("head_y_jitter_x_raw", "le", 0.0), ("trunk_tilt_deg", "le", 0.5)]


def replacement_fails(cv):
    fails = []
    for kk, kind, tol in TOL:
        a, b = BASE[kk], cv[kk]
        ok = (b <= a + tol) if kind == "le" else (abs(b) <= abs(a) + tol) if kind == "abs_le" else (b == 0) if kind == "zero" else (b <= tol)
        if not ok:
            fails.append(kk)
    return fails


c["replacement_fails"] = ["; ".join(replacement_fails(r)) or "none" for _, r in c.iterrows()]   # 참고용(판정은 선택된 것만)
c.to_csv(os.path.join(TAB, "e8_all_configs.csv"), index=False)
rule_tbl = pd.DataFrame({kk: [int(v.sum())] for kk, v in checks.items()}, index=["n configs passing"]).T
rule_tbl.loc["ALL (selection)"] = int(c.PASS.sum())
rule_tbl.loc["(info) selection + replacement"] = int(((c.PASS) & (c.replacement_fails == "none")).sum())
rule_tbl.to_csv(os.path.join(TAB, "e8_rule_pass_counts.csv"))

passing = c[c.PASS].sort_values("jitter_reduction_%", ascending=False)
decision = {"n_configs": int(len(c)), "n_pass_selection": int(len(passing)), "chosen": None, "tied_at_max": [],
            "tied_replacement_pass": [], "replacement_fails": None, "replace_final": False, "FINAL": "E4", "status": ""}
CH = None
if len(passing):
    mx = passing["jitter_reduction_%"].max()
    tied = passing[(passing["jitter_reduction_%"] - mx).abs() < 1e-9]
    decision["tied_at_max"] = tied.config.tolist()
    decision["tied_replacement_pass"] = tied[tied.replacement_fails == "none"].config.tolist()
    # 첫 실행: 정렬 순서로 동점 중 하나(k5 r3)가 임의로 골라져 교체됨 → 사전 규칙에 동점 처리 방법이 없으므로 판정 보류
    if len(tied) > 1 and 0 < len(decision["tied_replacement_pass"]) < len(tied):
        decision["status"] = (f"UNDETERMINED: {len(tied)} configs tie at max jitter reduction ({mx:.4f}%); "
                              f"{len(decision['tied_replacement_pass'])} of them pass the replacement rule → "
                              "pre-registered rule has no tie-break → E4 kept")
        CH = tied[tied.replacement_fails == "none"].sort_values("bone_change_max_%").iloc[0]   # 참고 대안 파일용
        decision["chosen"] = f"(reference only) {CH['config']}"
    else:
        CH = tied.iloc[0]
        decision["chosen"] = CH["config"]
        fails = replacement_fails(CH)
        decision["replacement_fails"] = fails
        if not fails:
            decision["replace_final"] = True; decision["FINAL"] = "E8"; decision["status"] = "replaced"
        else:
            decision["status"] = "E4 kept (replacement rule failed)"
if CH is not None:
    pose_c, seq_c, w_c = POSES[CH["config"]]
    np.save(os.path.join(PROC, f"{NAME}_refined_e8.npy"), seq_c)
    export_unity_csv(seq_c, os.path.join(PROC, f"{NAME}_refined_e8.csv"))
final_seq = seq_c if decision["FINAL"] == "E8" else E4
np.save(os.path.join(PROC, f"{NAME}_refined_final.npy"), final_seq)
export_unity_csv(final_seq, os.path.join(PROC, f"{NAME}_refined_final.csv"))
json.dump(decision, open(os.path.join(TAB, "e8_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump({"FINAL": decision["FINAL"], "source": "E8 (E6: E4, E7: E4 kept)", "E8_status": decision["status"],
           "pose_smoothing": decision["chosen"] if decision["replace_final"] else None},
          open(os.path.join(TAB, "final_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# E4 · E7 · E8 비교표 (E1–E7 지표)
CMP = ["jitter_wrists_x_raw", "jitter_elbows_x_raw", "jitter_knees_x_raw", "jitter_ankles_x_raw", "jitter_head_x_raw",
       "head_y_jitter_x_raw", "jerk_rms_all", "air_jerk_wk", "knee_flex_max_deg", "knee_lag_frames", "arm_range_loss_%",
       "squat_depth_m", "squat_depth_err_cm", "apex_rise_m", "apex_err_cm", "air_foot_rmse_m", "ground_pelvis_rmse_m",
       "corr_squat_depth_err_cm", "corr_apex_err_cm", "corr_air_foot_rmse_m", "corr_ground_pelvis_rmse_m",
       "below_floor_%", "ground_foot_p95_cm", "R_minus_L_toe_cm", "takeoff_dv_dist_2d", "landing_dv_dist_2d",
       "trunk_tilt_deg", "cons_2d", "bone_change_max_%", "bone_p95_max_%", "bone_frame_max_%", "bone_frame_max_bone",
       "bone_frame_max_cm"]
cmp = pd.DataFrame({"E4": [BASE[k] for k in CMP], "E7 (BW 8 Hz position, all frames)": [E7R[k] for k in CMP],
                    f"E8 ({CH['config'] if CH is not None else '-'})": [CH[k] if CH is not None else np.nan for k in CMP]}, index=CMP)
cmp.to_csv(os.path.join(TAB, "e8_compare_e4_e7_e8.csv"))

# ---------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
KC = {0: "C0", 2: "C1", 3: "C2", 5: "C3"}; RM = {3: "o", 5: "s", 8: "^"}
for (k, ramp, mode), d in c.groupby(["k", "ramp", "mode"]):
    kw = dict(marker=RM[ramp], s=55, linewidth=1.5)
    if mode == "position":
        kw.update(facecolor=KC[k], edgecolor="k")
    else:
        kw.update(facecolor="none", edgecolor=KC[k])
    ax[0].scatter(d["jitter_reduction_%"], d.apex_change_cm, **kw)
    ax[1].scatter(d["jitter_reduction_%"], (d.air_foot_rmse_m - BASE["air_foot_rmse_m"]) * 1000, **kw)
    ax[2].scatter(d["jitter_reduction_%"], d["bone_change_max_%"], **kw)
for a_, e7v, ttl, yl, lims in [(ax[0], (E7R["apex_rise_m"] - BASE["apex_rise_m"]) * 100, "(a) apex pelvis change vs E4", "cm", (-1, 1, -0.3, 0.3)),
                               (ax[1], (E7R["air_foot_rmse_m"] - BASE["air_foot_rmse_m"]) * 1000, "(b) airborne foot RMSE − E4", "mm", (None, 2, None, 1)),
                               (ax[2], E7R["bone_change_max_%"], "(c) bone change: median-per-bone max", "%", (None, None, None, 0.5))]:
    a_.axvline(30, color="r", ls="--", lw=1)
    lo, hi, rlo, rhi = lims
    for y in (lo, hi):
        if y is not None:
            a_.axhline(y, color="r", ls="--", lw=1)
    for y in (rlo, rhi):
        if y is not None:
            a_.axhline(y, color="purple", ls=":", lw=1.2)
    a_.scatter([(1 - E7R["jitter_wk_abs"] / BASE["jitter_wk_abs"]) * 100], [e7v], marker="*", s=300, color="k", label="E7 (all frames)")
    a_.set_xlabel("jitter reduction vs E4 [%]"); a_.set_ylabel(yl); a_.set_title(ttl); a_.grid(alpha=0.3)
if CH is not None:
    for a_, col in zip(ax, [CH.apex_change_cm, (CH.air_foot_rmse_m - BASE["air_foot_rmse_m"]) * 1000, CH["bone_change_max_%"]]):
        a_.scatter([CH["jitter_reduction_%"]], [col], s=350, facecolor="none", edgecolor="r", linewidth=2.5)
from matplotlib.lines import Line2D  # noqa: E402
hand = [Line2D([], [], marker="o", ls="", color=KC[k], label=f"k = {k}") for k in KC] + \
       [Line2D([], [], marker=RM[r], ls="", color="gray", label=f"ramp = {r}") for r in RM] + \
       [Line2D([], [], marker="o", ls="", mfc="gray", mec="k", label="(a) position"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="gray", label="(b) direction"),
        Line2D([], [], marker="*", ls="", color="k", ms=14, label="E7 (all frames)"),
        Line2D([], [], marker="o", ls="", mfc="none", mec="r", ms=14, label="E8 chosen")]
ax[0].legend(handles=hand, fontsize=7, ncol=2)
fig.suptitle("E8 trade-off (red dashed = selection limits, purple dotted = replacement tolerances)", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e8_tradeoff.png"), dpi=105); plt.close(fig)

show = CH["config"] if CH is not None else c.sort_values("jitter_reduction_%", ascending=False).iloc[0]["config"]
pose_s, seq_s, w_s = POSES[show]
r4, r7, r8 = rel(raw), rel(E7_POSE), rel(pose_s)
rep2 = reps.iloc[1]
fig, ax = plt.subplots(2, 2, figsize=(18, 8.5), gridspec_kw={"width_ratios": [2.4, 1]})
for col, xl in enumerate([(0, t[-1]), (t[rep2.start_f] - 0.2, t[rep2.end_f] + 0.2)]):
    a0, a1 = ax[0, col], ax[1, col]
    a0.plot(t, r4[:, 15, 2] * 100, color="0.55", lw=1.2, label="E4 (= raw pose): L wrist z")
    a0.plot(t, r7[:, 15, 2] * 100, color="C1", lw=1.5, label="E7: all frames smoothed")
    a0.plot(t, r8[:, 15, 2] * 100, color="C3", lw=2, label=f"E8: {show}")
    a1.plot(t, knee_flex(raw), color="0.55", lw=1.2, label="E4 knee flexion")
    a1.plot(t, knee_flex(E7_POSE), color="C1", lw=1.5, label="E7")
    a1.plot(t, knee_flex(pose_s), color="C3", lw=2, label="E8")
    for a_ in (a0, a1):
        tw = a_.twinx(); tw.fill_between(t, 0, w_s, color="g", alpha=0.12, step="mid"); tw.set_ylim(0, 3)
        tw.set_yticks([0, 1]); tw.set_ylabel("w(t)", color="g")
        for s_, e_ in eval_segs:
            a_.axvspan(t[s_], t[e_], color="#9ecae1", alpha=0.35, lw=0)
        a_.set_xlim(*xl); a_.grid(alpha=0.3)
    a0.set_title("left wrist depth z (rel. pelvis)" + (" — zoom rep 2" if col else ""))
    a1.set_title("knee flexion" + (" — zoom rep 2" if col else "")); a1.set_xlabel("time [s]")
ax[0, 0].set_ylabel("cm"); ax[1, 0].set_ylabel("deg"); ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
fig.suptitle("E8: blue = airborne (E3 t0–t1), green fill = blend weight w(t) (1 = smoothed, 0 = raw)", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e8_joint_timeseries.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 280); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
cols = ["config", "jitter_reduction_%", "knee_lag_frames", "squat_depth_change_cm", "knee_flex_loss_deg", "arm_range_loss_%",
        "apex_change_cm", "air_foot_rmse_m", "cons_2d_drop", "bone_change_max_%", "head_y_jitter_x_raw", "air_jerk_wk_x_E4",
        "boundary_max_dv", "boundary_max_dv_raw", "PASS", "replacement_fails"]
print("BASE E4 apex/air foot/bone/head_y:", round(BASE["apex_rise_m"], 4), round(BASE["air_foot_rmse_m"], 4), BASE["bone_change_max_%"], round(BASE["head_y_jitter_x_raw"], 4))
print(c[cols].round(3).to_string(index=False))
print("\n[rule pass counts]\n", rule_tbl.to_string())
print("\n[decision]", json.dumps(decision, ensure_ascii=False))
print("\n[E4 / E7 / E8]\n", cmp.to_string())
print("refined_final == E4:", np.allclose(np.load(os.path.join(PROC, f"{NAME}_refined_final.npy")), E4))
