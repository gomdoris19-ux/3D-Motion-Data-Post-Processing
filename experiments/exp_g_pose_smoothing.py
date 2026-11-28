"""실험 G (E7, H22): 자세(골반 원점 raw) 시간축 스무딩 → E4 파이프라인 재실행.

필터: Savitzky–Golay / One Euro / Butterworth(filtfilt) × (a) 위치 스무딩, (b) 뼈 방향만 스무딩(길이 = raw)
선택·교체 규칙: EXPERIMENTS.md E7 '사전 선택 규칙'

실행 (프로젝트 루트에서):  python scripts/exp_g_pose_smoothing.py
출력: data/output/tables/e7_*.csv, e7_decision.json, final_decision.json, data/output/figures/e7_*.png
      (채택 시) data/processed/<base>_refined_e7.npy/.csv, (교체 시) <base>_refined_final.npy/.csv
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, airborne_segments, contact_times_from_clearance, refine_sequence, smooth_pose,
    POSE_TREE, export_unity_csv)
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
PROC = os.path.join(ROOT, "data", "processed")

z_ = np.load(NPZ, allow_pickle=True)
FPS = float(z_["fps"]); DT = 1 / FPS
IMG = z_["image"][..., :2]
raw = load_raw_keypoints(NPZ)
lab = pd.read_csv(os.path.join(TAB, "e1_frame_labels.csv"))
reps = pd.read_csv(os.path.join(TAB, "e1_reps.csv"))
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
assert np.allclose(E4, np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy"))), "E4 재현 실패"

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
rel = lambda s: s - (s[:, 23:24] + s[:, 24:25]) / 2
ref_pel = hip2d - np.median(hip2d[prep])
SQ_2D = np.array([ref_pel[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()])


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
    return float(lags[k])          # + = 필터 결과가 raw보다 늦음


TREE_BONES = [(c, p[0]) for c, p in POSE_TREE if len(p) == 1]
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
L_RAW = {(a, b): np.linalg.norm(raw[:, a] - raw[:, b], axis=1) for a, b in POSE_CONNECTIONS}
REF_TO = np.mean([np.nansum(np.abs(acc(hip2d)[s - 3:s + 4])) * DT for s, e in airborne_segments(air)])
REF_LD = np.mean([np.nansum(np.abs(acc(hip2d)[e - 2:e + 5])) * DT for s, e in airborne_segments(air)])


def arm_range(pose):
    r = rel(pose)
    return np.mean([np.linalg.norm(np.ptp(r[rr.start_f:rr.end_f + 1, j], axis=0)) for _, rr in reps.iterrows() for j in (15, 16)])


RAW_ARM = arm_range(raw)


def evaluate(seq, pose):
    A = acc(seq)
    out = {f"jitter_{g}_x_raw": np.nanmean(np.linalg.norm(A[quiet][:, js], axis=2)) / RAW_Q[g] for g, js in GRP.items()}
    out["jitter_wk_abs"] = np.nanmean(np.linalg.norm(A[quiet][:, [15, 16, 25, 26]], axis=2))
    out["head_y_jitter_x_raw"] = np.nanmean(np.abs(A[quiet][:, 0:11, 1])) / RAW_HEAD_Y
    jerk = np.diff(A, axis=0) / DT
    out["jerk_rms_all"] = np.sqrt(np.nanmean(np.linalg.norm(jerk, axis=2) ** 2))
    P = pel(seq); Pn = P - np.median(P[prep]); LF = lowfoot(seq)
    sq = np.array([Pn[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()])
    fl = knee_flex(pose)
    out.update({
        "squat_depth_m": sq.mean(), "squat_depth_err_cm": (sq - SQ_2D).mean() * 100,
        "knee_flex_max_deg": np.mean([fl[r.start_f:r.takeoff_f].max() for _, r in reps.iterrows()]),
        "knee_lag_frames": lag_frames(fl, RAW_FLEX),
        "arm_range_loss_%": (1 - arm_range(pose) / RAW_ARM) * 100,
        "apex_rise_m": Pn[APEX].mean(),
        "air_foot_rmse_m": np.mean([np.sqrt(np.mean((LF[a:b + 1] - clear[a:b + 1]) ** 2)) for a, b in eval_segs]),
        "ground_pelvis_rmse_m": np.sqrt(np.mean((Pn[ground] - ref_pel[ground]) ** 2)),
        "below_floor_%": np.mean(seq[:, :, 1].min(axis=1) < -0.01) * 100,
        "ground_foot_p95_cm": np.percentile(LF[ground], 95) * 100,
        "R_minus_L_toe_cm": (np.median(seq[ground, 32, 1]) - np.median(seq[ground, 31, 1])) * 100,
        "cons_2d": cons_2d(pose), "cons_2d_drop": RAW_CONS - cons_2d(pose),
    })
    aP = acc(P)
    out["takeoff_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[s - 3:s + 4])) * DT for s, e in airborne_segments(air)]) - REF_TO)
    out["landing_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[e - 2:e + 5])) * DT for s, e in airborne_segments(air)]) - REF_LD)
    ch = {(a, b): np.median(np.abs(np.linalg.norm(seq[:, a] - seq[:, b], axis=1) - L_RAW[(a, b)]) / L_RAW[(a, b)]) * 100
          for a, b in POSE_CONNECTIONS}
    out["bone_change_max_%"] = max(ch.values())
    out["bone_change_max_tree_%"] = max(np.max(np.abs(np.linalg.norm(pose[:, c] - pose[:, p], axis=1) -
                                                      np.linalg.norm(raw[:, c] - raw[:, p], axis=1))) /
                                        np.median(np.linalg.norm(raw[:, c] - raw[:, p], axis=1)) * 100 for c, p in TREE_BONES)
    tv = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    out["trunk_tilt_deg"] = np.median(np.degrees(np.arccos(tv[quiet, 1] / np.linalg.norm(tv[quiet], axis=1))))
    return out


BASE = evaluate(E4, raw)

# ---------------------------------------------------------------------
# 설정 목록
# ---------------------------------------------------------------------
CONFIGS = []
for order in (2, 3):
    for w in (5, 7, 9, 13, 17, 21):
        if w > order:
            CONFIGS.append(("SG", f"SG o{order} w{w}", "sg", dict(window=w, order=order)))
for mc in (0.5, 1.0, 2.0, 3.0):
    for b in (0.0, 0.1, 0.5, 1.0):
        CONFIGS.append(("OneEuro", f"1€ fc{mc} β{b}", "oneeuro", dict(min_cutoff=mc, beta=b)))
for fc in (3, 4, 6, 8):
    CONFIGS.append(("Butter", f"BW {fc} Hz", "butter", dict(cutoff_hz=fc, order=2)))

rows = [dict(family="E4 (no smoothing)", name="E4", mode="-", **BASE)]
POSES = {}
for fam, nm, method, prm in CONFIGS:
    for mode in ("position", "direction"):
        pose = smooth_pose(raw, FPS, method, mode=mode, **prm)
        seq = refine(pose)
        r = evaluate(seq, pose)
        rows.append(dict(family=fam, name=nm, mode=mode, method=method, params=json.dumps(prm), **r))
        POSES[(nm, mode)] = (pose, seq)
df = pd.DataFrame(rows)
df["jitter_reduction_%"] = (1 - df.jitter_wk_abs / BASE["jitter_wk_abs"]) * 100
df["squat_depth_change_cm"] = (df.squat_depth_m - BASE["squat_depth_m"]) * 100
df["knee_flex_loss_deg"] = BASE["knee_flex_max_deg"] - df.knee_flex_max_deg
df["apex_change_cm"] = (df.apex_rise_m - BASE["apex_rise_m"]) * 100

# ---------------------------------------------------------------------
# 사전 선택 규칙
# ---------------------------------------------------------------------
c = df[df.name != "E4"].copy()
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
for k, v in checks.items():
    c[k] = v
c["n_pass"] = np.sum([c[k] for k in checks], axis=0)
c["PASS"] = c[list(checks)].all(axis=1)
c.to_csv(os.path.join(TAB, "e7_all_configs.csv"), index=False)
passing = c[c.PASS].sort_values("jitter_reduction_%", ascending=False)
CHOSEN = passing.iloc[0] if len(passing) else None

decision = {"n_configs": int(len(c)), "n_pass": int(len(passing)), "chosen": None, "replace_final": False, "FINAL": "E4"}
cmp_rows = []
TOL = [("ground_pelvis_rmse_m", "le", 0.001), ("squat_depth_err_cm", "abs_le", 0.3),
       ("apex_err_cm", "abs_le", 0.3), ("air_foot_rmse_m", "le", 0.001), ("below_floor_%", "zero", 0),
       ("ground_foot_p95_cm", "le", 0.5), ("bone_change_max_%", "max", 0.5), ("R_minus_L_toe_cm", "le", 0.5),
       ("takeoff_dv_dist_2d", "le", 0.2), ("landing_dv_dist_2d", "le", 0.2), ("head_y_jitter_x_raw", "le", 0.0),
       ("trunk_tilt_deg", "le", 0.5)]
if CHOSEN is not None:
    key = (CHOSEN["name"], CHOSEN["mode"])
    pose_c, seq_c = POSES[key]
    decision["chosen"] = f"{CHOSEN['name']} ({CHOSEN['mode']})"
    np.save(os.path.join(PROC, f"{NAME}_refined_e7.npy"), seq_c)
    export_unity_csv(seq_c, os.path.join(PROC, f"{NAME}_refined_e7.csv"))
    # 최종본 교체 규칙 (E1–E6 지표, 허용치 TOL)
    E7v = dict(CHOSEN); E4v = dict(BASE)
    for d_ in (E7v, E4v):
        d_["apex_err_cm"] = (d_["apex_rise_m"] - ref_pel[APEX].mean()) * 100
    ok_all = True
    for k, kind, tol in TOL:
        a, b = E4v[k], E7v[k]
        if kind == "le":
            ok = b <= a + tol
        elif kind == "abs_le":
            ok = abs(b) <= abs(a) + tol
        elif kind == "zero":
            ok = b == 0
        else:
            ok = b <= tol
        ok_all &= bool(ok)
        cmp_rows.append({"metric": k, "E4": a, "E7": b, "change": b - a, "tolerance": f"{kind} {tol}", "OK": bool(ok)})
    for k in ["jitter_wrists_x_raw", "jitter_elbows_x_raw", "jitter_knees_x_raw", "jitter_ankles_x_raw", "jitter_head_x_raw",
              "jerk_rms_all", "knee_flex_max_deg", "knee_lag_frames", "arm_range_loss_%", "cons_2d"]:
        cmp_rows.append({"metric": k, "E4": BASE[k], "E7": CHOSEN[k], "change": CHOSEN[k] - BASE[k], "tolerance": "(info)", "OK": None})
    decision["replace_final"] = bool(ok_all)
    if ok_all:
        decision["FINAL"] = "E7"
        np.save(os.path.join(PROC, f"{NAME}_refined_final.npy"), seq_c)
        export_unity_csv(seq_c, os.path.join(PROC, f"{NAME}_refined_final.csv"))
pd.DataFrame(cmp_rows).to_csv(os.path.join(TAB, "e7_final_vs_e4.csv"), index=False)

# 참고(판정에 쓰지 않음): 선택 규칙을 통과한 모든 설정의 교체 규칙 검사 결과
info_rows = []
for _, cand in passing.iterrows():
    cv = dict(cand); cv["apex_err_cm"] = (cv["apex_rise_m"] - ref_pel[APEX].mean()) * 100
    e4v = dict(BASE); e4v["apex_err_cm"] = (e4v["apex_rise_m"] - ref_pel[APEX].mean()) * 100
    fails = []
    for k, kind, tol in TOL:
        a, b = e4v[k], cv[k]
        ok = (b <= a + tol) if kind == "le" else (abs(b) <= abs(a) + tol) if kind == "abs_le" else (b == 0) if kind == "zero" else (b <= tol)
        if not ok:
            fails.append(f"{k} ({a:.4f} → {b:.4f})")
    info_rows.append({"config": f"{cand['name']} ({cand['mode']})", "jitter_reduction_%": cand["jitter_reduction_%"],
                      "replacement_fails": "; ".join(fails) if fails else "none"})
pd.DataFrame(info_rows).to_csv(os.path.join(TAB, "e7_replacement_check_all_passing.csv"), index=False)
json.dump(decision, open(os.path.join(TAB, "e7_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
json.dump({"FINAL": decision["FINAL"], "source": "E7 replacement rule (E6 decided E4)"},
          open(os.path.join(TAB, "final_decision.json"), "w", encoding="utf-8"), indent=2)

# 규칙별 통과 개수 (어떤 조건이 발목을 잡는지)
rule_tbl = pd.DataFrame({k: [int(v.sum())] for k, v in checks.items()}, index=["n configs passing"]).T
rule_tbl.to_csv(os.path.join(TAB, "e7_rule_pass_counts.csv"))

# ---------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------
MK = {"SG": "o", "OneEuro": "s", "Butter": "^"}
fig, ax = plt.subplots(1, 3, figsize=(20, 6))
for (fam, mode), d in c.groupby(["family", "mode"]):
    kw = dict(marker=MK[fam], s=55, edgecolor="k", linewidth=0.6,
              facecolor=({"SG": "C0", "OneEuro": "C1", "Butter": "C2"}[fam] if mode == "position" else "none"),
              label=f"{fam} ({'a' if mode == 'position' else 'b'} {mode})")
    if mode == "direction":
        kw["edgecolor"] = {"SG": "C0", "OneEuro": "C1", "Butter": "C2"}[fam]; kw["linewidth"] = 1.8
    ax[0].scatter(d["jitter_reduction_%"], d.knee_flex_loss_deg, **kw)
    ax[1].scatter(d["jitter_reduction_%"], d["arm_range_loss_%"], **kw)
    ax[2].scatter(d["jitter_reduction_%"], d.knee_lag_frames, **kw)
for a_, lim, ttl, yl in [(ax[0], 2, "(a) knee-flexion loss at squat bottom", "loss [deg]"),
                         (ax[1], 5, "(b) arm (wrist) range loss", "loss [%]"),
                         (ax[2], 1, "(c) knee-angle time lag vs raw", "lag [frames]")]:
    a_.axvline(30, color="r", ls="--", lw=1); a_.axhline(lim, color="r", ls="--", lw=1)
    if a_ is ax[2]:
        a_.axhline(-lim, color="r", ls="--", lw=1)
    a_.set_xlabel("jitter reduction vs E4 (wrists+knees, quiet) [%]"); a_.set_ylabel(yl); a_.set_title(ttl); a_.grid(alpha=0.3)
if CHOSEN is not None:
    for a_, col in zip(ax, ["knee_flex_loss_deg", "arm_range_loss_%", "knee_lag_frames"]):
        a_.scatter([CHOSEN["jitter_reduction_%"]], [CHOSEN[col]], s=300, facecolor="none", edgecolor="r", linewidth=2.5, label="chosen")
ax[0].legend(fontsize=7, loc="upper left")
fig.suptitle("E7 trade-off: jitter reduction (→ better) vs motion loss (↓ better). Red dashed = pre-registered limits", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e7_tradeoff.png"), dpi=105); plt.close(fig)

# 대표 관절 시계열
show = (CHOSEN["name"], CHOSEN["mode"]) if CHOSEN is not None else \
    tuple(c.sort_values(["n_pass", "jitter_reduction_%"], ascending=False).iloc[0][["name", "mode"]])
pose_s, seq_s = POSES[show]
r0, r1 = rel(raw), rel(pose_s)
rep2 = reps.iloc[1]
fig, ax = plt.subplots(2, 2, figsize=(18, 8), gridspec_kw={"width_ratios": [2.4, 1]})
for col, (xl, ttl) in enumerate([((0, t[-1]), "full"), ((t[rep2.start_f] - 0.2, t[rep2.end_f] + 0.2), "zoom rep 2")]):
    a0, a1 = ax[0, col], ax[1, col]
    a0.plot(t, r0[:, 15, 1] * 100, color="0.5", lw=1, label="raw / E4: L wrist y (rel. pelvis)")
    a0.plot(t, r1[:, 15, 1] * 100, color="C3", lw=2, label=f"{show[0]} ({show[1]})")
    a0.plot(t, r0[:, 15, 2] * 100 - 40, color="0.7", lw=1, label="raw: L wrist z − 40 cm")
    a0.plot(t, r1[:, 15, 2] * 100 - 40, color="C1", lw=2, label="smoothed z − 40 cm")
    a1.plot(t, 180 - (180 - knee_flex(raw)), color="0.5", lw=1, label="raw / E4: knee flexion (mean L/R)")
    a1.plot(t, knee_flex(pose_s), color="C0", lw=2, label="smoothed")
    for a_ in (a0, a1):
        for s_, e_ in eval_segs:
            a_.axvspan(t[s_], t[e_], color="#9ecae1", alpha=0.4, lw=0)
        a_.set_xlim(*xl); a_.grid(alpha=0.3)
    a0.set_title(f"left wrist ({ttl})"); a1.set_title(f"knee flexion ({ttl})"); a1.set_xlabel("time [s]")
ax[0, 0].set_ylabel("cm"); ax[1, 0].set_ylabel("deg"); ax[0, 0].legend(fontsize=7, ncol=2); ax[1, 0].legend(fontsize=8)
fig.suptitle(f"E7 representative joints: raw vs {show[0]} ({show[1]}){'' if CHOSEN is not None else ' [not adopted: best-scoring config shown]'}", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e7_joint_timeseries.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 200)
cols = ["name", "mode", "jitter_reduction_%", "knee_lag_frames", "squat_depth_change_cm", "knee_flex_loss_deg", "arm_range_loss_%",
        "apex_change_cm", "air_foot_rmse_m", "below_floor_%", "cons_2d_drop", "bone_change_max_%", "bone_change_max_tree_%", "n_pass", "PASS"]
print("BASE E4:", {k: round(v, 4) for k, v in BASE.items()})
print(c[cols].round(3).to_string(index=False))
print("\n[rule pass counts]\n", rule_tbl.to_string())
print("\n[decision]", json.dumps(decision, ensure_ascii=False))
if cmp_rows:
    print("\n[E7 vs E4]\n", pd.DataFrame(cmp_rows).round(4).to_string(index=False))
print("\n[info: replacement check for all passing configs]\n", pd.DataFrame(info_rows).round(2).to_string(index=False))
print("refined_final == E4:", np.allclose(np.load(os.path.join(PROC, f"{NAME}_refined_final.npy")), E4))
