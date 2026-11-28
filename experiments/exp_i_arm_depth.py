"""실험 I (E9, H23): 손 모은 자세에서 팔이 X자로 교차하는 문제 — 손목 깊이 맞춤 + 팔꿈치 2-bone IK.

규칙: EXPERIMENTS.md E9 '사전 규칙'
실행 (프로젝트 루트에서):  python scripts/exp_i_arm_depth.py
출력: data/output/tables/e9_*.csv, e9_decision.json, (채택 시) final_decision.json 갱신,
      data/output/figures/e9_*.png, data/processed/<base>_refined_e9.npy/.csv
"""
import os
import sys
import json

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.eval_common import (  # noqa: E402
    NAME, TAB, PROC, FPS, IMG, VIS, raw, lab, reps, T, t, state, prep, ground, TIMES, eval_segs, refine, evaluate, rel)
from scripts.p1_2_post_processing import (  # noqa: E402
    body_frame, inward_ramp_weight, fix_arm_depth, airborne_blend_weight, smooth_pose_masked, export_unity_csv)
from scripts.eval_common import bone_length_change_stats  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

FIG = os.path.join(ROOT, "data", "output", "figures")
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")

# 기준 버전
E4 = refine(raw)
assert np.allclose(E4, np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy")))
W8 = airborne_blend_weight(T, FPS, TIMES, k=5, ramp=5)
E8_KW = dict(cutoff_hz=6, order=2)


def e8_smooth(pose):
    return smooth_pose_masked(pose, FPS, "butter", W8, mode="position", **E8_KW)


POSE8 = e8_smooth(raw)
E8 = refine(POSE8)
assert np.allclose(E8, np.load(os.path.join(PROC, f"{NAME}_refined_e8.npy")))

# 손 모은 프레임 (사전 규칙: 2D 손목 거리 / E1 골반폭 스케일 ≤ 1.0, 안쪽 코사인 ramp 5)
D2 = np.linalg.norm(IMG[:, 15] - IMG[:, 16], axis=1) / lab.scale_px.values
HANDS = D2 <= 1.0
W9 = inward_ramp_weight(HANDS, ramp=5)


def arm_metrics(pose):
    ms, lat, up, fwd = body_frame(pose)
    B = lambda j, ax: ((pose[:, j] - ms) * ax).sum(1) * 100
    fL, fR = B(15, fwd), B(16, fwd)
    cross = B(15, lat) > B(16, lat)
    return {"fwd_diff_hands_cm": np.median(np.abs(fL - fR)[HANDS]), "fwd_diff_all_cm": np.median(np.abs(fL - fR)),
            "cross_%": cross.mean() * 100, "cross_ground_label_%": cross[state == "ground"].mean() * 100,
            "cross_hands_%": cross[HANDS].mean() * 100,
            "wrist_dist_cm": np.median(np.linalg.norm(pose[:, 15] - pose[:, 16], axis=1)) * 100,
            "wrist_dist_hands_cm": np.median(np.linalg.norm(pose[HANDS, 15] - pose[HANDS, 16], axis=1)) * 100,
            "elbow_fwd_L_cm": np.median(B(13, fwd)), "elbow_fwd_R_cm": np.median(B(14, fwd)),
            "wrist_fwd_L_cm": np.median(fL), "wrist_fwd_R_cm": np.median(fR),
            "_fL": fL, "_fR": fR, "_cross": cross, "_latL": B(15, lat), "_latR": B(16, lat)}


def elbow_angle(pose, sh, el, wr):
    v1, v2 = pose[:, sh] - pose[:, el], pose[:, wr] - pose[:, el]
    return np.degrees(np.arccos(np.clip((v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1), -1, 1)))


def fix_metrics(pose_new, info):
    m = W9 > 0
    out = {"wrist_xy_max_change_m": float(np.abs(pose_new[:, [15, 16], :2] - raw[:, [15, 16], :2]).max()),
           "elbow_xy_max_change_cm": float(np.abs(pose_new[:, [13, 14], :2] - raw[:, [13, 14], :2]).max() * 100)}
    disp = np.linalg.norm(pose_new[:, [13, 14]] - raw[:, [13, 14]], axis=2) * 100
    out["elbow_disp_median_cm"] = float(np.median(disp[m])); out["elbow_disp_max_cm"] = float(disp.max())
    dang = np.abs(np.stack([elbow_angle(pose_new, 11, 13, 15) - elbow_angle(raw, 11, 13, 15),
                            elbow_angle(pose_new, 12, 14, 16) - elbow_angle(raw, 12, 14, 16)], axis=1))
    out["elbow_angle_change_median_deg"] = float(np.median(dang[m])); out["elbow_angle_change_max_deg"] = float(dang.max())
    out["unreachable_L_%"] = float((~info["reach_L"][m]).mean() * 100)
    out["unreachable_R_%"] = float((~info["reach_R"][m]).mean() * 100)
    b = bone_length_change_stats(pose_new, raw, POSE_CONNECTIONS)
    out.update({"pose_bone_median_max_%": b["median_max_%"], "pose_bone_p95_max_%": b["p95_max_%"],
                "pose_bone_frame_max_%": b["frame_max_%"]})
    return out


BASE4 = evaluate(E4, raw); BASE8 = evaluate(E8, POSE8)
ARM_RAW = arm_metrics(raw); ARM8 = arm_metrics(POSE8)
rows = [dict(version="E4 (current final)", pipeline="-", **{k: v for k, v in ARM_RAW.items() if not k.startswith("_")}, **BASE4),
        dict(version="E8 (ground-only smoothing, ref.)", pipeline="-", **{k: v for k, v in ARM8.items() if not k.startswith("_")}, **BASE8)]
VAR = {}
for mode in ("a", "b", "c"):
    pose9, info = fix_arm_depth(raw, W9, mode=mode, vis=VIS)
    fm = fix_metrics(pose9, info)
    seqA = refine(pose9)
    poseB = e8_smooth(pose9); seqB = refine(poseB)
    for pl, (seq, pose) in {"P-A (E9 → E4 pipeline)": (seqA, pose9), "P-B (E9 → E8 smoothing → E4 pipeline)": (seqB, poseB)}.items():
        am = arm_metrics(pose)
        r = dict(version=f"E9 ({mode})", pipeline=pl, **{k: v for k, v in am.items() if not k.startswith("_")}, **evaluate(seq, pose), **fm)
        rows.append(r)
    VAR[mode] = dict(pose=pose9, info=info, seqA=seqA, poseB=poseB, seqB=seqB)
df = pd.DataFrame(rows)

# 채택 조건 (P-A, E4 대비)
A = df[df.pipeline.str.startswith("P-A")].copy()
cond = {
    "1 fwd diff (hands) ≤ 3 cm": A.fwd_diff_hands_cm <= 3,
    "2 crossing ≤ 5%": A["cross_%"] <= 5,
    "3 wrist x,y change = 0": A.wrist_xy_max_change_m < 1e-6,
    "4 bone change = 0 (3 stats)": (A["bone_change_max_%"] < 1e-4) & (A["bone_p95_max_%"] < 1e-4) & (A["bone_frame_max_%"] < 1e-4),
    "5a quiet jitter ≤ E4×1.02": A.jitter_wk_abs <= BASE4["jitter_wk_abs"] * 1.02,
    "5b apex change ≤ 0.1 cm": (A.apex_rise_m - BASE4["apex_rise_m"]).abs() * 100 <= 0.1,
    "5c air foot ≤ E4+0.0005": A.air_foot_rmse_m <= BASE4["air_foot_rmse_m"] + 0.0005,
    "5d below floor 0": A["below_floor_%"] == 0,
}
for k, v in cond.items():
    A[k] = v
A["PASS"] = A[list(cond)].all(axis=1)
A["n_pass"] = A[list(cond)].sum(axis=1)
passing = A[A.PASS].sort_values(["elbow_disp_median_cm", "elbow_angle_change_median_deg"])
decision = {"n_variants": 3, "passing": passing.version.tolist(), "chosen": None, "FINAL": "E4"}
if len(passing):
    chosen = passing.iloc[0]; decision["chosen"] = chosen.version; decision["FINAL"] = "E9"
else:
    chosen = A.sort_values(["n_pass", "elbow_disp_median_cm"], ascending=[False, True]).iloc[0]
    decision["chosen_for_reference"] = chosen.version
mode_c = chosen.version.split("(")[1][0]
np.save(os.path.join(PROC, f"{NAME}_refined_e9.npy"), VAR[mode_c]["seqA"])
export_unity_csv(VAR[mode_c]["seqA"], os.path.join(PROC, f"{NAME}_refined_e9.csv"))
if decision["FINAL"] == "E9":
    np.save(os.path.join(PROC, f"{NAME}_refined_final.npy"), VAR[mode_c]["seqA"])
    export_unity_csv(VAR[mode_c]["seqA"], os.path.join(PROC, f"{NAME}_refined_final.csv"))
    fd = json.load(open(os.path.join(TAB, "final_decision.json"), encoding="utf-8"))
    fd.update({"FINAL": "E9", "source": "E9 adoption rule (E4 → E9)", "arm_depth_fix": chosen.version})
    json.dump(fd, open(os.path.join(TAB, "final_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# 원인 진단: 상체 회전각 (BlazePose 3D vs 2D 비율)
sh3 = raw[:, 11] - raw[:, 12]
yaw3 = np.degrees(np.arctan2(sh3[:, 2], sh3[:, 0]))
sw2 = np.linalg.norm(IMG[:, 11] - IMG[:, 12], axis=1); tr2 = np.linalg.norm((IMG[:, 11] + IMG[:, 12]) / 2 - (IMG[:, 23] + IMG[:, 24]) / 2, axis=1)
sw3 = np.linalg.norm(sh3, axis=1); tr3 = np.linalg.norm((raw[:, 11] + raw[:, 12]) / 2 - (raw[:, 23] + raw[:, 24]) / 2, axis=1)
cos2 = np.clip((sw2 / tr2) / (sw3 / tr3), -1, 1)
yaw2 = np.degrees(np.arccos(cos2))
hip3 = raw[:, 23] - raw[:, 24]; yaw3h = np.degrees(np.arctan2(hip3[:, 2], hip3[:, 0]))
diag = pd.DataFrame([{"frames": nm, "BlazePose 3D shoulder-line yaw [deg]": np.median(np.abs(yaw3[m])),
                      "BlazePose 3D hip-line yaw [deg]": np.median(np.abs(yaw3h[m])),
                      "2D-ratio yaw estimate [deg]": np.median(yaw2[m]), "2D/3D ratio (cos)": np.median(cos2[m])}
                     for nm, m in [("prep", prep), ("all", np.ones(T, bool)), ("hands together", HANDS)]])
diag.to_csv(os.path.join(TAB, "e9_yaw_diagnosis.csv"), index=False)

df.drop(columns=[c for c in df.columns if c.startswith("_")], errors="ignore").to_csv(os.path.join(TAB, "e9_all_metrics.csv"), index=False)
A.drop(columns=[c for c in A.columns if c.startswith("_")], errors="ignore").to_csv(os.path.join(TAB, "e9_conditions.csv"), index=False)
json.dump(decision, open(os.path.join(TAB, "e9_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

# ---------------------------------------------------------------------
# 그림 0: 손 모은 프레임 판정 확인
# ---------------------------------------------------------------------
cap = cv2.VideoCapture(VIDEO)
below = np.flatnonzero(HANDS); above = np.flatnonzero(~HANDS)
picks = [("typical (median)", int(below[np.argmin(np.abs(D2[below] - np.median(D2)))])),
         ("largest ≤ 1.0 (still 'together')", int(below[np.argmax(D2[below])])),
         ("smallest > 1.0 ('apart')", int(above[np.argmin(D2[above])])),
         ("largest ('apart')", int(np.argmax(D2)))]
fig, axs = plt.subplots(1, 4, figsize=(16, 6.5))
for a_, (ttl, f) in zip(axs, picks):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
    a_.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    p = IMG[f]
    a_.plot(p[[11, 13, 15], 0], p[[11, 13, 15], 1], "-o", color="#00bcd4", lw=3, ms=4)
    a_.plot(p[[12, 14, 16], 0], p[[12, 14, 16], 1], "-o", color="#e040fb", lw=3, ms=4)
    cx, cy = p[[11, 12, 15, 16], 0].mean(), p[[11, 12, 15, 16], 1].mean()
    a_.set_xlim(cx - 260, cx + 260); a_.set_ylim(cy + 300, cy - 300); a_.axis("off")
    a_.set_title(f"{ttl}\nf={f}, d/scale={D2[f]:.2f} → {'together' if HANDS[f] else 'apart'}", fontsize=10)
cap.release()
fig.suptitle(f"E9 hands-together check (threshold 1.0): {HANDS.sum()} / {T} frames together; cyan = L arm, magenta = R arm", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e9_hands_mask_check.png"), dpi=100); plt.close(fig)

# ---------------------------------------------------------------------
# 그림 1: f=20, f=217 정면·옆·위 (전후 겹침) + 영상
# ---------------------------------------------------------------------
best_pose = VAR[mode_c]["pose"]
CL, CR, CB = "#00bcd4", "#e040fb", "0.6"
cap = cv2.VideoCapture(VIDEO)
fig, axs = plt.subplots(2, 4, figsize=(20, 11))
for row, f in enumerate([20, 217]):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f); ok, fr = cap.read()
    a_ = axs[row, 0]; a_.imshow(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    p = IMG[f]; cx, cy = p[[11, 12], 0].mean(), p[[11, 12, 23, 24], 1].mean()
    a_.plot(p[[11, 13, 15], 0], p[[11, 13, 15], 1], "-o", color=CL, lw=3); a_.plot(p[[12, 14, 16], 0], p[[12, 14, 16], 1], "-o", color=CR, lw=3)
    a_.set_xlim(cx - 300, cx + 300); a_.set_ylim(cy + 350, cy - 350); a_.axis("off"); a_.set_title(f"video f={f}")
    for col, (i0, i1, vn) in enumerate([(0, 1, "front (x–y)"), (2, 1, "side (z–y, camera at left)"), (0, 2, "top (x–z, camera at bottom)")], start=1):
        a_ = axs[row, col]
        for pose, ls, lw, alpha, tag in [(raw, "--", 1.5, 0.6, "before"), (best_pose, "-", 3, 1.0, "after")]:
            q = rel(pose)[f]
            for a, b in POSE_CONNECTIONS:
                if (a, b) in [(11, 13), (13, 15), (12, 14), (14, 16)]:
                    continue
                a_.plot([q[a, i0], q[b, i0]], [q[a, i1], q[b, i1]], color=CB, lw=1, ls=ls, alpha=alpha)
            a_.plot(q[[11, 13, 15], i0], q[[11, 13, 15], i1], "o" + ls, color=CL, lw=lw, alpha=alpha, label=f"L arm {tag}")
            a_.plot(q[[12, 14, 16], i0], q[[12, 14, 16], i1], "o" + ls, color=CR, lw=lw, alpha=alpha, label=f"R arm {tag}")
        a_.set_aspect("equal"); a_.grid(alpha=0.3); a_.set_title(f"{vn}", fontsize=10)
        if i1 == 2:
            a_.invert_yaxis()
    axs[row, 1].legend(fontsize=7, loc="lower left")
cap.release()
fig.suptitle(f"E9 {chosen.version}: dashed = before (raw), solid = after", fontsize=12)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e9_arm_views.png"), dpi=100); plt.close(fig)

# 그림 2: 시계열
am0, am1 = ARM_RAW, arm_metrics(best_pose)
fig, ax = plt.subplots(3, 1, figsize=(15, 9), sharex=True)
ax[0].plot(t, np.abs(am0["_fL"] - am0["_fR"]), color="0.5", lw=1.2, label="before"); ax[0].plot(t, np.abs(am1["_fL"] - am1["_fR"]), "C3", lw=1.8, label="after")
ax[0].axhline(3, color="r", ls="--", lw=1); ax[0].set_ylabel("|fwd L − fwd R| [cm]"); ax[0].legend(fontsize=8)
ax[0].set_title("(a) front–back offset between the wrists (body frame)")
ax[1].plot(t, am0["_latL"] - am0["_latR"], color="0.5", lw=1.2, label="before"); ax[1].plot(t, am1["_latL"] - am1["_latR"], "C3", lw=1.8, label="after")
ax[1].axhline(0, color="k", lw=1); ax[1].set_ylabel("lat L − lat R [cm]  (>0 = crossed)")
ax[1].set_title(f"(b) wrist crossing: before {am0['cross_%']:.1f}% → after {am1['cross_%']:.1f}% of frames")
ax[2].plot(t, np.linalg.norm(raw[:, 15] - raw[:, 16], axis=1) * 100, color="0.5", lw=1.2, label="before")
ax[2].plot(t, np.linalg.norm(best_pose[:, 15] - best_pose[:, 16], axis=1) * 100, "C3", lw=1.8, label="after")
ax[2].set_ylabel("wrist distance [cm]"); ax[2].set_xlabel("time [s]"); ax[2].set_title("(c) 3D distance between wrists")
for a_ in ax:
    tw = a_.twinx(); tw.fill_between(t, 0, W9, color="g", alpha=0.12, step="mid"); tw.set_ylim(0, 3); tw.set_yticks([0, 1]); tw.set_ylabel("w (hands)", color="g")
    for s_, e_ in eval_segs:
        a_.axvspan(t[s_], t[e_], color="#9ecae1", alpha=0.3, lw=0)
    a_.grid(alpha=0.3)
fig.suptitle(f"E9 {chosen.version}: green fill = hands-together weight, blue = airborne", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e9_arm_timeseries.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
print("hands-together frames:", int(HANDS.sum()), "/", T, " apart:", np.flatnonzero(~HANDS).tolist())
show = ["version", "pipeline", "fwd_diff_hands_cm", "cross_%", "cross_ground_label_%", "wrist_dist_cm", "elbow_fwd_L_cm", "elbow_fwd_R_cm",
        "wrist_fwd_L_cm", "wrist_fwd_R_cm", "jitter_wk_abs", "jitter_wrists_x_raw", "jitter_elbows_x_raw", "apex_rise_m", "air_foot_rmse_m",
        "below_floor_%", "bone_change_max_%", "bone_p95_max_%", "bone_frame_max_%"]
print(df[show].round(3).to_string(index=False))
print("\n[fix metrics P-A]\n", A[["version", "wrist_xy_max_change_m", "elbow_xy_max_change_cm", "elbow_disp_median_cm", "elbow_disp_max_cm",
                                 "elbow_angle_change_median_deg", "elbow_angle_change_max_deg", "unreachable_L_%", "unreachable_R_%",
                                 "pose_bone_median_max_%", "pose_bone_p95_max_%", "pose_bone_frame_max_%"]].round(4).to_string(index=False))
print("\n[conditions]\n", A[["version"] + list(cond) + ["PASS"]].to_string(index=False))
print("\n[decision]", json.dumps(decision, ensure_ascii=False))
print("\n[yaw diagnosis]\n", diag.round(2).to_string(index=False))
