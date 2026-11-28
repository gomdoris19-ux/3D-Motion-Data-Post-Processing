"""최종본 생성: 팔 깊이 보정(E9 (c)) → 땅 구간 자세 스무딩(E8: Butterworth 6 Hz, 위치, k5 r5) → refine_sequence(E4 설정).
(E9에서 참고용으로 계산한 P-B와 같은 설정. E8 동점 중 k5 r5는 사용자가 결과 확인 후 선택)

실행 (프로젝트 루트에서):  python scripts/final_build.py
출력: data/processed/<base>_refined_e9b.npy/.csv, <base>_refined_final.npy/.csv,
      data/output/tables/final_decision.json, final_vs_e4.csv
"""
import os
import sys
import json

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.eval_common import NAME, TAB, PROC, FPS, IMG, VIS, raw, lab, state, T, TIMES, refine, evaluate  # noqa: E402
from scripts.p1_2_post_processing import (  # noqa: E402
    inward_ramp_weight, fix_arm_depth, airborne_blend_weight, smooth_pose_masked, body_frame, export_unity_csv)

# ---- 최종 파이프라인 ----
HANDS = np.linalg.norm(IMG[:, 15] - IMG[:, 16], axis=1) / lab.scale_px.values <= 1.0
W_ARM = inward_ramp_weight(HANDS, ramp=5)
W_SMOOTH = airborne_blend_weight(T, FPS, TIMES, k=5, ramp=5)
pose_arm, arm_info = fix_arm_depth(raw, W_ARM, mode="c", vis=VIS)
pose_final = smooth_pose_masked(pose_arm, FPS, "butter", W_SMOOTH, mode="position", cutoff_hz=6, order=2)
FINAL = refine(pose_final)
E4 = refine(raw)
assert np.allclose(E4, np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy")))

for nm in ("e9b", "final"):
    np.save(os.path.join(PROC, f"{NAME}_refined_{nm}.npy"), FINAL)
    export_unity_csv(FINAL, os.path.join(PROC, f"{NAME}_refined_{nm}.csv"))
fd = {"FINAL": "E9+E8",
      "pipeline": "E9 (c) arm depth fix (hands together) → E8 ground-only pose smoothing (Butterworth 6 Hz, position, k5 r5) → refine_sequence (E4 settings)",
      "source": "user decision after E9 (= E9 P-B). E8 tie (11 configs) resolved by user after seeing results: k5 r5 (changes the raw pose least)",
      "arm_depth_fix": "E9 (c)", "pose_smoothing": "BW 6 Hz k5 r5 (position)"}
json.dump(fd, open(os.path.join(TAB, "final_decision.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)


# ---- E4 대비 비교 ----
def arm_metrics(pose):
    ms, lat, up, fwd = body_frame(pose)
    B = lambda j, ax: ((pose[:, j] - ms) * ax).sum(1) * 100
    fL, fR = B(15, fwd), B(16, fwd)
    return {"wrist_crossing_%": (B(15, lat) > B(16, lat)).mean() * 100,
            "wrist_fwd_offset_hands_cm": np.median(np.abs(fL - fR)[HANDS]),
            "wrist_dist_hands_cm": np.median(np.linalg.norm(pose[HANDS, 15] - pose[HANDS, 16], axis=1)) * 100}


def elbow_angles(p):
    out = []
    for sh, el, wr in ((11, 13, 15), (12, 14, 16)):
        v1, v2 = p[:, sh] - p[:, el], p[:, wr] - p[:, el]
        out.append(np.degrees(np.arccos(np.clip((v1 * v2).sum(1) / np.linalg.norm(v1, axis=1) / np.linalg.norm(v2, axis=1), -1, 1))))
    return np.stack(out, axis=1)


m4 = {**evaluate(E4, raw), **arm_metrics(raw)}
mf = {**evaluate(FINAL, pose_final), **arm_metrics(pose_final)}
dang = np.abs(elbow_angles(pose_final) - elbow_angles(raw))
mf["elbow_angle_change_median_deg"] = float(np.median(dang)); m4["elbow_angle_change_median_deg"] = 0.0
mf["elbow_angle_change_max_deg"] = float(dang.max()); m4["elbow_angle_change_max_deg"] = 0.0

# 방향: "−" 작을수록 좋음, "abs" 절댓값이 작을수록 좋음, "+" 클수록 좋음, "info" 좋고 나쁨 없음(보고만)
DIR = {
    "jitter_wrists_x_raw": "−", "jitter_elbows_x_raw": "−", "jitter_knees_x_raw": "−", "jitter_ankles_x_raw": "−",
    "jitter_head_x_raw": "−", "jitter_wk_abs": "−", "head_y_jitter_x_raw": "−", "jerk_rms_all": "−", "air_jerk_wk": "−",
    "squat_depth_err_cm": "abs", "apex_err_cm": "abs", "air_foot_rmse_m": "−", "ground_pelvis_rmse_m": "−",
    "corr_squat_depth_err_cm": "abs", "corr_apex_err_cm": "abs", "corr_air_foot_rmse_m": "−", "corr_ground_pelvis_rmse_m": "−",
    "knee_lag_frames": "abs", "arm_range_loss_%": "abs", "below_floor_%": "−", "ground_foot_p95_cm": "−",
    "R_minus_L_toe_cm": "abs", "takeoff_dv_dist_2d": "−", "landing_dv_dist_2d": "−", "trunk_tilt_deg": "−",
    "cons_2d": "+", "bone_change_max_%": "−", "bone_p95_max_%": "−", "bone_frame_max_%": "−", "bone_frame_max_cm": "−",
    "wrist_crossing_%": "−", "wrist_fwd_offset_hands_cm": "−", "wrist_dist_hands_cm": "−",
    "elbow_angle_change_median_deg": "−", "elbow_angle_change_max_deg": "−",
    "squat_depth_m": "info", "knee_flex_max_deg": "info", "apex_rise_m": "info",
}
rows = []
for k, d in DIR.items():
    a, b = float(m4[k]), float(mf[k])
    if d == "info":
        v = "info"
    else:
        sa, sb = (abs(a), abs(b)) if d == "abs" else (a, b)
        if d == "+":
            sa, sb = -sa, -sb
        v = "same" if abs(sb - sa) <= 1e-9 + 1e-6 * abs(sa) else ("better" if sb < sa else "WORSE")
    rows.append({"metric": k, "E4": a, "Final (E9+E8)": b, "change": b - a, "direction": d, "verdict": v})
cmp = pd.DataFrame(rows)
cmp.to_csv(os.path.join(TAB, "final_vs_e4.csv"), index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_rows", 100)
print(cmp.round(4).to_string(index=False))
print("\nWORSE:\n", cmp[cmp.verdict == "WORSE"].round(4).to_string(index=False))
print("IK unreachable L/R %:", round((~arm_info['reach_L'][W_ARM > 0]).mean() * 100, 2), round((~arm_info['reach_R'][W_ARM > 0]).mean() * 100, 2))
