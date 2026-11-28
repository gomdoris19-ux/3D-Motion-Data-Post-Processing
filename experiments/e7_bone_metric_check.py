"""E7·E5 기록 수정용: 뼈 길이 변화를 세 가지 통계(뼈별 중앙값의 최대 / p95 최대 / 프레임별 최대)로 다시 계산.

실행 (프로젝트 루트에서):  python scripts/e7_bone_metric_check.py
출력: data/output/tables/e7_bone_metric_check.csv
"""
import os
import sys
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import load_raw_keypoints  # noqa: E402
from experiments.experimental_methods import smooth_axis_sg  # noqa: E402
from scripts.eval_common import bone_length_change_stats  # noqa: E402
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
raw = load_raw_keypoints(os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz"))
PROC = os.path.join(ROOT, "data", "processed")
E5_BONES = [(11, 13), (12, 14), (13, 15), (14, 16), (23, 25), (24, 26), (25, 27), (26, 28), (11, 12), (23, 24)]
NAMES = {(11, 13): "L upper arm", (12, 14): "R upper arm", (13, 15): "L forearm", (14, 16): "R forearm",
         (23, 25): "L thigh", (24, 26): "R thigh", (25, 27): "L shank", (26, 28): "R shank", (11, 12): "shoulders",
         (23, 24): "hips"}

cases = {"E4 (refined_e4)": np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy")),
         "E7 chosen BW 8 Hz position (refined_e7)": np.load(os.path.join(PROC, f"{NAME}_refined_e7.npy")),
         "E5 refined_e5 (roll leveling)": np.load(os.path.join(PROC, f"{NAME}_refined_e5.npy"))}
for w in (5, 9, 21, 31):   # E5 H15: z-SG 2차 (뼈 길이는 회전·평행이동·IK와 무관하게 z 평활만으로 결정됨)
    cases[f"E5 H15 z-SG o2 w{w}"] = smooth_axis_sg(raw, 2, w, 2)

rows = []
for nm, s in cases.items():
    for set_name, bones in [("16 POSE_CONNECTIONS (E7 set)", POSE_CONNECTIONS), ("10 bones (E5 set)", E5_BONES)]:
        r = bone_length_change_stats(s, raw, bones)
        a, b = map(int, r["frame_max_bone"].split("-"))
        r.update({"case": nm, "bone_set": set_name, "frame_max_bone_name": NAMES.get((a, b), r["frame_max_bone"])})
        rows.append(r)
df = pd.DataFrame(rows)[["case", "bone_set", "median_max_%", "median_max_bone", "p95_max_%", "p95_max_bone",
                         "frame_max_%", "frame_max_bone", "frame_max_bone_name", "frame_max_frame", "frame_max_abs_cm"]]
df.to_csv(os.path.join(ROOT, "data", "output", "tables", "e7_bone_metric_check.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(df.round(3).to_string(index=False))
