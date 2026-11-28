"""raw 키포인트(골반 원점, 후처리 없음)를 Unity용 CSV로 저장한다 (Unity 5버전 비교 재생용).

실행 (프로젝트 루트에서):  python scripts/export_raw_csv.py
출력: data/processed/<base>_raw.csv  (frame, landmark, x, y, z, visibility)
"""
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import export_unity_csv  # noqa: E402

BASE = os.path.join(ROOT, "data", "processed", "How_to_Do_Squat_Jumps_(Full_Depth)")

raw = np.load(BASE + "_raw.npy")
print("raw.npy:", raw.shape, raw.dtype, "NaN:", int(np.isnan(raw).sum()))
export_unity_csv(raw, BASE + "_raw.csv")

# Unity에서 같이 재생할 5개 CSV 확인
for s in ["raw", "target", "refined_e4", "refined_e9", "refined_final"]:
    d = pd.read_csv(f"{BASE}_{s}.csv")
    print(f"{s:14s} rows={len(d)} cols={list(d.columns)} frames={d.iloc[:, 0].nunique()} NaN={int(d.isna().sum().sum())}")
