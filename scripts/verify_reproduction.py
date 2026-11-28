"""재현 확인: run_all.py로 다시 만든 결과가 제출한 결과와 같은지 비교한다.

실행 (어느 폴더에서든):  python scripts/verify_reproduction.py
비교 대상
  - data/processed/<base>_target.npy, _refined_final.npy  ↔  data/reference/ 의 제출본 (허용 오차 1e-6 m)
  - data/output/tables/final_summary_table.csv            ↔  data/reference/final_summary_table.csv (표의 문자열 그대로)
PC마다 수치 라이브러리가 달라 마지막 자리 정도는 다를 수 있으므로 npy는 오차 범위로 비교한다.
"""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = "How_to_Do_Squat_Jumps_(Full_Depth)"
REF = os.path.join(ROOT, "data", "reference")
PROC = os.path.join(ROOT, "data", "processed")
TAB = os.path.join(ROOT, "data", "output", "tables")
TOL = 1e-6

ok = True
for name in ("target", "refined_final"):
    new_p, ref_p = os.path.join(PROC, f"{BASE}_{name}.npy"), os.path.join(REF, f"{BASE}_{name}.npy")
    if not os.path.exists(new_p):
        print(f"[없음] {new_p}  → 먼저 python scripts/run_all.py 를 실행하세요")
        ok = False
        continue
    new, ref = np.load(new_p), np.load(ref_p)
    if new.shape != ref.shape:
        print(f"[다름] {name}: 크기 {new.shape} vs 제출본 {ref.shape}")
        ok = False
        continue
    diff = float(np.abs(new - ref).max())
    same = diff <= TOL
    ok &= same
    print(f"[{'같음' if same else '다름'}] {name}.npy  최대 차이 {diff:.2e} m (허용 {TOL:.0e})")

new_t, ref_t = os.path.join(TAB, "final_summary_table.csv"), os.path.join(REF, "final_summary_table.csv")
if os.path.exists(new_t):
    a = open(new_t, encoding="utf-8-sig").read().splitlines()
    b = open(ref_t, encoding="utf-8-sig").read().splitlines()
    rows = [(x, y) for x, y in zip(a, b) if x != y]
    same = not rows and len(a) == len(b)
    ok &= same
    print(f"[{'같음' if same else '다름'}] final_summary_table.csv  ({len(b)}줄)")
    for x, y in rows[:5]:
        print("   새 결과:", x[:110])
        print("   제출본 :", y[:110])
else:
    print("[없음] final_summary_table.csv")
    ok = False

print("\n결과:", "제출한 결과와 같습니다 (재현 성공)" if ok else "제출한 결과와 다릅니다 (위 항목 확인)")
sys.exit(0 if ok else 1)
