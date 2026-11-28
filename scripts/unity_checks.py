"""Unity 시각화 보조 계산 (Unity를 실행하지 않고 Python에서 재현).

U1. 교수님 CSV 로더(BlazePoseDataFile.ImportCSVData)의 ±2프레임 이동평균이 버전 간 떨림 차이를 얼마나 줄이는가
    - Unity 코드와 똑같이 프레임 순서대로 제자리(in-place)에서 평균한다 → 앞쪽 2프레임은 이미 평균된 값이 섞임
U2. Unity 손 IK 목표를 팔마다 길이 비율로 늘리면(v2) 손 모은 프레임에서 X자 교차가 생기는가,
    어깨폭 비율 하나로 늘리면(ikBodyScale, v3) 데이터의 교차율이 유지되는가
    - 캐릭터 비율을 모르므로 q = (캐릭터 팔 길이 / 캐릭터 어깨폭) ÷ (데이터 팔 길이 / 데이터 어깨폭, 중앙값)을 바꿔 가며 계산

실행:  python scripts/unity_checks.py
출력:  data/output/tables/unity_loader_ma_jitter.csv, unity_ik_target_crossing.csv,
       data/output/figures/unity_ik_target_crossing.png
"""
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.eval_common import NAME, TAB, PROC, IMG, lab, quiet, acc  # noqa: E402
from scripts.p1_2_post_processing import body_frame  # noqa: E402

FIG = os.path.join(ROOT, "data", "output", "figures")
VERS = [("raw", "raw"), ("provided", "target"), ("E4", "refined_e4"), ("E9", "refined_e9"), ("FINAL", "refined_final")]
SEQ = {k: np.load(os.path.join(PROC, f"{NAME}_{f}.npy")) for k, f in VERS}
HANDS = np.linalg.norm(IMG[:, 15] - IMG[:, 16], axis=1) / lab.scale_px.values <= 1.0   # final_build.py와 같은 정의


# ---------------------------------------------------------------- U1
def unity_loader_ma(seq):
    """BlazePoseDataFile.ImportCSVData의 smoothing을 그대로 재현:
    for key in 0..T-1: frame[key] = mean(frame[max(0,key-2) .. min(T-1,key+2)])  (제자리 갱신)"""
    s = np.array(seq, float, copy=True)
    T = len(s)
    for k in range(T):
        s[k] = s[max(0, k - 2):min(T - 1, k + 2) + 1].mean(axis=0)
    return s


def quiet_jitter_wk(seq):
    """정지 구간 손목·무릎 3D 가속도 크기 평균 (eval_common.evaluate의 jitter_wk_abs와 같은 정의)"""
    A = acc(seq)
    return np.nanmean(np.linalg.norm(A[quiet][:, [15, 16, 25, 26]], axis=2))


rows = []
base_csv, base_unity = quiet_jitter_wk(SEQ["raw"]), quiet_jitter_wk(unity_loader_ma(SEQ["raw"]))
for k, _ in VERS:
    j0, j1 = quiet_jitter_wk(SEQ[k]), quiet_jitter_wk(unity_loader_ma(SEQ[k]))
    rows.append({"version": k, "jitter_csv": j0, "jitter_unity_loader": j1,
                 "x_raw_csv": j0 / base_csv, "x_raw_unity_loader": j1 / base_unity, "loader_reduction": j1 / j0})
u1 = pd.DataFrame(rows)
u1.to_csv(os.path.join(TAB, "unity_loader_ma_jitter.csv"), index=False)
print("U1  quiet jitter wrists+knees (m/s²)\n", u1.round(3).to_string(index=False))
e4, fin = u1.set_index("version").loc["E4"], u1.set_index("version").loc["FINAL"]
print(f"    FINAL vs E4 gap: CSV {e4.jitter_csv - fin.jitter_csv:.2f} → Unity loader {e4.jitter_unity_loader - fin.jitter_unity_loader:.2f} m/s²")


# ---------------------------------------------------------------- U2
def crossing_rate(sq, mask, q, method):
    """손 IK 목표의 몸통 기준 교차율 (%, mask 프레임).
    method: 'data'     = 데이터 손목 그대로
            'per_arm'  = 캐릭터 어깨 + (손목 − 어깨) × 캐릭터 팔 길이 / 그 프레임 데이터 팔 길이  (v2, 팔마다 따로)
            'body'     = 캐릭터 어깨 중점 + (손목 − 어깨 중점) × 캐릭터 어깨폭 / 데이터 어깨폭  (v3, ikBodyScale)
    캐릭터: 어깨폭 = 데이터 어깨폭(a = 1로 정규화), 두 팔 길이 같음 = q × 중앙값(데이터 평균 팔 길이 / 어깨폭) × 어깨폭"""
    ms, lat, up, fwd = body_frame(sq)
    S = {0: sq[:, 11], 1: sq[:, 12]}; Wr = {0: sq[:, 15], 1: sq[:, 16]}; E = {0: sq[:, 13], 1: sq[:, 14]}
    arm = {i: np.linalg.norm(E[i] - S[i], axis=1) + np.linalg.norm(Wr[i] - E[i], axis=1) for i in (0, 1)}
    sw = np.linalg.norm(S[1] - S[0], axis=1)
    prop = np.median((arm[0] + arm[1]) / 2 / sw)
    char_len = q * prop * sw                      # 캐릭터 팔 길이 (두 팔 같음)
    if method == "data":
        tgt = Wr
    elif method == "per_arm":
        tgt = {i: S[i] + (Wr[i] - S[i]) * (char_len / arm[i])[:, None] for i in (0, 1)}
    else:   # body: 캐릭터 어깨폭 = 데이터 어깨폭이므로 비율 1 (닮은꼴 변환이라 q와 무관)
        tgt = {i: ms + (Wr[i] - ms) * 1.0 for i in (0, 1)}
    lx = lambda p: ((p - ms) * lat).sum(1)
    cross = lx(tgt[0]) > lx(tgt[1])               # 왼손이 오른손보다 몸 오른쪽 → X자 교차
    return cross[mask].mean() * 100


QS = [0.8, 1.0, 1.2, 1.4, 1.6]
rows = []
for k in ("E4", "E9", "FINAL"):
    sq = SEQ[k]
    rows.append({"version": k, "method": "data", "q": np.nan, "crossing_hands_%": crossing_rate(sq, HANDS, 1, "data"),
                 "crossing_all_%": crossing_rate(sq, np.ones(len(sq), bool), 1, "data")})
    for q in QS:
        for m in ("per_arm", "body"):
            rows.append({"version": k, "method": m, "q": q, "crossing_hands_%": crossing_rate(sq, HANDS, q, m),
                         "crossing_all_%": crossing_rate(sq, np.ones(len(sq), bool), q, m)})
u2 = pd.DataFrame(rows)
u2.to_csv(os.path.join(TAB, "unity_ik_target_crossing.csv"), index=False)
fs = SEQ["FINAL"]
armL = np.median(np.linalg.norm(fs[:, 13] - fs[:, 11], axis=1)), np.median(np.linalg.norm(fs[:, 15] - fs[:, 13], axis=1))
armR = np.median(np.linalg.norm(fs[:, 14] - fs[:, 12], axis=1)), np.median(np.linalg.norm(fs[:, 16] - fs[:, 14], axis=1))
print(f"\nU2  hands-together frames: {HANDS.sum()} / {len(HANDS)}")
print(f"    FINAL data arm (upper, fore) median: L {armL[0]:.3f}, {armL[1]:.3f} / R {armR[0]:.3f}, {armR[1]:.3f}")
print(u2.round(1).to_string(index=False))

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, k in zip(ax, ("E4", "FINAL")):
    d = u2[u2.version == k]
    for m, c, lbl in (("per_arm", "tab:red", "per-arm length ratio (v2)"), ("body", "tab:green", "one shoulder-width ratio (v3, ikBodyScale)")):
        dm = d[d.method == m]
        a.plot(dm.q, dm["crossing_hands_%"], "o-", color=c, label=lbl)
    a.axhline(d[d.method == "data"]["crossing_hands_%"].iloc[0], color="k", ls="--", lw=1, label="data (no IK)")
    a.set_title(f"{k}: wrist crossing of IK targets")
    a.set_xlabel("q = avatar (arm / shoulder width) ÷ data (arm / shoulder width)")
    a.grid(alpha=0.3)
ax[0].set_ylabel("crossing [% of hands-together frames]")
ax[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "unity_ik_target_crossing.png"), dpi=130)
print("saved figure / tables")
