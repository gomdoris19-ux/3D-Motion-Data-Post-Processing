"""E1–E8 공통 평가 (E9부터 사용). exp_h_ground_only_smoothing.py의 evaluate와 같은 정의.

from scripts.eval_common import CTX, refine, evaluate
"""
import os
import sys
import json

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, airborne_segments, contact_times_from_clearance, refine_sequence)
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402


def bone_length_change_stats(seq, ref, bones):
    """[채택, E8, 평가 지표 (후처리 방법 아님): p1_2_post_processing.py에서 옮김]
    뼈 길이 변화 세 가지 (E8): bones = [(a, b), ...], ref = 비교 기준(보통 raw).
    rel = |L_seq − L_ref| / L_ref (프레임별)
      median_max_%  : 뼈마다 프레임별 rel의 중앙값 → 그중 최댓값  (E5·E7 표의 '최대 뼈 길이 변화'와 같은 정의)
      p95_max_%     : 뼈마다 rel의 95 백분위 → 그중 최댓값
      frame_max_%   : 모든 뼈·프레임 중 rel 최댓값 (+ 그 뼈, 프레임, 절대 변화 cm)"""
    best = None
    med, p95 = {}, {}
    for a, b in bones:
        L0 = np.linalg.norm(ref[:, a] - ref[:, b], axis=1)
        L1 = np.linalg.norm(seq[:, a] - seq[:, b], axis=1)
        rel = np.abs(L1 - L0) / L0
        med[(a, b)] = np.median(rel) * 100
        p95[(a, b)] = np.percentile(rel, 95) * 100
        k = int(np.argmax(rel))
        if best is None or rel[k] * 100 > best[0]:
            best = (rel[k] * 100, (a, b), k, abs(L1[k] - L0[k]) * 100)
    mb = max(med, key=med.get)
    return {"median_max_%": med[mb], "median_max_bone": f"{mb[0]}-{mb[1]}",
            "p95_max_%": max(p95.values()), "p95_max_bone": "%d-%d" % max(p95, key=p95.get),
            "frame_max_%": best[0], "frame_max_bone": f"{best[1][0]}-{best[1][1]}", "frame_max_frame": best[2],
            "frame_max_abs_cm": best[3]}


NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
TAB = os.path.join(ROOT, "data", "output", "tables")
PROC = os.path.join(ROOT, "data", "processed")
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")

_z = np.load(NPZ, allow_pickle=True)
FPS = float(_z["fps"]); DT = 1 / FPS
IMG = _z["image"][..., :2]; VIS = _z["world"][..., 3]; W, H = int(_z["width"]), int(_z["height"])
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
_gc = clear[~air]
THETA = np.median(_gc) + 3 * 1.4826 * np.median(np.abs(_gc - np.median(_gc)))
TIMES = contact_times_from_clearance(clear, air, FPS, THETA)
eval_mask = air.copy()
for _t0, _t1 in TIMES:
    eval_mask |= (t > _t0) & (t < _t1)
ground = ~eval_mask
eval_segs = airborne_segments(eval_mask)
_since = np.full(T, np.inf); _until = np.full(T, np.inf)
for _f in range(T):
    _p = reps[reps.end_f < _f]; _n = reps[reps.start_f > _f]
    if len(_p): _since[_f] = (_f - _p.end_f.max()) / FPS
    if len(_n): _until[_f] = (_n.start_f.min() - _f) / FPS
quiet = prep | ((state == "ground") & (rep_id == 0) & (_since > 0.3) & (_until > 0.3))
APEX = reps.apex_f.values
E4_KW = dict(ref="min_toe", foot_filter=dict(method="savgol", window=7, order=3), filter_mask=ground, floor_safe=True)


def refine(pose):
    return refine_sequence(pose, TIMES, FPS, G, **E4_KW)


pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
rel = lambda s: s - (s[:, 23:24] + s[:, 24:25]) / 2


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
_I2 = np.stack([IMG[..., 0], -IMG[..., 1]], axis=-1); _I2 = _I2 - (_I2[:, 23:24] + _I2[:, 24:25]) / 2


def cons_2d(pose):
    r = rel(pose)
    return np.mean([np.corrcoef(r[:, j, k], _I2[:, j, k])[0, 1] for j in CONS_J for k in range(2)])


_RAW_A = acc(raw)
GRP = {"wrists": [15, 16], "elbows": [13, 14], "knees": [25, 26], "ankles": [27, 28], "head": list(range(11))}
_RAW_Q = {g: np.nanmean(np.linalg.norm(_RAW_A[quiet][:, js], axis=2)) for g, js in GRP.items()}
_RAW_HEAD_Y = np.nanmean(np.abs(_RAW_A[quiet][:, 0:11, 1]))
_RAW_FLEX = knee_flex(raw)
_RAW_CONS = cons_2d(raw)
_REF_TO = np.mean([np.nansum(np.abs(acc(hip2d)[s - 3:s + 4])) * DT for s, e in airborne_segments(air)])
_REF_LD = np.mean([np.nansum(np.abs(acc(hip2d)[e - 2:e + 5])) * DT for s, e in airborne_segments(air)])


def arm_range(pose):
    r = rel(pose)
    return np.mean([np.linalg.norm(np.ptp(r[rr.start_f:rr.end_f + 1, j], axis=0)) for _, rr in reps.iterrows() for j in (15, 16)])


_RAW_ARM = arm_range(raw)


def evaluate(seq, pose):
    """E1–E8 지표 (seq = 최종 시퀀스, pose = 그 시퀀스를 만든 골반 원점 자세)"""
    A = acc(seq)
    out = {f"jitter_{g}_x_raw": np.nanmean(np.linalg.norm(A[quiet][:, js], axis=2)) / _RAW_Q[g] for g, js in GRP.items()}
    out["jitter_wk_abs"] = np.nanmean(np.linalg.norm(A[quiet][:, [15, 16, 25, 26]], axis=2))
    out["head_y_jitter_x_raw"] = np.nanmean(np.abs(A[quiet][:, 0:11, 1])) / _RAW_HEAD_Y
    out["jerk_rms_all"] = np.sqrt(np.nanmean(np.linalg.norm(np.diff(A, axis=0) / DT, axis=2) ** 2))
    jr = np.diff(acc(rel(pose)), axis=0) / DT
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
        "knee_lag_frames": lag_frames(fl, _RAW_FLEX),
        "arm_range_loss_%": (1 - arm_range(pose) / _RAW_ARM) * 100,
        "apex_rise_m": Pn[APEX].mean(),
        "below_floor_%": np.mean(seq[:, :, 1].min(axis=1) < -0.01) * 100,
        "ground_foot_p95_cm": np.percentile(LF[ground], 95) * 100,
        "R_minus_L_toe_cm": (np.median(seq[ground, 32, 1]) - np.median(seq[ground, 31, 1])) * 100,
        "cons_2d": cons_2d(pose), "cons_2d_drop": _RAW_CONS - cons_2d(pose),
    })
    aP = acc(P)
    out["takeoff_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[s - 3:s + 4])) * DT for s, e in airborne_segments(air)]) - _REF_TO)
    out["landing_dv_dist_2d"] = abs(np.mean([np.nansum(np.abs(aP[e - 2:e + 5])) * DT for s, e in airborne_segments(air)]) - _REF_LD)
    b = bone_length_change_stats(seq, raw, POSE_CONNECTIONS)
    out["bone_change_max_%"] = b["median_max_%"]; out["bone_p95_max_%"] = b["p95_max_%"]
    out["bone_frame_max_%"] = b["frame_max_%"]; out["bone_frame_max_bone"] = b["frame_max_bone"]
    out["bone_frame_max_cm"] = b["frame_max_abs_cm"]
    tv = (seq[:, 11] + seq[:, 12]) / 2 - (seq[:, 23] + seq[:, 24]) / 2
    out["trunk_tilt_deg"] = np.median(np.degrees(np.arccos(tv[quiet, 1] / np.linalg.norm(tv[quiet], axis=1))))
    return out
