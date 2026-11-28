"""실험 E (E5): 자세 오류를 부작용 없이 고치기. 기준 = E4 최종(refined_e4).

H15  : 모든 관절 z(깊이)만 SG 평활 → 바닥 평면 수평화 회전 (z 노이즈가 y로 섞이는 것 방지)
H17  : 남은 좌우 발 높이 차이를 2-bone IK(무릎·발목 각도)로 바닥에 접지
H10″ : 팔꿈치·손목의 z만 다시 계산해 위팔·아래팔 길이를 기준 길이로 (x, y 유지)
결합 : 채택한 것만 합쳐 refined_e5 저장, E1–E4 지표와 자세 변화 비교

실행 (프로젝트 루트에서):  python scripts/exp_e_pose_fix.py
출력: data/output/tables/e5_*.csv, data/output/figures/e5_*.png, data/processed/<base>_refined_e5.npy/.csv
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
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, recover_jump_ballistic, airborne_segments, contact_times_from_clearance,
    ground_correct, lowpass_1d, export_unity_csv)
from experiments.experimental_methods import (  # noqa: E402
    estimate_floor_rotation, rotate_sequence, smooth_axis_sg, fix_bone_depth, two_bone_ik_floor)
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
H8 = dict(method="savgol", window=7, order=3)          # E4 채택
APEX = reps.apex_f.values
ref_pel = hip2d - np.median(hip2d[prep])

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
HEAD, ARMS = list(range(0, 11)), list(range(11, 23))
GROUPS = {"head 0-10": HEAD, "shoulders-elbows 11-14": [11, 12, 13, 14], "wrists-hands 15-22": list(range(15, 23)),
          "hips 23-24": [23, 24], "knees 25-26": [25, 26], "ankles-feet 27-32": list(range(27, 33))}
BONES = {"upperarm_L 11-13": (11, 13), "upperarm_R 12-14": (12, 14), "forearm_L 13-15": (13, 15),
         "forearm_R 14-16": (14, 16), "thigh_L 23-25": (23, 25), "thigh_R 24-26": (24, 26),
         "shank_L 25-27": (25, 27), "shank_R 26-28": (26, 28), "shoulders 11-12": (11, 12), "hips 23-24": (23, 24)}


def acc1(y):
    a = np.full_like(y, np.nan, dtype=float)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


ACC_RAW = acc1(raw)
RAW_HEAD_Q = np.nanmean(np.abs(ACC_RAW[quiet][:, HEAD, 1]))
RAW_ARMS_Q = np.nanmean(np.abs(ACC_RAW[quiet][:, ARMS, 1]))
RAW_REL = raw - (raw[:, 23:24] + raw[:, 24:25]) / 2
SQ_2D = np.array([ref_pel[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()])


def blen(s, a, b):
    return np.linalg.norm(s[:, a] - s[:, b], axis=1)


# ---------------------------------------------------------------------
# 파이프라인 (E4 + 선택 요소)
# ---------------------------------------------------------------------
def arm_lengths(s, mode):
    up = {"L": blen(s, 11, 13), "R": blen(s, 12, 14)}; fo = {"L": blen(s, 13, 15), "R": blen(s, 14, 16)}
    if mode == "a":   # 좌우 평균 (전체 프레임 중앙값의 평균) → 양팔 같은 길이
        u = (np.median(up["L"]) + np.median(up["R"])) / 2; f = (np.median(fo["L"]) + np.median(fo["R"])) / 2
        return {"L": (u, f), "R": (u, f)}
    if mode == "b":   # prep 구간 양팔을 합친 중앙값 → 양팔 같은 길이
        u = np.median(np.r_[up["L"][prep], up["R"][prep]]); f = np.median(np.r_[fo["L"][prep], fo["R"][prep]])
        return {"L": (u, f), "R": (u, f)}
    if mode == "c":   # 각 팔의 prep 중앙값 → 좌우 다를 수 있음
        return {k: (np.median(up[k][prep]), np.median(fo[k][prep])) for k in "LR"}
    raise ValueError(mode)


def apply_arm_fix(s, mode):
    L = arm_lengths(s, mode)
    info = {"lengths": L}
    for side, (sh, el, wr, hands) in {"L": (11, 13, 15, (17, 19, 21)), "R": (12, 14, 16, (18, 20, 22))}.items():
        s, i1 = fix_bone_depth(s, sh, el, L[side][0])
        s, i2 = fix_bone_depth(s, el, wr, L[side][1], carry=hands)
        info[side] = (i1, i2)
    return s, info


def build(z_win=None, z_order=2, arm=None, level=False, ref="min_toe", ik=None, ik_cap=None):
    s = np.array(raw, float)
    if z_win:
        s = smooth_axis_sg(s, 2, z_win, z_order)
    arm_info = None
    if arm:
        s, arm_info = apply_arm_fix(s, arm)
    R = np.eye(3)
    if level:   # True/"full": 앞뒤+좌우 수평화, "roll": 좌우만
        R, _ = estimate_floor_rotation(s, quiet, mode="roll" if level == "roll" else "full")
        s = rotate_sequence(s, R)
    tgt, _ = ground_correct(s, ref=ref, foot_filter=H8, filter_mask=ground, floor_safe=True)
    out = recover_jump_ballistic(tgt, None, FPS, G, times=TIMES)[0]
    ik_info = None
    if ik:
        delta = None
        if ik == "smoothed":   # 프레임별 '가장 낮은 점 높이'를 땅 구간별 SG(7,3)로 평활
            delta = {}
            for li, feet in enumerate([(29, 31), (30, 32)]):
                low = out[:, list(feet), 1].min(axis=1)
                delta[li] = lowpass_1d(low, mask=ground, **H8)
        pre_ik = out
        out, ik_info = two_bone_ik_floor(out, ground, delta=delta)
        if ik_cap is not None:   # 무릎 각도 변화가 cap(°)보다 큰 프레임은 IK를 되돌림 (그 프레임은 발이 조금 뜬 채로 둠)
            for li, joints in enumerate([(25, 27, 29, 31), (26, 28, 30, 32)]):
                inf = ik_info[li]
                bad = np.abs(inf["knee_angle_after"] - inf["knee_angle_before"]) > ik_cap
                bad &= ground
                out[np.ix_(bad, list(joints))] = pre_ik[np.ix_(bad, list(joints))]
                inf["reverted"] = bad
                inf["knee_angle_after"] = np.where(bad, inf["knee_angle_before"], inf["knee_angle_after"])
    return out, {"R": R, "arm": arm_info, "ik": ik_info}


# ---------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------
def evaluate(s, ex):
    R = ex["R"]
    A = acc1(s); P = pel(s); Pn = P - np.median(P[prep]); LF = lowfoot(s)
    rel = (s - (s[:, 23:24] + s[:, 24:25]) / 2) @ R          # 골반 기준 상대 위치, 회전 되돌림 (raw 좌표계)
    out = {
        "jitter_head": np.nanmean(np.abs(A[quiet][:, HEAD, 1])) / RAW_HEAD_Q,
        "jitter_arms": np.nanmean(np.abs(A[quiet][:, ARMS, 1])) / RAW_ARMS_Q,
        "ground_pelvis_rmse_m": np.sqrt(np.mean((Pn[ground] - ref_pel[ground]) ** 2)),
        "below_floor_any_joint_%": np.mean(s[:, :, 1].min(axis=1) < -0.01) * 100,
        "below_floor_ground_feet_%": np.mean(s[ground][:, 29:33, 1].min(axis=1) < -0.01) * 100,
        "min_y_cm": s[:, :, 1].min() * 100,
        "squat_depth_err_cm": np.mean(np.array([Pn[r.start_f:r.takeoff_f].min() for _, r in reps.iterrows()]) - SQ_2D) * 100,
        "apex_rise_m": np.mean(Pn[APEX]),
        "air_foot_rmse_m": np.mean([np.sqrt(np.mean((LF[a:b + 1] - clear[a:b + 1]) ** 2)) for a, b in eval_segs]),
        "air_nose_jerk": np.sqrt(np.nanmean((np.diff(acc1(s[:, 0, 1])) / DT)[eval_mask[:-1]] ** 2)),
        "ground_L_toe_cm": np.median(s[ground, 31, 1]) * 100, "ground_R_toe_cm": np.median(s[ground, 32, 1]) * 100,
        "ground_L_heel_cm": np.median(s[ground, 29, 1]) * 100, "ground_R_heel_cm": np.median(s[ground, 30, 1]) * 100,
        "ground_R_foot_low_cm": np.median(s[ground][:, [30, 32], 1].min(axis=1)) * 100,
        "ground_R_foot_low_p90_cm": np.percentile(s[ground][:, [30, 32], 1].min(axis=1), 90) * 100,
        "ground_L_foot_low_p90_cm": np.percentile(s[ground][:, [29, 31], 1].min(axis=1), 90) * 100,
        "ground_L_foot_low_cm": np.median(s[ground][:, [29, 31], 1].min(axis=1)) * 100,
        "wrist_dist_cm": np.median(blen(s, 15, 16)) * 100,
        "wrist_dist_prep_cm": np.median(blen(s, 15, 16)[prep]) * 100,
    }
    # 독립 검증: 가만히 서 있을 때 몸통(골반 중점→어깨 중점)은 중력 방향(+y)에 가까워야 함
    tv = (s[:, 11] + s[:, 12]) / 2 - (s[:, 23] + s[:, 24]) / 2
    tq = tv[quiet]
    out["trunk_tilt_deg_quiet"] = np.median(np.degrees(np.arccos(tq[:, 1] / np.linalg.norm(tq, axis=1))))
    out["trunk_tilt_fwd_deg_quiet"] = np.median(np.degrees(np.arctan2(tq[:, 2], tq[:, 1])))
    out["trunk_tilt_side_deg_quiet"] = np.median(np.degrees(np.arctan2(tq[:, 0], tq[:, 1])))
    out["R_minus_L_toe_cm"] = out["ground_R_toe_cm"] - out["ground_L_toe_cm"]
    out["R_minus_L_lowest_cm"] = out["ground_R_foot_low_cm"] - out["ground_L_foot_low_cm"]
    for bn, (a, b) in BONES.items():
        L0, L1 = blen(raw, a, b), blen(s, a, b)
        out[f"bone_change_%|{bn}"] = np.median(np.abs(L1 - L0) / L0) * 100
        out[f"bone_cv_%|{bn}"] = L1.std() / L1.mean() * 100
    out["bone_change_%_max"] = max(out[f"bone_change_%|{bn}"] for bn in BONES)
    for g, js in GROUPS.items():
        out[f"pose_change_cm|{g}"] = np.mean(np.linalg.norm(rel[:, js] - RAW_REL[:, js], axis=2)) * 100
    # 실제 깊이 움직임 유지: rep마다 무릎 z(골반 기준) 변화 폭, raw 대비 비율
    kz = rel[:, [25, 26], 2].mean(axis=1); kz0 = RAW_REL[:, [25, 26], 2].mean(axis=1)
    out["knee_z_excursion_kept_%"] = np.mean([np.ptp(kz[r.start_f:r.end_f + 1]) / np.ptp(kz0[r.start_f:r.end_f + 1])
                                              for _, r in reps.iterrows()]) * 100
    return out


rows = []


def run(name, group, **kw):
    s, ex = build(**kw)
    r = evaluate(s, ex); r.update({"config": name, "group": group}); r.update({f"param_{k}": v for k, v in kw.items()})
    rows.append(r)
    return s, ex, r


E4_seq, _, E4 = run("E4 final (base)", "base")
_, _, _ = run("E4 + leveling (E4 H9-5)", "base", level=True)

# =====================================================================
# H15: z 평활 → 수평화
# =====================================================================
for order, wins in [(2, [5, 7, 9, 11, 15, 21, 31]), (3, [7, 11, 15, 21, 31])]:
    for w in wins:
        run(f"H15 z-SG o{order} w{w} + leveling", "H15", z_win=w, z_order=order, level=True)
# 선택 규칙 (결과 보기 전에 정함): 머리 ≤ 2.08, R−L 발끝 ≤ 1.0 cm, 최고점 변화 ≤ 1 cm, 공중 발 RMSE ≤ E4+0.002,
#   스쿼트 깊이 오차 변화 ≤ 1 cm, 무릎 z 변화폭 유지 ≥ 90% → 만족하는 것 중 머리 배율 최저
h15 = pd.DataFrame([r for r in rows if r["group"] == "H15"]).rename(columns={"knee_z_excursion_kept_%": "knee_z_kept_pct"})
ok = h15[(h15.jitter_head <= 2.08) & (h15.R_minus_L_toe_cm.abs() <= 1.0) &
         ((h15.apex_rise_m - E4["apex_rise_m"]).abs() <= 0.01) & (h15.air_foot_rmse_m <= E4["air_foot_rmse_m"] + 0.002) &
         ((h15.squat_depth_err_cm - E4["squat_depth_err_cm"]).abs() <= 1.0) & (h15.knee_z_kept_pct >= 90)]
H15_OK = len(ok) > 0
h15_pick = (ok if H15_OK else h15).sort_values("jitter_head").iloc[0]
ZW, ZO = int(h15_pick.param_z_win), int(h15_pick.param_z_order)
# 수평화 뒤 바닥 기준 변형: 발 관절 4개 최솟값
run(f"H15 z-SG o{ZO} w{ZW} + leveling + ref=min of 4 foot joints", "H15-ref", z_win=ZW, z_order=ZO, level=True, ref="min_foot4")

# =====================================================================
# H17: 2-bone IK 접지
# =====================================================================
IK_RUNS = [("E4", {}, "per-frame", None), ("E4", {}, "smoothed", None), ("E4", {}, "per-frame", 5.0),
           (f"H15(o{ZO} w{ZW})", dict(z_win=ZW, z_order=ZO, level=True), "per-frame", None),
           (f"H15(o{ZO} w{ZW})", dict(z_win=ZW, z_order=ZO, level=True), "smoothed", None),
           (f"H15(o{ZO} w{ZW})", dict(z_win=ZW, z_order=ZO, level=True), "per-frame", 5.0),
           (f"H15(o{ZO} w{ZW}) ref=min4", dict(z_win=ZW, z_order=ZO, level=True, ref="min_foot4"), "per-frame", None),
           (f"H15(o{ZO} w{ZW}) ref=min4", dict(z_win=ZW, z_order=ZO, level=True, ref="min_foot4"), "per-frame", 5.0)]
for base_name, base_kw, ik, cap in IK_RUNS:
    nm = f"{base_name} + IK ({ik}{', cap 5°' if cap else ''})"
    s, ex, r = run(nm, "H17", ik=ik, ik_cap=cap, **base_kw)
    for li, side in [(0, "L"), (1, "R")]:
        inf = ex["ik"][li]
        m = ground
        dang = np.abs(inf["knee_angle_after"][m] - inf["knee_angle_before"][m])
        r[f"ik_unreachable_%_{side}"] = inf["unreachable"][m].mean() * 100
        r[f"ik_knee_change_deg_median_{side}"] = np.nanmedian(dang)
        r[f"ik_knee_change_deg_p95_{side}"] = np.nanpercentile(dang, 95)
        r[f"ik_knee_change_deg_max_{side}"] = np.nanmax(dang)
        r[f"ik_knee_change_gt5deg_%_{side}"] = np.mean(dang > 5) * 100
        r[f"ik_reverted_%_{side}"] = inf.get("reverted", np.zeros(T, bool))[m].mean() * 100
        r[f"ik_knee_angle_before_median_{side}"] = np.nanmedian(inf["knee_angle_before"][m])

# =====================================================================
# H15′ (E5 중 추가): 몸통 수직 검증에서 '앞뒤' 수평화가 서 있는 몸을 15° 앞으로 기울게 함 → 좌우(roll)만 수평화
# =====================================================================
ROLL_RUNS = [("roll-only leveling", dict(level="roll")),
             ("roll-only leveling + ref=min4", dict(level="roll", ref="min_foot4")),
             ("roll-only leveling + IK (per-frame)", dict(level="roll", ik="per-frame")),
             ("roll-only leveling + IK (per-frame, cap 5°)", dict(level="roll", ik="per-frame", ik_cap=5.0)),
             ("roll-only leveling + ref=min4 + IK (per-frame, cap 5°)", dict(level="roll", ref="min_foot4", ik="per-frame", ik_cap=5.0)),
             ("roll-only z-SG w21 leveling + ref=min4 + IK (cap 5°)", dict(z_win=ZW, z_order=ZO, level="roll", ref="min_foot4", ik="per-frame", ik_cap=5.0))]
for nm, kw in ROLL_RUNS:
    s, ex, r = run(nm, "H15-roll", **kw)
    if ex["ik"]:
        for li, side in [(0, "L"), (1, "R")]:
            inf = ex["ik"][li]
            dang = np.abs(inf["knee_angle_after"][ground] - inf["knee_angle_before"][ground])
            r[f"ik_knee_change_deg_max_{side}"] = np.nanmax(dang)
            r[f"ik_reverted_%_{side}"] = inf.get("reverted", np.zeros(T, bool))[ground].mean() * 100
            r[f"ik_unreachable_%_{side}"] = inf["unreachable"][ground].mean() * 100

# =====================================================================
# H10″: 팔 깊이 재계산
# =====================================================================
arm_extra = {}
for mode in ["a", "b", "c"]:
    s, ex, r = run(f"E4 + arm depth ({mode})", "H10", arm=mode)
    L = ex["arm"]["lengths"]
    r["ref_upper_L_m"], r["ref_upper_R_m"] = L["L"][0], L["R"][0]
    r["ref_fore_L_m"], r["ref_fore_R_m"] = L["L"][1], L["R"][1]
    for side in "LR":
        i1, i2 = ex["arm"][side]
        r[f"unreachable_upper_%_{side}"] = i1["unreachable"].mean() * 100
        r[f"unreachable_fore_%_{side}"] = i2["unreachable"].mean() * 100
        sg = i1["sign"]; dz = np.abs(s[:, 13 if side == "L" else 14, 2] - s[:, 11 if side == "L" else 12, 2])
        flips = np.flatnonzero(sg[1:] != sg[:-1])
        r[f"sign_flips_upper_{side}"] = len(flips)
        r[f"sign_flips_upper_robust_{side}"] = int(np.sum((dz[flips] > 0.02) & (dz[flips + 1] > 0.02)))
        r[f"elbow_in_front_%_{side}"] = np.mean(sg < 0) * 100     # z 작을수록 카메라 쪽
    # 2D 투영 방향: world (x, −y) 위팔 방향 vs 2D 이미지 (u, v) 방향 각도 차 (전후 비교)
    for side, (a, b) in {"L": (11, 13), "R": (12, 14)}.items():
        def ang(v):
            return np.degrees(np.arctan2(v[:, 1], v[:, 0]))
        w0 = np.c_[raw[:, b, 0] - raw[:, a, 0], -(raw[:, b, 1] - raw[:, a, 1])]
        w1 = np.c_[s[:, b, 0] - s[:, a, 0], -(s[:, b, 1] - s[:, a, 1])]
        i2d = IMG[:, b] - IMG[:, a]
        d0 = (ang(w0) - ang(i2d) + 180) % 360 - 180; d1 = (ang(w1) - ang(i2d) + 180) % 360 - 180
        r[f"dir2d_angle_diff_deg_before_{side}"] = np.median(np.abs(d0))
        r[f"dir2d_angle_diff_deg_after_{side}"] = np.median(np.abs(d1))
arm_df = pd.DataFrame([r for r in rows if r["group"] == "H10"])

# 팔 보정의 전제 확인: world x, y가 2D 이미지와 일치하는가 (prep: 팔이 움직이지 않는 구간)
arm_premise = {}
for side, (a, b) in {"L": (11, 13), "R": (12, 14)}.items():
    xy = np.linalg.norm(raw[:, b, :2] - raw[:, a, :2], axis=1); px = np.linalg.norm(IMG[:, b] - IMG[:, a], axis=1)
    sh_px = np.linalg.norm(IMG[:, 11] - IMG[:, 12], axis=1); sh_xy = np.linalg.norm(raw[:, 11, :2] - raw[:, 12, :2], axis=1)
    arm_premise[side] = {"prep 2D upper arm [px]": np.median(px[prep]), "prep world-xy upper arm [m]": np.median(xy[prep]),
                         "prep world-xy / 2D [m per 100 px]": np.median(xy[prep] / px[prep]) * 100,
                         "prep shoulder-width world-xy / 2D [m per 100 px]": np.median(sh_xy[prep] / sh_px[prep]) * 100}
arm_premise = pd.DataFrame(arm_premise)
arm_premise.to_csv(os.path.join(TAB, "e5_arm_premise.csv"))

# =====================================================================
# 결합: 채택 = 좌우(roll)만 수평화 + E4 파이프라인.
#   미채택: 앞뒤까지 수평화(z-SG 포함) — 서 있는 몸통이 15.6° 앞으로 기욺(독립 검증 실패)
#           IK — roll 후 남은 2.4 cm는 무릎 5° 이내로 못 메움(오른 다리 82% 되돌림), 제한 없으면 최대 43°
#           팔 깊이 — 전제(world x,y가 2D와 일치) 불성립
# (근거는 EXPERIMENTS.md E5)
# =====================================================================
FULL_KW = dict(z_win=ZW, z_order=ZO, level=True, ref="min_foot4", ik="per-frame", ik_cap=5.0)   # 처음 결합안 (미채택)
_, _, FULL = run("full leveling + z-SG + min4 + IK cap5 (not adopted)", "final-candidate", **FULL_KW)
E5_KW = dict(level="roll")
E5_seq, E5_ex, E5 = run("E5 final", "final", **E5_KW)
os.makedirs(PROC, exist_ok=True)
np.save(os.path.join(PROC, f"{NAME}_refined_e5.npy"), E5_seq)
export_unity_csv(E5_seq, os.path.join(PROC, f"{NAME}_refined_e5.csv"))

df = pd.DataFrame(rows)
df.to_csv(os.path.join(TAB, "e5_all_configs.csv"), index=False)

# E1–E4 지표 비교표 (방향: + 클수록 좋음 / − 작을수록 좋음 / 0 0에 가까울수록 좋음)
CMP = [("jitter_head", "−", "quiet head jitter (× raw)"), ("jitter_arms", "−", "quiet arm jitter (× raw)"),
       ("ground_pelvis_rmse_m", "−", "ground pelvis RMSE vs 2D [m]"), ("below_floor_any_joint_%", "−", "frames with joint < −1 cm [%]"),
       ("min_y_cm", "0", "lowest y [cm]"), ("squat_depth_err_cm", "0", "squat depth error vs 2D [cm]"),
       ("apex_rise_m", "2D", "apex pelvis rise [m] (2D 0.466)"), ("air_foot_rmse_m", "−", "airborne foot RMSE vs 2D [m]"),
       ("air_nose_jerk", "−", "airborne nose jerk [m/s³]"), ("R_minus_L_toe_cm", "0", "R−L toe on ground [cm]"),
       ("ground_R_foot_low_p90_cm", "0", "R foot float p90 [cm]"), ("bone_change_%_max", "0", "max bone change vs raw [%]"),
       ("wrist_dist_cm", "−", "wrist distance [cm]"), ("trunk_tilt_deg_quiet", "0", "trunk tilt from vertical, standing [deg]")]
def verdict(a, b, d):
    if d == "−":
        return "better" if b < a - 1e-6 else ("same" if abs(b - a) <= 1e-6 else "WORSE")
    if d == "0":
        return "better" if abs(b) < abs(a) - 1e-6 else ("same" if abs(abs(b) - abs(a)) <= 1e-6 else "WORSE")
    return "better" if abs(b - 0.466) < abs(a - 0.466) else "WORSE"


cmp_rows = []
for k, d, label in CMP:
    a, b, c = E4[k], E5[k], FULL[k]
    cmp_rows.append({"metric": label, "E4 final": round(a, 4), "E5 final (roll leveling)": round(b, 4), "change": round(b - a, 4),
                     "verdict E5": verdict(a, b, d),
                     "(not adopted) full leveling+zSG+IK": round(c, 4), "verdict full": verdict(a, c, d)})
cmp_df = pd.DataFrame(cmp_rows)
cmp_df.to_csv(os.path.join(TAB, "e5_final_vs_e4.csv"), index=False)

# 자세 변화: 골반 기준 상대 위치 (회전 되돌림) raw 대비 평균 이동 [cm]
pose = pd.DataFrame({nm: {g: r[f"pose_change_cm|{g}"] for g in GROUPS} for nm, r in
                     [("E4 final", E4), ("E5 final (roll leveling)", E5),
                      ("(not adopted) full leveling+zSG+IK", FULL),
                      ("(not adopted) arm depth (a)", df[df.config == "E4 + arm depth (a)"].iloc[0].to_dict())]})
pose.to_csv(os.path.join(TAB, "e5_pose_change_vs_raw.csv"))

# x, y 불변 검증 (팔 보정은 z만 바꿈): E4 + arm(a) vs E4
s_arm, _ = build(arm="a")
xy_change = float(np.abs(s_arm[:, :, :2] - E4_seq[:, :, :2]).max())

# ---------------------------------------------------------------------
# 그림
# ---------------------------------------------------------------------
h15p = df[df.group == "H15"].copy()
fig, ax = plt.subplots(1, 4, figsize=(20, 4.6))
for o, c in [(2, "C0"), (3, "C2")]:
    d = h15p[h15p.param_z_order == o].sort_values("param_z_win")
    for a_, m in zip(ax, ["jitter_head", "R_minus_L_toe_cm", "bone_change_%_max", "trunk_tilt_deg_quiet"]):
        a_.plot(d.param_z_win, d[m], "o-", color=c, label=f"z-SG order {o} + full leveling")
lev = df[df.config == "E4 + leveling (E4 H9-5)"].iloc[0]
roll = df[df.config == "roll-only leveling"].iloc[0]
for a_, m, ttl, ref in zip(ax, ["jitter_head", "R_minus_L_toe_cm", "bone_change_%_max", "trunk_tilt_deg_quiet"],
                           ["(a) quiet head jitter (× raw)", "(b) R−L toe height [cm]", "(c) max bone change [%]",
                            "(d) standing trunk tilt from vertical [deg]"],
                           [None, 1.0, None, None]):
    a_.axhline(E4[m], color="k", ls=":", lw=1.2, label="E4 final")
    a_.axhline(lev[m], color="C3", ls="--", lw=1.2, label="E4 + full leveling (no z-SG)")
    a_.axhline(roll[m], color="C4", ls="-.", lw=1.5, label="E4 + roll-only leveling (E5 final)")
    if ref is not None:
        a_.axhline(ref, color="r", lw=0.8, alpha=0.5)
    a_.set_xlabel("z-SG window [frames]"); a_.set_title(ttl, fontsize=10); a_.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.suptitle(f"E5-H15: z-smoothing fixes the jitter of full leveling, but full leveling tilts the standing trunk 15°; "
             f"roll-only leveling does not", fontsize=11)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e5_h15_zsmooth_grid.png"), dpi=105); plt.close(fig)

# IK: 오른 무릎 각도 변화 (프레임별)
fig, ax = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
for nm, kw, c in [("E4 + IK (no cap)", dict(ik="per-frame"), "C3"),
                  ("full leveling (z-SG) min4 + IK (cap 5°)", FULL_KW, "C1"),
                  ("roll leveling + IK (cap 5°)", dict(level="roll", ik="per-frame", ik_cap=5.0), "C0")]:
    s_ik, ex = build(**kw)
    inf = ex["ik"][1]
    ax[0].plot(t, inf["knee_angle_after"] - inf["knee_angle_before"], color=c, lw=1, label=nm)
    rf = np.where(ground, s_ik[:, [30, 32], 1].min(axis=1), np.nan)      # 최종 시퀀스의 오른발 가장 낮은 점 (되돌린 프레임 포함)
    ax[1].plot(t, rf * 100, color=c, lw=1, label=nm)
ax[0].axhspan(-5, 5, color="g", alpha=0.1); ax[0].set_ylabel("R knee angle change [deg]"); ax[0].legend(fontsize=8)
ax[0].set_title("(a) right knee angle change by IK (green band = ±5°)")
ax[1].set_ylabel("R foot lowest point after IK [cm]"); ax[1].set_xlabel("time [s]"); ax[1].set_ylim(-2, 8)
ax[1].set_title("(b) right foot height after IK (ground frames)")
for a_ in ax:
    for s0, e0 in eval_segs:
        a_.axvspan(t[s0], t[e0], color="#9ecae1", alpha=0.4, lw=0)
    a_.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e5_h17_ik.png"), dpi=105); plt.close(fig)

# 팔: 위팔 길이 + 손목 거리
fig, ax = plt.subplots(2, 1, figsize=(14, 6.5), sharex=True)
ax[0].plot(t, blen(E4_seq, 11, 13), "C0", lw=1.5, label="L upper arm (E4 = raw)")
ax[0].plot(t, blen(E4_seq, 12, 14), "C1", lw=1.5, label="R upper arm (E4 = raw)")
ax[1].plot(t, blen(E4_seq, 15, 16) * 100, "k", lw=1.5, label="E4 (= raw)")
for mode, ls in [("a", "--"), ("c", ":")]:
    s_m, _ = build(arm=mode)
    ax[0].plot(t, blen(s_m, 11, 13), "C0", ls=ls, lw=1.2, label=f"L after arm depth ({mode})")
    ax[0].plot(t, blen(s_m, 12, 14), "C1", ls=ls, lw=1.2, label=f"R after arm depth ({mode})")
    ax[1].plot(t, blen(s_m, 15, 16) * 100, ls=ls, lw=1.2, label=f"arm depth ({mode})")
ax[0].set_ylabel("upper arm [m]"); ax[0].legend(fontsize=7, ncol=3); ax[0].set_title("(a) upper-arm length")
ax[1].set_ylabel("wrist distance [cm]"); ax[1].set_xlabel("time [s]"); ax[1].legend(fontsize=8)
ax[1].set_title("(b) distance between wrists (hands clasped → should stay small)")
for a_ in ax:
    for s0, e0 in eval_segs:
        a_.axvspan(t[s0], t[e0], color="#9ecae1", alpha=0.4, lw=0)
    a_.grid(alpha=0.3)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e5_h10_arm_depth.png"), dpi=105); plt.close(fig)

# 최종: 서 있을 때 발 (E4 vs E5), 앞·옆
f_q = int(np.flatnonzero(prep)[len(np.flatnonzero(prep)) // 2])
fig, ax = plt.subplots(1, 2, figsize=(16, 6))
FULL_seq, _ = build(**FULL_KW)
for k, (seq, col, nm) in enumerate([(E4_seq, "C7", "E4 final"), (E5_seq, "C0", "E5 final (roll)"),
                                     (FULL_seq, "C3", "full leveling (rejected)")]):
    for v, (i0, vn) in enumerate([(0, "front x–y"), (2, "side z–y")]):
        a_ = ax[v]; p = seq[f_q].copy(); p[:, i0] += (k - 1) * 0.6
        for j1, j2 in POSE_CONNECTIONS:
            a_.plot([p[j1, i0], p[j2, i0]], [p[j1, 1], p[j2, 1]], color=col, lw=2.2)
        a_.scatter(p[[29, 31], i0], p[[29, 31], 1], s=30, color=col, marker="o", zorder=3)
        a_.scatter(p[[30, 32], i0], p[[30, 32], 1], s=45, color=col, marker="^", zorder=3)
        a_.text(p[:, i0].mean(), 2.0, nm, ha="center", fontsize=10, color=col, weight="bold")
        a_.axhline(0, color="k", lw=1); a_.set_aspect("equal"); a_.grid(alpha=0.3); a_.set_ylim(-0.1, 2.1)
        a_.set_xlim(-1.1, 1.1); a_.set_title(f"standing f={f_q} ({vn}); ● L heel/toe, ▲ R heel/toe", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "e5_final_feet.png"), dpi=105); plt.close(fig)

pd.set_option("display.width", 260); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 50)
core = ["config", "jitter_head", "jitter_arms", "R_minus_L_toe_cm", "R_minus_L_lowest_cm", "below_floor_ground_feet_%",
        "below_floor_any_joint_%", "min_y_cm", "apex_rise_m", "air_foot_rmse_m", "squat_depth_err_cm", "ground_pelvis_rmse_m",
        "bone_change_%_max", "knee_z_excursion_kept_%", "air_nose_jerk", "wrist_dist_cm"]
print(f"H15 rule met: {H15_OK}; picked z-SG o{ZO} w{ZW}")
print(df[core].round(3).to_string(index=False))
print("\n[H17]\n", df[df.group == "H17"][["config"] + [c for c in df.columns if c.startswith("ik_")] +
                                       ["R_minus_L_lowest_cm", "ground_R_foot_low_cm", "ground_L_foot_low_cm", "jitter_head", "bone_change_%_max"]].round(3).T.to_string())
print("\n[H10]\n", arm_df[["config"] + [c for c in arm_df.columns if c.startswith(("ref_", "unreachable", "sign_flips", "elbow_in", "dir2d"))] +
                         ["bone_cv_%|upperarm_L 11-13", "bone_cv_%|upperarm_R 12-14", "bone_cv_%|forearm_L 13-15", "bone_cv_%|forearm_R 14-16",
                          "wrist_dist_cm", "wrist_dist_prep_cm", "jitter_arms", "pose_change_cm|shoulders-elbows 11-14",
                          "pose_change_cm|wrists-hands 15-22"]].round(3).T.to_string())
print("\nE4 bone CV:", {k: round(E4[k], 2) for k in E4 if k.startswith("bone_cv")}, " E4 wrist dist", round(E4["wrist_dist_cm"], 2))
print("xy change by arm fix (max abs, m):", xy_change)
print("\n[arm premise]\n", arm_premise.round(3).to_string())
print("\n[E5 vs E4]\n", cmp_df.to_string(index=False))
rr = df[df.group.isin(["base", "H15-roll", "final"])]
print("\n[roll-only]\n", rr[["config", "jitter_head", "jitter_arms", "R_minus_L_toe_cm", "ground_R_foot_low_p90_cm",
                            "below_floor_any_joint_%", "min_y_cm", "apex_rise_m", "air_foot_rmse_m", "squat_depth_err_cm",
                            "ground_pelvis_rmse_m", "bone_change_%_max", "trunk_tilt_deg_quiet", "trunk_tilt_fwd_deg_quiet",
                            "trunk_tilt_side_deg_quiet", "air_nose_jerk"] +
                           [c for c in rr.columns if c.startswith(("ik_knee_change_deg_max", "ik_reverted", "ik_unreachable"))]].round(3).T.to_string())
print("\n[trunk tilt, standing]\n", df[["config", "trunk_tilt_deg_quiet", "trunk_tilt_fwd_deg_quiet", "trunk_tilt_side_deg_quiet"]]
      .drop_duplicates("config").round(2).to_string(index=False))
print("\n[pose change vs raw, cm]\n", pose.round(2).to_string())
print("\nE5 extra:", {k: round(E5[k], 3) for k in ["ground_R_foot_low_p90_cm", "ground_L_foot_low_p90_cm", "R_minus_L_lowest_cm",
                                                   "knee_z_excursion_kept_%", "below_floor_ground_feet_%"]})
print("E5 bone change:", {k.split("|")[1]: round(E5[k], 2) for k in E5 if k.startswith("bone_change_%|")})
print("E5 bone CV:", {k.split("|")[1]: round(E5[k], 2) for k in E5 if k.startswith("bone_cv_%|")})
print("E5 rotation R:", np.round(E5_ex["R"], 4).tolist(), " roll angle deg:",
      round(float(np.degrees(np.arctan2(E5_ex["R"][1, 0], E5_ex["R"][0, 0]))), 2))
