import os
import json
import numpy as np
import pandas as pd
from glob import glob
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
from utils.viser_test import PoseViser

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
OUT_DIR = os.path.join(ROOT, "data", "processed")

os.makedirs(OUT_DIR, exist_ok=True)


def load_video_fps(base, default=30.0):
    """[채택, E0 (H6), 고정값 60 fps 대신 영상의 실제 fps(29.97) 사용]
    원본 영상의 실제 fps: <base>_meta.json → npz의 fps 키 → default 순으로 찾는다."""
    meta_path = os.path.join(RAW_KEYPOINTS_DIR, f"{base}_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            return float(json.load(f)["fps"])
    npz = np.load(os.path.join(RAW_KEYPOINTS_DIR, f"{base}.npz"), allow_pickle=True)
    if "fps" in npz.files:
        return float(npz["fps"])
    print(f"⚠ fps not found for {base}, using default {default}")
    return default


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

# =====================================================================
# 여기부터 최종 파이프라인 함수 (위 load_raw_keypoints, create_height_corrected_target,
# 아래 export_unity_csv, main은 제공 코드). 기각된 방법은 experiments/experimental_methods.py.
#
# 최종 파이프라인 (scripts/final_build.py):
#   raw → fix_arm_depth(mode='c', E9) → smooth_pose_masked(Butterworth 6 Hz, k5 r5, E8)
#       → refine_sequence(바닥 보정 + foot_y SG + 탄도 포물선 점프 복원, E4)
#
# 점프 복원 (E2). 제공 함수 create_height_corrected_target의 결과(target)에
# airborne 구간에만 수직 오프셋을 더한다. 땅 프레임은 바꾸지 않는다.
# =====================================================================
def airborne_segments(airborne):
    """[채택, E2, 공중 구간 분할 보조 함수 (최종 파이프라인에서 사용)]
    bool (T,) → [(s, e), ...]  s = 첫 airborne 프레임, e = 마지막 airborne 프레임"""
    m = np.concatenate([[False], np.asarray(airborne, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _pelvis_y(seq):
    return (seq[:, 23, 1] + seq[:, 24, 1]) / 2


def recover_jump_ballistic(target_seq, airborne, fps, g, anchor="pelvis", times=None, anchor_pelvis=None):
    """[채택, E2·E3 (H7, H11, H12), 골반 탄도 포물선. 공중 발 RMSE 0.293 → 0.020 m]
    (b) 이륙·착지 프레임과 체공시간만으로 만든 탄도 포물선 (2D를 프레임마다 쓰지 않음).

    체공시간 T = (airborne 프레임 수) / fps, 이륙 순간 t0 = (s − 0.5)/fps, 착지 순간 t1 = t0 + T.
    포물선 p(t) = (g/2)(t − t0)(t1 − t)  → 양 끝 0, 최고점 g·T²/8 (자유낙하).
    anchor="pelvis" (기본): 공중에서 포물선을 그리는 것은 질량중심(≈골반)이므로
        골반 목표 궤적 = [이륙 직전 target 골반 → 착지 직후 target 골반 직선] + p(t),  offset = 목표 − target 골반.
        다리를 접으면(target 골반이 낮아지면) 발이 그만큼 더 올라간다.
    anchor="feet": offset = p(t) 를 전신에 그대로 더함 (target에서 가장 낮은 발 = 0 이므로 포물선이 발에 걸림, 비교용).
    경계 처리: 골반 목표 궤적의 양 끝을 이륙 직전/착지 직후 땅 프레임의 target 골반에 맞추고 p(t0)=p(t1)=0
        → 위치가 이어진다. 속도는 강제로 맞추지 않는다(이륙 속도 = 직선 기울기 + g·T/2 가 물리적으로 정해짐).
    times         : None 이면 airborne 라벨에서 t0 = (s−0.5)/fps, t1 = (e+0.5)/fps (E2 방식).
                    [(t0, t1), ...] (초, 소수 프레임 가능)을 주면 그 시각을 그대로 쓴다 (E3).
                    t0 < k/fps < t1 인 프레임 k에만 offset을 더한다(라벨이 ground인 프레임도 포함될 수 있음).
    anchor_pelvis : (T,) 시작점·끝점 골반 높이를 읽을 신호 (target 골반 좌표계). None 이면 target 골반 (E2 방식).
    반환: (복원된 시퀀스, offset (T,))
    """
    seq = target_seq.copy()
    T = len(seq)
    pel = _pelvis_y(seq)
    ap = pel if anchor_pelvis is None else np.asarray(anchor_pelvis, float)
    if times is None:
        times = [((s - 0.5) / fps, (e + 0.5) / fps) for s, e in airborne_segments(airborne)]
    offset = np.zeros(T)
    eps = 1e-9
    for t0, t1 in times:
        k_first = int(np.ceil(t0 * fps + eps))
        k_last = min(T - 1, int(np.floor(t1 * fps - eps)))
        if k_last < k_first:
            continue
        idx = np.arange(k_first, k_last + 1)
        tk = idx / fps
        p = 0.5 * g * (tk - t0) * (t1 - tk)
        if anchor == "feet":
            offset[idx] = p
        else:
            P0 = ap[k_first - 1] if k_first > 0 else ap[k_first]
            P1 = ap[k_last + 1] if k_last + 1 < T else P0
            line = P0 + (P1 - P0) * (tk - t0) / (t1 - t0)
            offset[idx] = line + p - pel[idx]
    seq[:, :, 1] += offset[:, None]
    return seq, offset


# =====================================================================
# E3: 이륙·착지 시각 (2D 발 높이 임계값 통과, 프레임 사이 선형 보간)
# E4: 바닥값 저역통과 / 전체 파이프라인 (바닥 평면 수평화·오른발 편향 보정은 기각 → experimental_methods.py)
# =====================================================================
def contact_times_from_clearance(clearance, airborne, fps, thr):
    """[채택, E3 (H11), 이륙·착지 시각 = 2D 발 높이가 θ(0.69 cm)를 지나는 시점, 프레임 사이 보간]
    2D 가장 낮은 발 높이 clearance(T,)가 thr를 지나는 시각 [(t0, t1), ...] (초).
    airborne 구간마다 정점에서 거꾸로/앞으로 가며 처음 thr 이하가 되는 두 프레임 사이를 선형 보간."""
    c = np.asarray(clearance, float)
    out = []
    for s, e in airborne_segments(airborne):
        apex = s + int(np.argmax(c[s:e + 1]))
        k = apex
        while k > 0 and c[k] > thr:
            k -= 1
        f0 = k + (thr - c[k]) / (c[k + 1] - c[k])
        k = apex
        while k < len(c) - 1 and c[k] > thr:
            k += 1
        f1 = (k - 1) + (c[k - 1] - thr) / (c[k - 1] - c[k])
        out.append((f0 / fps, f1 / fps))
    return out


FOOT_JOINTS = (29, 30, 31, 32)   # L heel, R heel, L toe, R toe


def ground_reference(raw_seq, ref="min_toe"):
    """[채택, E4 (H8), 최종은 ref='min_toe'(제공 함수와 같음). 나머지 기준은 E4·E5 비교용]
    프레임별 바닥값 foot_y (T,).  min_toe: 두 발끝 최솟값(제공 함수와 같음) / mean_toe: 두 발끝 평균 /
    median_foot4: 발 관절 4개(29–32) 중앙값"""
    y = np.asarray(raw_seq)[:, :, 1]
    if ref == "min_toe":
        return np.minimum(y[:, 31], y[:, 32])
    if ref == "mean_toe":
        return (y[:, 31] + y[:, 32]) / 2
    if ref == "median_foot4":
        return np.median(y[:, list(FOOT_JOINTS)], axis=1)
    if ref == "min_foot4":          # E5: 발 관절 4개 중 가장 낮은 점 (어떤 발 관절도 바닥 아래로 안 감)
        return y[:, list(FOOT_JOINTS)].min(axis=1)
    raise ValueError(ref)


def lowpass_1d(x, method="savgol", window=9, order=2, mask=None):
    """[채택, E4 (H8), foot_y에 SG 3차 7프레임을 땅 구간별로 적용 (정지 머리 jitter ×2.08 → ×1.64)]
    1차원 신호 저역통과.  method: 'ma' (중심 이동평균) / 'savgol' (Savitzky–Golay, order차 다항식)
    mask(T,) bool 을 주면 True인 연속 구간마다 따로 필터(구간 밖 값이 섞이지 않음), 구간 밖은 원래 값 유지."""
    from scipy.signal import savgol_filter
    x = np.asarray(x, float)

    def _f(v):
        w = min(window, len(v) if len(v) % 2 == 1 else len(v) - 1)
        if w < 3:
            return v.copy()
        if method == "ma":
            return pd.Series(v).rolling(w, center=True, min_periods=1).mean().values
        if w <= order:
            return v.copy()
        return savgol_filter(v, w, order, mode="interp")

    if mask is None:
        return _f(x)
    out = x.copy()
    for s, e in airborne_segments(mask):       # True 구간 (이름과 달리 임의 mask 구간 분할에 사용)
        out[s:e + 1] = _f(x[s:e + 1])
    return out


def ground_correct(raw_seq, ref="min_toe", foot_filter=None, filter_mask=None, clamp=False, floor_safe=False):
    """[채택, E4 (H8), 바닥 보정 + foot_y 필터 + floor-safe]
    확장 바닥 보정: seq_y −= foot_y(필터 적용 가능).  제공 함수와 같게 하려면 ref='min_toe', foot_filter=None, clamp=True.
    foot_filter: None 또는 dict(method='savgol'|'ma', window=…, order=…)  — 관절은 건드리지 않고 foot_y에만 적용
    floor_safe : True면 foot_y = min(필터값, 원래값) → 기준 발이 바닥(0) 아래로 내려가지 않음 (E4)
    반환: (seq, foot_y_used)"""
    seq = np.array(raw_seq, copy=True)
    fy0 = ground_reference(seq, ref)
    fy = fy0
    if foot_filter:
        fy = lowpass_1d(fy0, mask=filter_mask, **foot_filter)
        if floor_safe:
            fy = np.minimum(fy, fy0)
    seq[:, :, 1] -= fy[:, None]
    if clamp:
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq, fy


def refine_sequence(raw_seq, jump_times, fps, g=8.156, floor_R=None, ref="min_toe",
                    foot_filter=None, filter_mask=None, floor_safe=False, right_bias=None, right_joints=(30, 32)):
    """[채택, E4, 최종 파이프라인의 바닥 보정·점프 복원 단계. floor_R·right_bias 옵션은 기각된 E4·E5 실험용]
    E4 파이프라인: (바닥 수평화 회전) → (오른발 편향 보정) → 바닥 보정(+foot_y 저역통과) → 점프 복원(E3 기본)"""
    seq = np.asarray(raw_seq, float)
    if floor_R is not None:   # 기각된 옵션(E4·E5): 함수는 experimental_methods.py에 있음
        from experiments.experimental_methods import rotate_sequence
        seq = rotate_sequence(seq, floor_R)
    if right_bias:            # 기각된 옵션(E4 H9 (4))
        from experiments.experimental_methods import shift_joints_y
        seq = shift_joints_y(seq, right_joints, -right_bias)
    tgt, _ = ground_correct(seq, ref=ref, foot_filter=foot_filter, filter_mask=filter_mask, clamp=False,
                            floor_safe=floor_safe)
    out, _ = recover_jump_ballistic(tgt, None, fps, g, times=jump_times)
    return out


# (E5의 z 평활 / 뼈 깊이 / 2-bone IK 접지는 기각 → experimental_methods.py)

# =====================================================================
# E7·E8: 자세(골반 원점 raw) 시간축 스무딩. 최종은 E8(땅 구간만, Butterworth 6 Hz, k5 r5)
# =====================================================================
def filter_1d(x, fps, method, **p):
    """[채택, E7·E8 (H22′), 최종은 'butter'(Butterworth 2차 6 Hz, filtfilt). 'sg'·'oneeuro'는 E7 비교용]
    1차원 신호 시간축 필터. method: 'sg' (window, order) / 'oneeuro' (min_cutoff, beta) / 'butter' (cutoff_hz, order=2, filtfilt)"""
    from scipy.signal import savgol_filter, butter, filtfilt
    if method == "sg":
        return savgol_filter(x, p["window"], p["order"], mode="interp")
    if method == "oneeuro":   # 기각(E7): 함수는 experimental_methods.py에 있음
        from experiments.experimental_methods import one_euro_1d
        return one_euro_1d(x, fps, p["min_cutoff"], p["beta"], p.get("d_cutoff", 1.0))
    if method == "butter":
        b, a = butter(p.get("order", 2), p["cutoff_hz"] / (fps / 2))
        return filtfilt(b, a, x)
    raise ValueError(method)


# 뼈 트리 (child: parent 관절 목록, 빈 목록 = 원점(골반 중점), 여러 개 = 그 평균 위치)
POSE_TREE = [
    (23, []), (24, []),
    (25, [23]), (27, [25]), (29, [27]), (31, [27]),
    (26, [24]), (28, [26]), (30, [28]), (32, [28]),
    (11, [23]), (12, [24]),
    (13, [11]), (15, [13]), (17, [15]), (19, [15]), (21, [15]),
    (14, [12]), (16, [14]), (18, [16]), (20, [16]), (22, [16]),
    (0, [11, 12]), (1, [0]), (2, [0]), (3, [0]), (4, [0]), (5, [0]), (6, [0]), (7, [0]), (8, [0]), (9, [0]), (10, [0]),
]


def smooth_pose(raw_seq, fps, method, mode="position", **p):
    """[채택, E7·E8 (H22′), position 모드를 smooth_pose_masked가 사용. direction 모드는 E7 비교용(미채택)]
    골반 원점 자세 데이터(raw)를 시간축 스무딩 (E7).
    mode="position": 모든 관절 x, y, z를 각각 필터.
    mode="direction": POSE_TREE의 뼈마다 방향(단위벡터)만 필터 후 다시 정규화하고, 길이는 각 프레임 raw 길이로 되돌려
                      부모 → 자식 순서로 재구성 → 트리 뼈 길이는 raw와 정확히 같음 (트리 밖 거리: 어깨폭·골반폭은 바뀔 수 있음)."""
    s = np.asarray(raw_seq, float)
    T, J, _ = s.shape
    if mode == "position":
        out = np.empty_like(s)
        for j in range(J):
            for k in range(3):
                out[:, j, k] = filter_1d(s[:, j, k], fps, method, **p)
        return out
    out = np.zeros_like(s)
    for child, parents in POSE_TREE:
        par_raw = s[:, parents].mean(axis=1) if parents else np.zeros((T, 3))
        par_new = out[:, parents].mean(axis=1) if parents else np.zeros((T, 3))
        v = s[:, child] - par_raw
        L = np.linalg.norm(v, axis=1, keepdims=True)
        u = v / np.maximum(L, 1e-9)
        uf = np.stack([filter_1d(u[:, k], fps, method, **p) for k in range(3)], axis=1)
        uf /= np.maximum(np.linalg.norm(uf, axis=1, keepdims=True), 1e-9)
        out[:, child] = par_new + L * uf
    return out


def airborne_blend_weight(T, fps, times, k=3, ramp=5):
    """[채택, E8 (H22′), 공중 구간 ± k프레임은 스무딩 제외, ramp로 섞음. 최종 k5 r5]
    E8: 땅 구간만 스무딩하기 위한 섞기 가중치 w(t) (T,).
    마스크 = 각 (t0, t1) 공중 구간의 프레임 ± k 프레임. d(t) = 가장 가까운 마스크 프레임까지 거리(프레임).
    w = 0 (d = 0), ½(1 − cos(π d / ramp)) (0 < d < ramp), 1 (d ≥ ramp)."""
    mask = np.zeros(T, bool)
    for t0, t1 in times:
        a = int(np.ceil(t0 * fps)); b = int(np.floor(t1 * fps))
        mask[max(0, a - k):min(T, b + k + 1)] = True
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return np.ones(T)
    d = np.abs(np.arange(T)[:, None] - idx[None, :]).min(axis=1).astype(float)
    w = np.where(d >= ramp, 1.0, 0.5 * (1 - np.cos(np.pi * d / ramp)))
    w[mask] = 0.0
    return w


def smooth_pose_masked(raw_seq, fps, method, weight, mode="position", **p):
    """[채택, E8 (H22′, 사용자 사후 결정), Butterworth 6 Hz position k5 r5. 손목·무릎 정지 떨림 ×1.02 → ×0.50]
    E8: smooth_pose 결과를 가중치 weight(T,)로 raw와 섞음 (weight = 1 스무딩, 0 raw 그대로).
    mode="position": 위치를 섞음.  mode="direction": 뼈 방향 단위벡터를 섞고 정규화 → raw 길이로 재구성(트리 뼈 길이 유지)."""
    s = np.asarray(raw_seq, float)
    w = np.asarray(weight, float)
    T = len(s)
    if mode == "position":
        sm = smooth_pose(s, fps, method, mode="position", **p)
        return w[:, None, None] * sm + (1 - w[:, None, None]) * s
    out = np.zeros_like(s)
    for child, parents in POSE_TREE:
        par_raw = s[:, parents].mean(axis=1) if parents else np.zeros((T, 3))
        par_new = out[:, parents].mean(axis=1) if parents else np.zeros((T, 3))
        v = s[:, child] - par_raw
        L = np.linalg.norm(v, axis=1, keepdims=True)
        u = v / np.maximum(L, 1e-9)
        uf = np.stack([filter_1d(u[:, k], fps, method, **p) for k in range(3)], axis=1)
        uf /= np.maximum(np.linalg.norm(uf, axis=1, keepdims=True), 1e-9)
        ub = w[:, None] * uf + (1 - w[:, None]) * u
        ub /= np.maximum(np.linalg.norm(ub, axis=1, keepdims=True), 1e-9)
        out[:, child] = par_new + L * ub
    return out


# =====================================================================
# E9: 손 모은 자세의 팔 깊이 보정 (H23)
# =====================================================================
def body_frame(seq):
    """[채택, E9 (H23), 몸통 좌표계. 팔 깊이 보정 (c)와 평가에 사용]
    몸통 좌표계 (프레임별): 원점 = 어깨중점, 위축 = 정규화(어깨중점 − 골반중점),
    좌우축 = (오른어깨 − 왼어깨)에서 위축 성분을 뺀 단위벡터(+ = 몸 오른쪽), 앞축 = 좌우 × 위 (코가 + 쪽이 되도록 부호).
    반환: origin (T,3), lat (T,3), up (T,3), fwd (T,3)"""
    s = np.asarray(seq, float)
    nz = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)
    ms = (s[:, 11] + s[:, 12]) / 2; mh = (s[:, 23] + s[:, 24]) / 2
    up = nz(ms - mh)
    lat = s[:, 12] - s[:, 11]
    lat = nz(lat - (lat * up).sum(1, keepdims=True) * up)
    fwd = np.cross(lat, up)
    fwd *= np.sign(np.median(((s[:, 0] - ms) * fwd).sum(1)))
    return ms, lat, up, fwd


def inward_ramp_weight(mask, ramp=5):
    """[채택, E9 (H23), 손 모은 구간 안쪽으로 ramp 5프레임]
    mask(T,) True 구간 안쪽으로 코사인 ramp: d = 가장 가까운 False 프레임까지 거리, w = ½(1 − cos(π d / ramp)), d ≥ ramp → 1, mask 밖 0"""
    mask = np.asarray(mask, bool); T = len(mask)
    out_idx = np.flatnonzero(~mask)
    if len(out_idx) == 0:
        return np.ones(T)
    d = np.abs(np.arange(T)[:, None] - out_idx[None, :]).min(axis=1).astype(float)
    w = np.where(d >= ramp, 1.0, 0.5 * (1 - np.cos(np.pi * d / ramp)))
    w[~mask] = 0.0
    return w


def two_bone_ik_points(root, mid, end_target, L1, L2):
    """[채택, E9 (H23), 손목 깊이를 바꾼 뒤 팔꿈치를 다시 계산]
    2-bone IK (프레임별 벡터화): root 고정, |mid − root| = L1, |end − mid| = L2 를 지키며 end를 end_target에 놓음.
    mid는 원래 mid 쪽(pole) 평면에 둔다. 반환: (mid_new, reachable(T,) bool). 도달 불가 프레임의 mid_new는 원래 mid."""
    d = end_target - root; D = np.linalg.norm(d, axis=1)
    reach = (D <= L1 + L2) & (D >= np.abs(L1 - L2)) & (D > 1e-9)
    u = d / np.maximum(D, 1e-9)[:, None]
    p = mid - root
    pp = p - (p * u).sum(1, keepdims=True) * u
    n = pp / np.maximum(np.linalg.norm(pp, axis=1, keepdims=True), 1e-9)
    Dc = np.maximum(D, 1e-9)
    a = (L1 ** 2 - L2 ** 2 + Dc ** 2) / (2 * Dc)
    h = np.sqrt(np.clip(L1 ** 2 - a ** 2, 0, None))
    mid_new = root + a[:, None] * u + h[:, None] * n
    mid_new[~reach] = mid[~reach]
    return mid_new, reach


def fix_arm_depth(pose, weight, mode="a", vis=None):
    """[채택, E9 (H23), 최종은 mode='c'(몸통 앞축 기준). 팔 X자 교차 22.8% → 0.3%. 'a'·'b'는 E9 비교용]
    손 모은 프레임에서 두 손목의 깊이를 맞추고 팔꿈치를 2-bone IK로 재계산 (E9).
    pose: 골반 원점 자세 (T,33,3), weight (T,): 0 = 보정 없음, 1 = 완전 보정.
    mode: 'a' 두 손목 z 평균 / 'b' visibility 높은 손목의 z (vis (T,33) 필요) / 'c' 몸통 앞축 기준으로 두 손목의 앞쪽 좌표를 평균에 맞춤.
    손목 x, y 그대로, 손가락(17–22)은 손목과 같은 dz, 위팔·아래팔 길이는 프레임별 원래 길이. 도달 불가 프레임은 그 팔을 그대로 둠.
    반환: (pose_new, info dict: reach_L, reach_R (T,), z_target (T,))"""
    s = np.array(pose, float, copy=True)
    w = np.asarray(weight, float)
    zL, zR = s[:, 15, 2], s[:, 16, 2]
    if mode == "a":
        zt_L = zt_R = (zL + zR) / 2
    elif mode == "b":
        hiL = vis[:, 15] >= vis[:, 16]
        zt_L = zt_R = np.where(hiL, zL, zR)
    elif mode == "c":
        ms, lat, up, fwd = body_frame(s)
        fL = ((s[:, 15] - ms) * fwd).sum(1); fR = ((s[:, 16] - ms) * fwd).sum(1)
        fz = np.where(np.abs(fwd[:, 2]) < 0.3, np.nan, fwd[:, 2])
        zt_L = zL + ((fL + fR) / 2 - fL) / fz; zt_R = zR + ((fL + fR) / 2 - fR) / fz
        zt_L = np.where(np.isnan(zt_L), zL, zt_L); zt_R = np.where(np.isnan(zt_R), zR, zt_R)
    else:
        raise ValueError(mode)
    info = {}
    for side, (sh, el, wr, hands, zt) in {"L": (11, 13, 15, (17, 19, 21), zt_L), "R": (12, 14, 16, (18, 20, 22), zt_R)}.items():
        S, E, Wr = s[:, sh].copy(), s[:, el].copy(), s[:, wr].copy()
        L1 = np.linalg.norm(E - S, axis=1); L2 = np.linalg.norm(Wr - E, axis=1)
        dz = w * (zt - Wr[:, 2])
        Wt = Wr.copy(); Wt[:, 2] += dz
        E_new, reach = two_bone_ik_points(S, E, Wt, L1, L2)
        apply = reach & (w > 0)
        s[apply, el] = E_new[apply]
        s[apply, wr, 2] = Wt[apply, 2]
        for h in hands:
            s[apply, h, 2] += dz[apply]
        info[f"reach_{side}"] = reach
    info["z_target_L"], info["z_target_R"] = zt_L, zt_R
    return s, info


def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")

def main():
    paths = glob(f"{RAW_KEYPOINTS_DIR}/*.npz")
    print(f"Found {len(paths)} raw keypoint files")

    for path in paths:
        base = os.path.basename(path).replace(".npz", "")

        # -------------------------------
        # 1) Load raw BlazePose sequence
        # -------------------------------
        raw_seq = load_raw_keypoints(path)      # (T,33,3)
        raw_out_path = os.path.join(OUT_DIR, f"{base}_raw.npy")
        np.save(raw_out_path, raw_seq)
        print(f"Saved raw → {raw_out_path}")

        # ---------------------------------------
        # 2) Create height-corrected target (GT)
        # ---------------------------------------
        target_seq = create_height_corrected_target(raw_seq)
        target_out_path = os.path.join(OUT_DIR, f"{base}_target.npy")
        np.save(target_out_path, target_seq)
        print(f"Saved target → {target_out_path}")

        OUTPUT_PATH = (
                os.path.join(OUT_DIR,
                f"{base}_target.csv")
            )
        export_unity_csv(target_seq,OUTPUT_PATH)

    print("\nDone processing all keypoint files.")

    # IF you want to visualize the output
    fps = load_video_fps(base)   # H6 수정: 고정값 60 대신 영상의 실제 fps 사용 (E0: 29.97)
    print(f"Playback fps = {fps:.3f}")
    vis = PoseViser(fps=fps)
    raw = np.load(f"./data/processed/{base}_target.npy")
    print(raw.shape)
    vis.play_sequence(raw)


if __name__ == "__main__":
    main()
