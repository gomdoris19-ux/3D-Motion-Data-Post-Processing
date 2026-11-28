"""기각·미채택된 후처리 방법 모음 (E2–E7). 최종 파이프라인(p1_2_post_processing.py)에서는 쓰지 않는다.

실험 스크립트(exp_*.py)가 재현용으로 import한다. 함수 본문은 p1_2_post_processing.py에 있던 것을 그대로 옮겼다.
docstring 첫 줄: [채택/기각, 실험 번호, 이유]. 근거 수치는 EXPERIMENTS.md의 해당 실험 절을 참고.
"""
import numpy as np

from scripts.p1_2_post_processing import FOOT_JOINTS, airborne_segments, _pelvis_y  # noqa: F401


def recover_jump_2d(target_seq, airborne, hip_height_2d, n_ref=1, pad=0):
    """[기각, E2 (H7 (a)), 2D 골반을 프레임마다 써서 이륙 속도가 +1.27 m/s 튀고 공중 jerk +39% → (b) 탄도 포물선 채택]
    (a) 2D 골반 높이로 airborne 골반 궤적을 복원.

    target_seq    : (T,33,3) create_height_corrected_target 결과
    airborne      : (T,) bool  (E1 정답 라벨)
    hip_height_2d : (T,) 2D 골반 높이(바닥선 기준, 3D 골격 단위로 환산한 값)
    n_ref         : 기준값(앵커)을 구할 프레임 수 (보정 구간 바로 바깥)
    pad           : 보정 구간을 airborne 앞뒤로 넓힐 땅 프레임 수

    d(t) = 2D 골반 높이 − target 골반 높이. 땅에서는 d가 거의 일정(E1: RMSE 2.2 cm)하다.
    보정 구간 = [s − pad, e + pad]. 구간 바로 바깥 n_ref 프레임의 d 평균(앞 b0, 뒤 b1)을 직선으로 이은
    기준선 b(t)를 빼서 offset = d − b 를 구간에만 더한다 → 구간 양 끝에서 offset ≈ 0 이라 위치가 이어진다.
    E2: 이륙 직전/착지 직후 땅 프레임에서도 d가 ±8 cm 변하므로(발끝이 떨어지는 동안 target 골반이 뒤처짐)
        pad=0 이면 속도가 튀고(이륙 +1.27 m/s), pad≥2 이면 경계는 매끄럽지만 공중 발 높이 오차가 커진다.
    반환: (복원된 시퀀스, offset (T,))
    """
    seq = target_seq.copy()
    T = len(seq)
    d = hip_height_2d - _pelvis_y(seq)
    offset = np.zeros(T)
    for s, e in airborne_segments(airborne):
        a0, a1 = max(0, s - pad), min(T - 1, e + pad)
        pre = d[max(0, a0 - n_ref):a0]
        post = d[a1 + 1:min(T, a1 + 1 + n_ref)]
        b0 = pre.mean() if len(pre) else d[a0]
        b1 = post.mean() if len(post) else b0
        idx = np.arange(a0, a1 + 1)
        frac = (idx - (a0 - 0.5)) / (a1 - a0 + 1)   # 구간 시작(a0−0.5)=0 → 구간 끝(a1+0.5)=1
        offset[idx] = d[idx] - (b0 + (b1 - b0) * frac)
    seq[:, :, 1] += offset[:, None]
    return seq, offset


def estimate_floor_rotation(raw_seq, mask, foot_joints=FOOT_JOINTS, mode="full"):
    """[기각, E4 (H9 (5))·E5·E6 (H19), 바닥 수평화로 R−L 6.2 → 0.8 cm지만 jitter ×2.08 → ×2.75. E6에서 기울기가 카메라 roll(−0.84°)이 아님을 확인]
    서 있는 프레임(mask)의 발 관절들이 한 평면 y = a_t + b·x + c·z 위에 있다고 보고(프레임마다 높이 a_t,
    기울기 b, c는 공통) 최소제곱으로 b, c를 구한 뒤, 평면의 법선 n = (−b, 1, −c)/|·| 을 +y로 돌리는 회전행렬 R을 반환.
    회전은 모든 관절에 같게 적용되므로 뼈 길이를 바꾸지 않는다.  반환: R (3,3), 정보 dict
    mode="roll" (E5): 좌우 기울기(dy/dx)만 보정하고 앞뒤(dy/dz)는 0으로 둠 → z축 기준 회전이라 깊이(z) 노이즈가 y로 섞이지 않음.
        (E5에서 앞뒤 성분은 '뒤꿈치 랜드마크가 발끝보다 높고 뒤에 있음'을 바닥 기울기로 오인한 것으로 판단)"""
    P = np.asarray(raw_seq)[mask][:, list(foot_joints), :]           # (n, J, 3)
    Pc = P - P.mean(axis=1, keepdims=True)                           # 프레임별 평균 제거 = 프레임별 높이 a_t 제거
    A = np.stack([Pc[..., 0].ravel(), Pc[..., 2].ravel()], axis=1)
    (b, c), *_ = np.linalg.lstsq(A, Pc[..., 1].ravel(), rcond=None)
    resid = Pc[..., 1].ravel() - A @ np.array([b, c])
    if mode == "roll":
        c = 0.0
    n = np.array([-b, 1.0, -c]); n /= np.linalg.norm(n)
    ey = np.array([0.0, 1.0, 0.0])
    v = np.cross(n, ey); s = np.linalg.norm(v); cth = n @ ey
    if s < 1e-12:
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)
    info = {"slope_dy_dx": b, "slope_dy_dz": c, "tilt_deg": float(np.degrees(np.arccos(cth))),
            "plane_resid_rms_m": float(resid.std())}
    return R, info


def rotate_sequence(seq, R):
    """[기각, E4·E5·E6, 바닥 수평화(estimate_floor_rotation)용 보조 함수. 수평화 미채택이라 최종에 쓰지 않음]
    모든 관절 좌표에 회전 R 적용 (골반 원점 기준)"""
    return np.asarray(seq) @ np.asarray(R).T


def right_foot_bias(raw_seq, mask, l_joint=31, r_joint=32):
    """[기각, E4 (H9 (4)), 오른발 편향만큼 내리면 R−L 0.2 cm지만 오른 뒤꿈치–발목 뼈가 +130% 늘어 발 모양이 망가짐]
    서 있는 프레임에서 오른발끝 y − 왼발끝 y 의 중앙값 (BlazePose 좌우 편향 추정)"""
    return float(np.median(raw_seq[mask, r_joint, 1] - raw_seq[mask, l_joint, 1]))


def shift_joints_y(seq, joints, dy):
    """[기각, E4 (H9 (4)), right_foot_bias 보정을 적용하는 보조 함수. 뼈 길이가 바뀌어 미채택]
    지정 관절의 y에 dy를 더함 (뼈 길이가 바뀌는 보정 — 부작용 확인 필요)"""
    out = np.array(seq, copy=True)
    out[:, list(joints), 1] += dy
    return out


def smooth_axis_sg(seq, axis=2, window=9, order=2, joints=None):
    """[기각, E5 (H15), z 평활 후 수평화로 jitter ×2.02 → ×1.57이지만 뼈 길이(중앙값) +1.8%, 앞뒤 수평화 시 몸통 15.6° 기울어짐]
    모든(또는 지정) 관절의 한 축 좌표만 시간축 Savitzky–Golay 평활. (H15: 깊이 z 노이즈 제거)
    관절마다 따로 평활하므로 뼈 길이가 조금 바뀔 수 있음 → 측정 필요."""
    from scipy.signal import savgol_filter
    out = np.array(seq, dtype=float, copy=True)
    js = range(out.shape[1]) if joints is None else joints
    for j in js:
        out[:, j, axis] = savgol_filter(out[:, j, axis], window, order, mode="interp")
    return out


def fix_bone_depth(seq, parent, child, length, carry=()):
    """[기각, E5 (H10″), z만 고쳐 뼈 길이를 맞추면 world x-y가 2D와 달라 37–72% 프레임에서 도달 불가]
    child의 x, y는 그대로 두고 z만 바꿔서 |child − parent| = length 가 되게 함 (H10″).
    (zc − zp)² = length² − dx² − dy²  → 해 두 개(zp ± √·) 중 원래 z에 가까운 쪽 선택.
    해가 없으면(2D 투영 길이가 이미 length보다 김) z = zp (가장 가까운 값)로 둠.
    length: 스칼라 또는 (T,) 배열.  carry: child와 같은 dz만큼 함께 움직일 관절(손 등).
    반환: (seq, info dict: unreachable(T,) bool, sign(T,) ±1)"""
    out = np.array(seq, dtype=float, copy=True)
    P, C = out[:, parent], out[:, child]
    dxy2 = (C[:, 0] - P[:, 0]) ** 2 + (C[:, 1] - P[:, 1]) ** 2
    rhs = np.asarray(length, float) ** 2 - dxy2
    unreachable = rhs < 0
    root = np.sqrt(np.clip(rhs, 0, None))
    z_plus, z_minus = P[:, 2] + root, P[:, 2] - root
    pick_plus = np.abs(z_plus - C[:, 2]) <= np.abs(z_minus - C[:, 2])
    z_new = np.where(pick_plus, z_plus, z_minus)
    dz = z_new - C[:, 2]
    out[:, child, 2] = z_new
    for j in carry:
        out[:, j, 2] += dz
    return out, {"unreachable": unreachable, "sign": np.where(pick_plus, 1, -1), "dz": dz}


def two_bone_ik_floor(seq, mask, legs=((23, 25, 27, (29, 31)), (24, 26, 28, (30, 32))), delta=None):
    """[기각, E5 (H17), 무릎 변화 5° 이내로는 18% 프레임만 해결, 제한이 없으면 무릎이 최대 43° 바뀜]
    2-bone IK로 발을 바닥(y=0)에 붙임 (H17). mask(T,) 프레임에서 다리마다
    발목 목표 = 발목 − (그 발의 가장 낮은 점 높이)·ŷ  → 골반(hip) 고정, 허벅지·정강이 길이 고정으로 무릎 위치를 다시 계산
    (무릎은 원래 무릎 방향(pole) 쪽 평면에 둠). 발 관절(뒤꿈치, 발끝)은 발목과 같이 평행이동 → 발 모양·길이 유지.
    목표가 다리 길이 밖이면 닿을 수 있는 만큼만 이동(unreachable로 기록).
    delta: None이면 프레임별 '가장 낮은 점 높이', 또는 dict{leg_index: (T,) 배열}로 지정.
    반환: (seq, info dict per leg: unreachable(T,), knee_angle_before/after(T,) [deg], residual(T,) [m])"""
    out = np.array(seq, dtype=float, copy=True)
    info = {}
    idx = np.flatnonzero(mask)
    for li, (h, k, a, feet) in enumerate(legs):
        H, K, A = out[idx, h], out[idx, k], out[idx, a]
        L1 = np.linalg.norm(K - H, axis=1); L2 = np.linalg.norm(A - K, axis=1)
        low = out[idx][:, list(feet), 1].min(axis=1)
        dlt = low if delta is None else np.asarray(delta[li], float)[idx]
        At = A.copy(); At[:, 1] -= dlt
        d = At - H; D = np.linalg.norm(d, axis=1)
        Dmax = L1 + L2 - 1e-6; Dmin = np.abs(L1 - L2) + 1e-6
        unreach = (D > Dmax) | (D < Dmin)
        Dc = np.clip(D, Dmin, Dmax)
        u = d / D[:, None]
        p = K - H
        pp = p - (p * u).sum(1, keepdims=True) * u
        n = pp / np.maximum(np.linalg.norm(pp, axis=1, keepdims=True), 1e-9)
        aa = (L1 ** 2 - L2 ** 2 + Dc ** 2) / (2 * Dc)
        hh = np.sqrt(np.clip(L1 ** 2 - aa ** 2, 0, None))
        Kn = H + aa[:, None] * u + hh[:, None] * n
        An = H + Dc[:, None] * u
        shift = An - A

        def knee_angle(Hh, Kk, Aa):
            v1, v2 = Hh - Kk, Aa - Kk
            c = (v1 * v2).sum(1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
            return np.degrees(np.arccos(np.clip(c, -1, 1)))

        ang0 = knee_angle(H, K, A)
        out[idx, k] = Kn
        out[idx, a] = An
        for f in feet:
            out[idx, f] += shift
        T = len(out)
        full = lambda v, fill=np.nan: (lambda z: (z.__setitem__(idx, v), z)[1])(np.full(T, fill))
        info[li] = {"unreachable": full(unreach.astype(float), 0.0).astype(bool),
                    "knee_angle_before": full(ang0), "knee_angle_after": full(knee_angle(H, Kn, An)),
                    "residual": full(out[idx][:, list(feet), 1].min(axis=1))}
    return out, info


def one_euro_1d(x, fps, min_cutoff=1.0, beta=0.0, d_cutoff=1.0):
    """[기각, E7 (H22), 16개 조합 모두 탈락. 과거 값만 쓰는 필터라 무릎 굽힘이 0.8–5.7프레임 늦어짐]
    One Euro 필터 (Casiez et al. 2012). 1차 저역통과인데 cutoff가 속도에 따라 변함:
    cutoff = min_cutoff + beta·|속도|  → 느릴 때(정지)는 cutoff가 낮아 떨림을 강하게 제거,
    빠를 때는 cutoff가 높아져 지연(lag)이 줄어듦. 한 방향(과거만 사용)이라 실시간용, 약간의 지연이 남음."""
    x = np.asarray(x, float)
    te = 1.0 / fps

    def alpha(fc):
        tau = 1.0 / (2 * np.pi * fc)
        return 1.0 / (1.0 + tau / te)

    out = np.empty_like(x); out[0] = x[0]
    dx_hat = 0.0
    for i in range(1, len(x)):
        dx = (x[i] - out[i - 1]) * fps
        dx_hat = alpha(d_cutoff) * dx + (1 - alpha(d_cutoff)) * dx_hat
        fc = min_cutoff + beta * abs(dx_hat)
        a = alpha(fc)
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out
