"""최종 비교 자료 (PPT용): raw / target(제공 방법) / E3(점프 복원) / 최종 버전(refined_final, E6 결정에 따라 E4 또는 E5).

실행 (프로젝트 루트에서, exp_a ~ exp_d 실행 후):  python scripts/final_compare.py
출력:
  data/output/tables/final_summary_table.csv, final_problem_tree.csv
  data/output/figures/final_summary_table.png, final_timeseries.png, final_apex_compare.png,
                      final_pipeline.png, final_problem_tree.png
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
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scripts.p1_2_post_processing import (  # noqa: E402
    load_raw_keypoints, create_height_corrected_target, airborne_segments, contact_times_from_clearance,
    refine_sequence, body_frame)
from utils.viser_test import POSE_CONNECTIONS  # noqa: E402

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")
TAB = os.path.join(ROOT, "data", "output", "tables")
FIG = os.path.join(ROOT, "data", "output", "figures")
PROC = os.path.join(ROOT, "data", "processed")

plt.rcParams.update({"font.size": 15, "axes.titlesize": 18, "axes.labelsize": 16, "legend.fontsize": 13,
                     "xtick.labelsize": 13, "ytick.labelsize": 13, "figure.titlesize": 20})
# 최종 버전: E6 사전 판단 규칙(e6_decision.json) → E7 교체 규칙(final_decision.json, 있으면 우선)
DECISION = json.load(open(os.path.join(TAB, "e6_decision.json"), encoding="utf-8"))
_fd = os.path.join(TAB, "final_decision.json")
FINAL_NAME = json.load(open(_fd, encoding="utf-8"))["FINAL"] if os.path.exists(_fd) else DECISION["FINAL"]
E7D = json.load(open(os.path.join(TAB, "e7_decision.json"), encoding="utf-8")) if os.path.exists(os.path.join(TAB, "e7_decision.json")) else None
FINAL_LABEL = f"Final ({FINAL_NAME})"
# 버전별 색 (모든 그림 공통)
COL = {"2D reference": "#000000", "raw": "#d62728", "target (provided)": "#8c8c8c",
       "E3 jump recovery": "#2ca02c", FINAL_LABEL: "#1f77b4"}
VERS = ["raw", "target (provided)", "E3 jump recovery", FINAL_LABEL]

# ---------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------
z = np.load(NPZ, allow_pickle=True)
FPS = float(z["fps"]); DT = 1 / FPS
IMG = z["image"][..., :2]
raw = load_raw_keypoints(NPZ)
target = create_height_corrected_target(raw)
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
e3 = refine_sequence(raw, TIMES, FPS, G)                       # E3 기본 (foot_y 필터 없음)
e4 = np.load(os.path.join(PROC, f"{NAME}_refined_final.npy"))  # 최종 버전 (final_decision.json)
SEQ = {"raw": raw, "target (provided)": target, "E3 jump recovery": e3, FINAL_LABEL: e4}
# 단계별 효과를 나눠 보이기 위한 E4 (= E3 + foot_y SG) — 파이프라인 그림에서만 사용
_gmask = np.ones(len(raw), bool)
for _t0, _t1 in TIMES:
    _gmask &= ~((np.arange(len(raw)) / FPS > _t0) & (np.arange(len(raw)) / FPS < _t1))
_gmask &= lab.state.values != "airborne"
E4_ONLY = refine_sequence(raw, TIMES, FPS, G, ref="min_toe", foot_filter=dict(method="savgol", window=7, order=3),
                          filter_mask=_gmask, floor_safe=True)
assert np.allclose(E4_ONLY, np.load(os.path.join(PROC, f"{NAME}_refined_e4.npy")))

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

pel = lambda s: (s[:, 23, 1] + s[:, 24, 1]) / 2
lowfoot = lambda s: s[:, 29:33, 1].min(axis=1)
ref_pel = hip2d - np.median(hip2d[prep])


def acc1(y):
    a = np.full_like(y, np.nan, dtype=float)
    a[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / DT ** 2
    return a


def ms(x, d=3):
    x = np.asarray(x, float)
    return f"{x.mean():.{d}f} ± {x.std(ddof=1):.{d}f}"


# ---------------------------------------------------------------------
# 1) 핵심 지표 표
# ---------------------------------------------------------------------
RAW_HEAD_Q = np.nanmean(np.abs(acc1(raw)[quiet][:, 0:11, 1]))
L_RAW = {(a, b): np.linalg.norm(raw[:, a] - raw[:, b], axis=1) for a, b in POSE_CONNECTIONS}
rows = {}
APEX = reps.apex_f.values                      # 2D 기준 최고점 프레임 (E1)
rise_2d = ref_pel[APEX]
foot2d_peak = [clear[es:ee + 1].max() for es, ee in eval_segs]
RISE = {}
for v in VERS:
    s = SEQ[v]; has_floor = v != "raw"
    P = pel(s); Pn = P - np.median(P[prep]); LF = lowfoot(s)
    rise = Pn[APEX]; RISE[v] = rise
    foot_rmse = [np.sqrt(np.mean((LF[es:ee + 1] - clear[es:ee + 1]) ** 2)) for es, ee in eval_segs]
    bone = max(np.median(np.abs(np.linalg.norm(s[:, a] - s[:, b], axis=1) - L_RAW[(a, b)]) / L_RAW[(a, b)]) * 100
               for a, b in POSE_CONNECTIONS)
    rows[v] = {
        "Jump apex (2D apex frame): pelvis rise above standing [m]": ms(rise),
        "Airborne lowest-foot RMSE vs 2D [m]": ms(foot_rmse) if has_floor else "n/a (no floor)",
        "Ground pelvis RMSE vs 2D [m]": f"{np.sqrt(np.mean((Pn[ground] - ref_pel[ground]) ** 2)):.3f}",
        "Frames with a joint below floor (< −1 cm)": f"{np.mean(s[:, :, 1].min(axis=1) < -0.01) * 100:.1f}%" if has_floor else "n/a (no floor)",
        "Quiet-standing head jitter (× raw)": f"×{np.nanmean(np.abs(acc1(s)[quiet][:, 0:11, 1])) / RAW_HEAD_Q:.2f}",
        "Airborne nose jerk RMS [m/s³]": f"{np.sqrt(np.nanmean((np.diff(acc1(s[:, 0, 1])) / DT)[eval_mask[:-1]] ** 2)):.0f}",
        "Max bone-length change vs raw (median)": f"{bone:.2f}%",
        "Right-foot float on ground (R−L toe) [cm]": f"{np.median(s[ground, 32, 1] - s[ground, 31, 1]) * 100:.1f}",
    }
rows["2D reference"] = {
    "Jump apex (2D apex frame): pelvis rise above standing [m]": ms(rise_2d),
    "Airborne lowest-foot RMSE vs 2D [m]": f"0 (peak {np.mean(foot2d_peak):.2f} m)",
    "Ground pelvis RMSE vs 2D [m]": "0", "Frames with a joint below floor (< −1 cm)": "–",
    "Quiet-standing head jitter (× raw)": "–", "Airborne nose jerk RMS [m/s³]": "–",
    "Max bone-length change vs raw (median)": "–", "Right-foot float on ground (R−L toe) [cm]": "0 (both on floor)",
}
summary = pd.DataFrame(rows)[["2D reference"] + VERS]
# E9: 팔 교차 지표 (몸통 좌표계, 손 모은 프레임 = 2D 손목 거리 / 골반폭 스케일 ≤ 1.0)
HANDS = np.linalg.norm(IMG[:, 15] - IMG[:, 16], axis=1) / lab.scale_px.values <= 1.0
ARM = {}
for v in VERS:
    ms_, lat_, up_, fwd_ = body_frame(SEQ[v])
    fL = ((SEQ[v][:, 15] - ms_) * fwd_).sum(1) * 100; fR = ((SEQ[v][:, 16] - ms_) * fwd_).sum(1) * 100
    cr = ((SEQ[v][:, 15] - ms_) * lat_).sum(1) > ((SEQ[v][:, 16] - ms_) * lat_).sum(1)
    ARM[v] = {"cross": cr.mean() * 100, "fwd": np.median(np.abs(fL - fR)[HANDS])}
ARM["raw"] = ARM["raw"]
summary.loc["Wrist crossing, body frame [% frames]"] = ["0.3% (2D image)"] + [f"{ARM[v]['cross']:.1f}%" for v in VERS]
summary.loc["Wrist front–back offset, hands together [cm]"] = ["–"] + [f"{ARM[v]['fwd']:.1f}" for v in VERS]
# 정지 떨림 (손목·무릎, 3D |a|, raw 대비)
WK = [15, 16, 25, 26]
RAW_WK = np.nanmean(np.linalg.norm(acc1(raw)[quiet][:, WK], axis=2))
WK_RATIO = {v: np.nanmean(np.linalg.norm(acc1(SEQ[v])[quiet][:, WK], axis=2)) / RAW_WK for v in VERS}
WK_RATIO["E4"] = np.nanmean(np.linalg.norm(acc1(E4_ONLY)[quiet][:, WK], axis=2)) / RAW_WK
HEAD_E4 = np.nanmean(np.abs(acc1(E4_ONLY)[quiet][:, 0:11, 1])) / RAW_HEAD_Q
summary.loc["Quiet-standing jitter, wrists+knees 3D (× raw)"] = ["–"] + [f"×{WK_RATIO[v]:.2f}" for v in VERS]
_L0 = {(a, b): np.linalg.norm(raw[:, a] - raw[:, b], axis=1) for a, b in POSE_CONNECTIONS}
BONE_P95 = max(np.percentile(np.abs(np.linalg.norm(e4[:, a] - e4[:, b], axis=1) - _L0[(a, b)]) / _L0[(a, b)], 95) for a, b in POSE_CONNECTIONS) * 100
summary.to_csv(os.path.join(TAB, "final_summary_table.csv"), encoding="utf-8-sig")


def table_figure(df, path, title, col_colors, col_widths, row_label_width=0.30, cell_colors=None, fontsize=14,
                 height_per_row=0.62, fig_w=22):
    """표를 그림으로. 행 이름 열(row_label_width)과 데이터 열(col_widths)이 축 폭 전체를 채우도록 비율을 맞춘다."""
    nrow, ncol = df.shape
    fig, ax = plt.subplots(figsize=(fig_w, 0.9 + height_per_row * (nrow + 1)))
    ax.axis("off")
    total = row_label_width + sum(col_widths)
    tb = ax.table(cellText=df.values, rowLabels=df.index, colLabels=df.columns, cellLoc="center", rowLoc="left",
                  colWidths=[w / total for w in col_widths], cellColours=cell_colors,
                  bbox=[row_label_width / total, 0, 1 - row_label_width / total, 1])
    tb.auto_set_font_size(False); tb.set_fontsize(fontsize)
    for (r, c), cell in tb.get_celld().items():
        if r == 0 and c >= 0:
            cell.set_facecolor(col_colors[c]); cell.set_text_props(color="white", weight="bold")
        if c == -1:
            cell.set_text_props(weight="bold"); cell.set_width(row_label_width / total)
            cell.PAD = 0.02
    ax.set_title(title, fontsize=20, weight="bold", pad=14)
    fig.tight_layout(); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


cc = [["#ffffff"] * 4 + ["#e8f1fa"] for _ in range(len(summary))]   # E4 열 강조
table_figure(summary, os.path.join(FIG, "final_summary_table.png"),
             f"Key metrics: raw vs provided method vs jump recovery (E3) vs {FINAL_LABEL.lower()}",
             [COL[c] for c in summary.columns], [0.15, 0.13, 0.13, 0.13, 0.13], row_label_width=0.36, cell_colors=cc)

# ---------------------------------------------------------------------
# 2) 시계열 (전체 + rep2 확대)
# ---------------------------------------------------------------------
fig, ax = plt.subplots(2, 2, figsize=(22, 10), gridspec_kw={"width_ratios": [2.6, 1]}, sharey="row")
zoom = (t[reps.start_f[1]] - 0.1, t[reps.end_f[1]] + 0.1)
for col in range(2):
    a0, a1 = ax[0, col], ax[1, col]
    a0.plot(t, ref_pel, color=COL["2D reference"], lw=3, label="2D reference (image)")
    a1.plot(t, clear, color=COL["2D reference"], lw=3, label="2D reference (image)")
    # E3(초록)는 굵고 반투명하게 깔고 그 위에 E4(파랑)를 그려서, 둘이 겹쳐도 둘 다 보이게 함
    STYLE = {"raw": dict(lw=1.8, ls="--"), "target (provided)": dict(lw=2.2),
             "E3 jump recovery": dict(lw=6, alpha=0.45), FINAL_LABEL: dict(lw=2.2)}
    for v in VERS:
        s = SEQ[v]; P = pel(s)
        a0.plot(t, P - np.median(P[prep]), color=COL[v], label=v, **STYLE[v])
        LF = lowfoot(s)
        if v == "raw":
            a1.plot(t, LF - np.median(LF[prep]), color=COL[v], lw=1.6, ls="--", label="raw (no floor: relative to standing)")
        else:
            a1.plot(t, LF, color=COL[v], label=v, **STYLE[v])
    for a_ in (a0, a1):
        for es, ee in eval_segs:
            a_.axvspan(t[es] - DT / 2, t[ee] + DT / 2, color="#9ecae1", alpha=0.45, lw=0)
        a_.axvspan(0, t[reps.start_f.min()], color="#d9d9d9", alpha=0.5, lw=0)
        a_.grid(alpha=0.3)
        if col == 1:
            a_.set_xlim(*zoom)
    a1.set_xlabel("time [s]")
ax[0, 0].set_ylabel("pelvis height − standing [m]")
ax[1, 0].set_ylabel("lowest-foot height [m]")
ax[0, 0].set_title("Pelvis height (blue = airborne, gray = preparation)")
ax[1, 0].set_title("Lowest-foot height above floor")
ax[0, 1].set_title("Zoom: rep 2"); ax[1, 1].set_title("Zoom: rep 2")
ax[0, 0].legend(loc="lower left", ncol=3)
ax[1, 0].legend(loc="upper left", ncol=2)
fig.suptitle("Time series: the provided method loses every jump; jump recovery restores it", weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "final_timeseries.png"), dpi=120); plt.close(fig)

# ---------------------------------------------------------------------
# 3) 최고점 비교 (f=152)
# ---------------------------------------------------------------------
F_APEX = 152
ok = False
if os.path.exists(VIDEO):
    cap = cv2.VideoCapture(VIDEO); cap.set(cv2.CAP_PROP_POS_FRAMES, F_APEX); ok, frame = cap.read(); cap.release()
fig, ax = plt.subplots(1, 3, figsize=(20, 10), gridspec_kw={"width_ratios": [1, 1, 1]})
# 영상이 없으면(제출 zip에는 mp4 없음) 2D 골격만 어두운 배경에 그린다
ax[0].imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else np.full((1920, 1080, 3), 40, np.uint8))
p2 = IMG[F_APEX]
for a, b in POSE_CONNECTIONS:
    ax[0].plot([p2[a, 0], p2[b, 0]], [p2[a, 1], p2[b, 1]], color="#f5c518", lw=2.5)
gv = np.median(IMG[~air][:, [31, 32], 1])
ax[0].axhline(gv, color="w", ls="--", lw=2)
ax[0].text(270, gv - 20, "floor (2D)", color="w", fontsize=15, weight="bold")
ax[0].set_xlim(250, 930); ax[0].set_ylim(1700, 150); ax[0].axis("off")
ax[0].set_title(f"Video frame f={F_APEX} (apex of rep 2)\n2D lowest foot = {clear[F_APEX]:.2f} m above floor")
for k, v in enumerate(["target (provided)", FINAL_LABEL]):
    a_ = ax[k + 1]; p = SEQ[v][F_APEX]
    for a, b in POSE_CONNECTIONS:
        a_.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color=COL[v], lw=4)
    a_.scatter(p[:, 0], p[:, 1], s=25, color=COL[v], zorder=3)
    a_.axhline(0, color="k", lw=3); a_.text(-0.45, 0.02, "floor", fontsize=15)
    a_.axhline(clear[F_APEX], color="k", ls="--", lw=1.5)
    a_.text(-0.45, clear[F_APEX] + 0.02, "2D foot height", fontsize=13)
    lf = p[29:33, 1].min()
    if lf > 0.05:
        a_.annotate("", xy=(0.36, lf), xytext=(0.36, 0), arrowprops=dict(arrowstyle="<->", color=COL[v], lw=2.5))
        a_.text(0.38, lf / 2, f"{lf:.2f} m", color=COL[v], fontsize=16, weight="bold", va="center")
    else:
        a_.text(-0.47, 0.18, "feet pinned\nto floor", color=COL[v], fontsize=15, weight="bold")
    a_.set_xlim(-0.5, 0.6); a_.set_ylim(-0.1, 2.3); a_.set_aspect("equal"); a_.grid(alpha=0.3)
    a_.set_xlabel("x [m]"); a_.set_ylabel("height y [m]")
    a_.set_title(f"{v}\nlowest foot = {lf:.2f} m", color=COL[v], weight="bold")
fig.suptitle("Jump apex: the provided method keeps the feet on the floor; the final result lifts the body off", weight="bold")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "final_apex_compare.png"), dpi=120); plt.close(fig)

# ---------------------------------------------------------------------
# 4) 파이프라인 다이어그램
# ---------------------------------------------------------------------
ARM_FIX = "E9" in FINAL_NAME      # 최종본에 E9 팔 깊이 보정이 들어 있으면 단계 추가
SMOOTH = "E8" in FINAL_NAME       # 최종본에 E8 땅 구간 자세 스무딩이 들어 있으면 단계 추가
NBOX = 5 + int(ARM_FIX) + int(SMOOTH)
XW = 0.2 + 4.9 * NBOX
fig, ax = plt.subplots(figsize=(XW, 9)); ax.set_xlim(0, XW); ax.set_ylim(0, 9); ax.axis("off")


def box(x, y, w, h, title, body, color, tcolor="white", effect=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.25", fc=color, ec="k", lw=1.5))
    ax.text(x + w / 2, y + h - 0.3, title, ha="center", va="top", fontsize=17, weight="bold", color=tcolor)
    ax.text(x + w / 2, y + h - 1.25, body, ha="center", va="top", fontsize=14, color=tcolor, linespacing=1.35)
    if effect:   # 이 단계의 효과(수치)를 상자 아래쪽에
        ax.add_patch(FancyBboxPatch((x + 0.15, y + 0.15), w - 0.3, 1.05, boxstyle="round,pad=0.04,rounding_size=0.15",
                                    fc="white", ec="none", alpha=0.92))
        ax.text(x + w / 2, y + 0.68, effect, ha="center", va="center", fontsize=12.5, color="k", weight="bold",
                linespacing=1.3)


def arrow(x0, y0, x1, y1, text=None, color="k"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=2.5, color=color, mutation_scale=25))
    if text:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2 + 0.2, text, ha="center", fontsize=12, color=color)


S = summary
J = "Quiet-standing head jitter (× raw)"; GR = "Ground pelvis RMSE vs 2D [m]"
Y, H, W = 3.7, 4.6, 4.2
XS = [0.2 + 4.9 * i for i in range(NBOX)]          # 상자 x 위치
n = 1
box(XS[0], Y, W, H, f"{n}. Video → BlazePose", "MediaPipe Pose (complexity 2)\n3D world landmarks\n(pelvis = origin)",
    "#555555", effect="342 frames, 29.97 fps\n0 missing detections")
i = 1
if ARM_FIX:
    n += 1
    box(XS[i], Y, W, H, f"{n}. Arm depth fix (E9)", "hands-together frames (2D)\nwrists: same body-forward depth\n(x, y kept), elbows by 2-bone IK",
        "#7b1fa2", effect=f"wrist crossing {ARM['raw']['cross']:.1f}% → {ARM[FINAL_LABEL]['cross']:.1f}%\n"
                          f"front-back offset {ARM['raw']['fwd']:.1f} → {ARM[FINAL_LABEL]['fwd']:.1f} cm")
    i += 1
if SMOOTH:
    n += 1
    box(XS[i], Y, W, H, f"{n}. Pose smoothing,\nground only (E8)", "Butterworth 6 Hz, filtfilt\nairborne ± 5 fr. untouched\ncosine blend (5 fr.)",
        "#00897b", effect=f"quiet jitter wrists+knees\n×{WK_RATIO['E4']:.2f} → ×{WK_RATIO[FINAL_LABEL]:.2f} (× raw)")
    i += 1
n += 1
box(XS[i], Y, W, H, f"{n}. Provided height\ncorrection", "y −= min(L toe, R toe)\nper frame, clamp ≥ 0",
    COL["target (provided)"], effect=f"ground RMSE {S.loc[GR, 'raw']} → {S.loc[GR, 'target (provided)']} m\n"
                                     f"but jump lost (apex {RISE['target (provided)'].mean():.2f} m)")
i += 1; n += 1
X_JUMP = XS[i]
box(XS[i], Y, W, H, f"{n}. Jump recovery (E2–E3)", "ballistic parabola on pelvis\nt0/t1: 2D foot crosses 0.69 cm\n(sub-frame), g = 8.16",
    COL["E3 jump recovery"], effect=f"apex {RISE['target (provided)'].mean():.2f} → {RISE['E3 jump recovery'].mean():.2f} m "
                                    f"(2D {rise_2d.mean():.2f})\nair foot RMSE 0.29 → 0.02 m")
i += 1; n += 1
box(XS[i], Y, W, H, f"{n}. foot_y low-pass (E4)", "Savitzky–Golay, order 3\n7 frames, per ground segment\nfloor-safe: min(filtered, raw)",
    COL[FINAL_LABEL], effect=f"quiet head jitter (y)\n{S.loc[J, 'E3 jump recovery']} → ×{HEAD_E4:.2f}")
i += 1; n += 1
box(XS[i], Y, 4.0, H, f"{n}. Output", "refined_final.npy\n(342, 33, 3)\nrefined_final.csv (Unity)", "#333333",
    effect=("0% below floor\nbone change p95 " + f"{BONE_P95:.1f}%") if SMOOTH else "0% below floor\nbone lengths unchanged")
for a in range(len(XS) - 1):
    arrow(XS[a] + W + 0.05, Y + H / 2, XS[a + 1] - 0.05, Y + H / 2)
LBX = XS[1] if ARM_FIX else XS[1]
box(LBX, 0.2, X_JUMP + W - LBX, 2.6, "2D image landmarks → labels (E1)", "prep / ground / airborne per frame, 4 reps; hands-together frames\n"
    "foot clearance & hip height normalized by body size\n(used for t0/t1, arm fix and evaluation)", "#f2f2f2", tcolor="k")
arrow(X_JUMP + W / 2, 2.85, X_JUMP + W / 2, Y - 0.1, color="#555555")
if ARM_FIX:
    arrow(XS[1] + W / 2, 2.85, XS[1] + W / 2, Y - 0.1, color="#555555")
ax.text(XW / 2, 8.85, "Processing pipeline (final)", ha="center", fontsize=22, weight="bold")
fig.savefig(os.path.join(FIG, "final_pipeline.png"), dpi=120, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------------
# 5) 문제·원인·조치 표
# ---------------------------------------------------------------------
tree = pd.DataFrame([
    ["H1", "Jump disappears (raw & provided)", "CONFIRMED", "apex pelvis rise: 2D 0.47 m, raw 0, provided 0.03 m; feet at 0 in 100% airborne frames", "fixed by H7 (jump recovery)"],
    ["H2", "Reference-foot switch makes body jump", "REJECTED", "0 switches (L toe always lower); new issue: R foot floats 6.2 cm", "→ H9"],
    ["H3", "Clamp distorts heels", "REJECTED", "clamped 0.6% of frames, ≤ 0.27 cm", "no action"],
    ["H4", "Ground correction spreads foot jitter", "CONFIRMED", "quiet head jitter ×1.9–×5.0 (noise only ×1.9–2.4)", "→ H8"],
    ["H5", "Missing detections compress time", "REJECTED", "0 / 342 frames missing", "no action"],
    ["H6", "Playback speed wrong (fps = 60)", "CONFIRMED", "video 29.97 fps → played 2× fast", "ADOPTED: read fps from meta"],
    ["H7", "Add vertical offset in airborne frames", "FIX WORKS", "airborne foot RMSE 0.30 → 0.02 m, ground unchanged", "ADOPTED: ballistic parabola"],
    ["H8", "Low-pass foot_y only", "PARTLY", "head jitter ×2.08 → ×1.64 (goal ×1.2 not met: head/toe noise independent)", "ADOPTED: SG o3 w7, floor-safe"],
    ["H9", "Change ground reference (R foot float)", "CAUSE FOUND", "foot-plane 'tilt' 12.3° is not the camera (background −0.8°): BlazePose L/R foot bias", "NOT ADOPTED"],
    ["H10", "Bone-length constraint (L upper arm)", "REJECTED", "CV 28% = foreshortening (vis 0.93); z-only fix (H10″) fails: world x-y ≠ 2D (unreachable 37–72%)", "→ H18 (future)"],
    ["H11", "Landing label 1–2 frames early", "REJECTED", "contact onset (2D hip accel) = label −0.36 fr; T +1 frame by interpolation", "ADOPTED: interpolated t0/t1"],
    ["H12", "Why g = 9.81 won in E2", "RESOLVED", "start-point offset + short T compensated; skeleton-scale cause rejected", "ADOPTED: g = 8.16"],
    ["H13", "Landing net Δv half of 2D", "FUTURE", "0.67 vs 1.43 m/s in all 8 configs", "future work"],
    ["H14", "Blend start point target→2D", "FUTURE", "2D start: foot RMSE 0.014 but 5.3 cm jump at takeoff", "future work"],
    ["H15", "z-smoothing before floor leveling", "PARTLY", "jitter ×2.02 → ×1.57, but bones +1.8% and full leveling tilts standing trunk 15.6°", "NOT ADOPTED"],
    ["H16", "E5 looks worse only due to eval axis", "REJECTED", f"camera roll {DECISION['phi_bg']:+.2f}°: corrected axis changes metrics ≤ 1.4 mm; E5 still worse on 3/4", "E4 kept"],
    ["H17", "2-bone IK to plant the right foot", "REJECTED", "near-straight legs: ≤5° knee change fixes only 18% of frames; uncapped up to 43°", "NOT ADOPTED"],
    ["H18", "Arm fix with 2D-consistent x-y", "FUTURE", "2D arms equal (146 px) but world-xy scale L 0.123 vs R 0.179 m/100px", "future work"],
    ["H19", "E5 roll 7.27° = camera roll", "REJECTED", f"background verticals {DECISION['phi_bg']:+.2f}° (4 structures −0.9…+1.0°), horizontals 0.0°, VP pitch ≈3°", f"FINAL = {DECISION['FINAL']}"],
    ["H20", "R foot lifts 2–9 cm in squat", "UNDETERMINED", "2D foot on floor; ρ(z)=0.46 < 0.5 rule; exploratory ρ(knee flexion)=0.52", "future work"],
    ["H22", "Temporal smoothing of the pose (all frames, E7)", "PARTLY",
     (f"{E7D['n_pass']}/{E7D['n_configs']} configs pass; best {E7D['chosen']}: jitter −41%, but apex 0.38 cm lower, air foot +1.3 mm, bones 0.9%"
      if E7D else "not run"),
     "NOT ADOPTED (E4 kept)" if (E7D and not E7D["replace_final"]) else "ADOPTED"],
    ["H22′", "Smooth ground frames only (E8)", "CAUSE CONFIRMED",
     "apex & air foot back to E4, jitter −51%; 11 configs tie, rule undetermined → user chose k5 r5 after seeing results",
     "ADOPTED (user, post-hoc): BW 6 Hz k5 r5" if SMOOTH else "E4 kept (no tie-break in rule)"],
    ["H23", "Arms cross (X) with hands clasped (E9)", "FIX WORKS" if ARM_FIX else "REJECTED",
     "wrist crossing 22.8% → 0.3%, wrist x,y and bone lengths unchanged; elbows move (angle Δ median 14°); variant (c) metric 1 circular",
     "ADOPTED: E9 (c)" if ARM_FIX else "NOT ADOPTED"],
], columns=["ID", "Hypothesis / problem", "Verdict", "Evidence (numbers)", "Action"]).set_index("ID")
tree.to_csv(os.path.join(TAB, "final_problem_tree.csv"), encoding="utf-8-sig")
# 색: 분홍 = 확인된 문제, 회색 = 기각, 노랑 = 부분/원인만, 초록 = 해결책이 효과 있음, 파랑 = 향후 과제
VCOL = {"CONFIRMED": "#fde0dd", "REJECTED": "#e5e5e5", "PARTLY": "#fff3c4", "CAUSE FOUND": "#fff3c4",
        "FUTURE": "#e0ecf8", "RESOLVED": "#d9f0d3", "FIX WORKS": "#d9f0d3", "UNDETERMINED": "#e0ecf8",
        "CAUSE CONFIRMED": "#d9f0d3"}
cells = []
for _, r in tree.iterrows():
    act = "#d9f0d3" if r.Action.startswith("ADOPTED") else ("#fde0dd" if "NOT ADOPTED" in r.Action else "#ffffff")
    cells.append(["#ffffff", VCOL[r.Verdict], "#ffffff", act])
table_figure(tree, os.path.join(FIG, "final_problem_tree.png"),
             "Problems found → cause → action (E0–E9)",
             ["#333333"] * 4, [0.20, 0.09, 0.40, 0.17], row_label_width=0.035, cell_colors=cells, fontsize=14,
             height_per_row=0.55, fig_w=28)

pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(summary.to_string())
