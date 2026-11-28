"""E0 검증: 추출 결과(영상/npz/2D 좌표/p1_2 파이프라인)를 독립적으로 확인한다.

실행 (프로젝트 루트에서):
    python scripts/e0_verify_extraction.py
출력:
    data/output/tables/e0_verification.csv
    data/output/figures/e0_2d_overlay.png
"""
import os
import sys
import json
import subprocess
import tempfile

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"
VIDEO = os.path.join(ROOT, "data", "raw_videos", f"{NAME}.mp4")
NPZ = os.path.join(ROOT, "data", "raw_keypoints", f"{NAME}.npz")
TAB_DIR = os.path.join(ROOT, "data", "output", "tables")
FIG_DIR = os.path.join(ROOT, "data", "output", "figures")
os.makedirs(TAB_DIR, exist_ok=True)
os.makedirs(FIG_DIR, exist_ok=True)

rows = []  # (check, item, value, expected, pass)


def record(check, item, value, expected="", ok=None):
    rows.append({"check": check, "item": item, "value": value, "expected": expected,
                 "pass": "" if ok is None else ("PASS" if ok else "FAIL")})
    flag = "" if ok is None else ("  [PASS]" if ok else "  [FAIL]")
    print(f"[{check}] {item}: {value}" + (f"  (expected {expected})" if expected != "" else "") + flag)


# ------------------------------------------------------------------
# 1) 영상 정보: ffprobe(독립) vs OpenCV vs meta.json
# ------------------------------------------------------------------
ffprobe = os.path.join(os.path.dirname(sys.executable), "Library", "bin", "ffprobe.exe")
if not os.path.exists(ffprobe):
    ffprobe = "ffprobe"
out = subprocess.run(
    [ffprobe, "-v", "error", "-count_frames", "-show_streams", "-show_format", "-of", "json", VIDEO],
    capture_output=True, text=True, encoding="utf-8", check=True).stdout
probe = json.loads(out)
vstreams = [s for s in probe["streams"] if s["codec_type"] == "video"]
astreams = [s for s in probe["streams"] if s["codec_type"] == "audio"]
vs = vstreams[0]
num, den = map(int, vs["avg_frame_rate"].split("/"))
ff_fps = num / den
ff_frames = int(vs["nb_read_frames"])
ff_dur = float(probe["format"]["duration"])

cap = cv2.VideoCapture(VIDEO)
cv_w, cv_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cv_fps = cap.get(cv2.CAP_PROP_FPS)
cv_n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cap.release()
meta = json.load(open(NPZ.replace(".npz", "_meta.json"), encoding="utf-8"))

record(1, "codec / audio streams", f"{vs['codec_name']} / {len(astreams)}")
record(1, "resolution (ffprobe)", f"{vs['width']}x{vs['height']}", f"{cv_w}x{cv_h} (cv2)",
       (vs["width"], vs["height"]) == (cv_w, cv_h) == (meta["width"], meta["height"]))
record(1, "fps (ffprobe avg_frame_rate)", f"{ff_fps:.4f} ({vs['avg_frame_rate']})", f"{cv_fps:.4f} (cv2)",
       abs(ff_fps - cv_fps) < 1e-3 and abs(ff_fps - meta["fps"]) < 1e-3)
record(1, "duration s (ffprobe format)", f"{ff_dur:.3f}", f"{ff_frames / ff_fps:.3f} (frames/fps)")
record(1, "total frames (ffprobe decoded)", ff_frames, f"{cv_n} (cv2 header), {meta['n_frames']} (meta read)",
       ff_frames == cv_n == meta["n_frames"])

# ------------------------------------------------------------------
# 2) npz 키 / shape / 프레임 수
# ------------------------------------------------------------------
z = np.load(NPZ, allow_pickle=True)
T = int(z["n_frames"])
data = z["data"]
record(2, "npz keys", ", ".join(z.files))
record(2, "data shape", str(data.shape), f"({T}*33, 6) = ({T * 33}, 6)", data.shape == (T * 33, 6))
uniq = np.unique(data[:, 0]).astype(int)
record(2, "unique frames in data", len(uniq), ff_frames, len(uniq) == ff_frames)
record(2, "frame ids contiguous 0..T-1", f"{uniq.min()}..{uniq.max()}", f"0..{ff_frames - 1}",
       np.array_equal(uniq, np.arange(ff_frames)))
per_frame = pd.Series(data[:, 0]).value_counts()
record(2, "landmarks per frame (min/max)", f"{per_frame.min()}/{per_frame.max()}", "33/33",
       per_frame.min() == per_frame.max() == 33)
record(2, "world / image shape", f"{z['world'].shape} / {z['image'].shape}",
       f"({T}, 33, 4) / ({T}, 33, 3)",
       z["world"].shape == (T, 33, 4) and z["image"].shape == (T, 33, 3))

# ------------------------------------------------------------------
# 3) 검출 실패(NaN) 프레임
# ------------------------------------------------------------------
nan_world = np.flatnonzero(np.isnan(z["world"]).any(axis=(1, 2)))
nan_image = np.flatnonzero(np.isnan(z["image"]).any(axis=(1, 2)))
not_det = np.flatnonzero(~z["detected"])
record(3, "NaN frames in world", nan_world.tolist(), "[]", len(nan_world) == 0)
record(3, "NaN frames in image", nan_image.tolist(), "[]", len(nan_image) == 0)
record(3, "detected==False frames", not_det.tolist(), "[]", len(not_det) == 0)
record(3, "NaN count in data", int(np.isnan(data).sum()), 0, np.isnan(data).sum() == 0)

# ------------------------------------------------------------------
# 4) 2D 좌표 범위 (픽셀 단위인지)
# ------------------------------------------------------------------
img = z["image"]
W, H = int(z["width"]), int(z["height"])
u, v = img[..., 0], img[..., 1]
record(4, "u (x) min/max px", f"{np.nanmin(u):.1f} / {np.nanmax(u):.1f}", f"0..{W}",
       0 <= np.nanmin(u) and np.nanmax(u) <= W)
record(4, "v (y) min/max px", f"{np.nanmin(v):.1f} / {np.nanmax(v):.1f}", f"0..{H}",
       0 <= np.nanmin(v) and np.nanmax(v) <= H)
record(4, "values > 1.5 (i.e. not normalized)", f"{(img[..., :2] > 1.5).mean() * 100:.1f}%", "100%",
       (img[..., :2] > 1.5).all())
# 픽셀 단위 교차 확인: 3D 어깨폭(m)과 2D 어깨폭(px)의 비율이 몸 크기 대비 합리적인지
sh3 = np.linalg.norm(z["world"][:, 11, :3] - z["world"][:, 12, :3], axis=1)
sh2 = np.linalg.norm(img[:, 11, :2] - img[:, 12, :2], axis=1)
record(4, "shoulder width 3D m / 2D px (median)", f"{np.median(sh3):.3f} m / {np.median(sh2):.1f} px")

# 시각적 확인: 원본 프레임 위에 2D 관절을 겹쳐 그림
from utils.viser_test import POSE_CONNECTIONS
hip_v = (img[:, 23, 1] + img[:, 24, 1]) / 2
picks = {"first (f=0)": 0,
         f"hip lowest on screen = jump top (f={int(np.argmin(hip_v))})": int(np.argmin(hip_v)),
         f"hip highest v = squat bottom (f={int(np.argmax(hip_v))})": int(np.argmax(hip_v)),
         f"last (f={T - 1})": T - 1}
cap = cv2.VideoCapture(VIDEO)
fig, axes = plt.subplots(1, len(picks), figsize=(4 * len(picks), 7.5))
for ax, (title, f) in zip(axes, picks.items()):
    cap.set(cv2.CAP_PROP_POS_FRAMES, f)
    ok, frame = cap.read()
    ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    p = img[f]
    for a, b in POSE_CONNECTIONS:
        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color="#f5c518", lw=2)
    ax.scatter(p[:, 0], p[:, 1], s=10, c="#1fa2ff", zorder=3)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
cap.release()
fig.suptitle("E0: 2D landmarks (pixel coords) overlaid on video frames", fontsize=11)
fig.tight_layout()
fig_path = os.path.join(FIG_DIR, "e0_2d_overlay.png")
fig.savefig(fig_path, dpi=110)
plt.close(fig)
record(4, "overlay figure", os.path.relpath(fig_path, ROOT))

# ------------------------------------------------------------------
# 5) p1_2_post_processing.main() 실행 (viser 재생만 stub 처리)
# ------------------------------------------------------------------
import scripts.p1_2_post_processing as p12


class _NoViser:
    def __init__(self, *a, **k):
        pass

    def play_sequence(self, seq):
        print(f"   (viser stub) play_sequence called with shape {seq.shape}")


p12.PoseViser = _NoViser
cwd = os.getcwd()
os.chdir(ROOT)   # main()이 ./data/processed 상대경로를 사용
try:
    p12.main()
    err = ""
except Exception as e:  # noqa
    err = f"{type(e).__name__}: {e}"
finally:
    os.chdir(cwd)
record(5, "p1_2 main() error", err or "none", "none", err == "")

proc = os.path.join(ROOT, "data", "processed")
raw_npy = np.load(os.path.join(proc, f"{NAME}_raw.npy"))
tgt_npy = np.load(os.path.join(proc, f"{NAME}_target.npy"))
record(5, "raw.npy shape / NaN", f"{raw_npy.shape} / {int(np.isnan(raw_npy).sum())}", f"({T}, 33, 3) / 0",
       raw_npy.shape == (T, 33, 3) and not np.isnan(raw_npy).any())
record(5, "target.npy shape / NaN", f"{tgt_npy.shape} / {int(np.isnan(tgt_npy).sum())}", f"({T}, 33, 3) / 0",
       tgt_npy.shape == (T, 33, 3) and not np.isnan(tgt_npy).any())

csv_path = os.path.join(proc, f"{NAME}_target.csv")
csv_str = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
n_empty = int((csv_str == "").sum().sum())
n_nan_txt = int(csv_str.isin(["nan", "NaN", "inf", "-inf"]).sum().sum())
record(5, "CSV rows x cols", f"{csv_str.shape[0]} x {csv_str.shape[1]}", f"{T * 33} x 6",
       csv_str.shape == (T * 33, 6))
record(5, "CSV empty cells / 'nan' text", f"{n_empty} / {n_nan_txt}", "0 / 0", n_empty == 0 and n_nan_txt == 0)

# 가상 시나리오: 만약 NaN 프레임이 target 함수에 들어간다면? (이번 영상은 해당 없음, 견고성 점검)
fake = raw_npy.copy()
fake[100] = np.nan
fake_t = p12.create_height_corrected_target(fake)
nan_frames_after = np.flatnonzero(np.isnan(fake_t).any(axis=(1, 2))).tolist()
with tempfile.TemporaryDirectory() as td:
    fp = os.path.join(td, "fake.csv")
    p12.export_unity_csv(fake_t, fp)
    fake_csv = pd.read_csv(fp, dtype=str, keep_default_na=False)
    fake_empty = int((fake_csv == "").sum().sum())
record(5, "[what-if] NaN frame 100 -> NaN frames after target", nan_frames_after, "[100] (no spread)",
       nan_frames_after == [100])
record(5, "[what-if] CSV empty cells from that frame", fake_empty, "33*3 = 99")

# ------------------------------------------------------------------
# 6) MediaPipe 설정: 원본과 비교
# ------------------------------------------------------------------
ORIGINAL = {"static_image_mode": "False", "model_complexity": "2", "smooth_landmarks": "True",
            "enable_segmentation": "False", "min_detection_confidence": "0.5",
            "min_tracking_confidence": "0.5"}
import re
src = open(os.path.join(ROOT, "scripts", "p1_create_raw_keypoints.py"), encoding="utf-8").read()
block = re.search(r"mp_pose\.Pose\((.*?)\)", src, re.S).group(1)
current = dict(re.findall(r"(\w+)\s*=\s*([\w.]+)", block))
for k, v0 in ORIGINAL.items():
    record(6, k, current.get(k), v0, current.get(k) == v0)
record(6, "y flip (-lm.y) kept", "-lm.y" in src, True, "-lm.y" in src)

# ------------------------------------------------------------------
out_csv = os.path.join(TAB_DIR, "e0_verification.csv")
pd.DataFrame(rows).to_csv(out_csv, index=False, encoding="utf-8")
n_fail = sum(r["pass"] == "FAIL" for r in rows)
print(f"\nSaved table → {os.path.relpath(out_csv, ROOT)}   FAIL count: {n_fail}")
