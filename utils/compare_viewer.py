"""5개 버전 비교 뷰어 (viser): raw / 제공 방법 / E4 / E9 / 최종(E9+E8)을 나란히 재생하고, 원본 영상을 옆 패널에 보여준다.

- 팔 색: 왼팔 = 청록(cyan), 오른팔 = 자홍(magenta) → 팔 X자 교차(E9, H23) 확인용
- 시점 버튼(정면 / 옆 / 위): "View target"으로 고른 골격의 그 프레임 몸 방향을 기준으로 카메라를 놓는다
- 바로가기: 점프 최고점(f=152), 스쿼트 바닥(f=217)

실행 (어느 폴더에서든):
    python utils/compare_viewer.py [port]      # 기본 8090 → http://localhost:8090 (기존 영상)
    python utils/compare_viewer.py --base Jump_Squats --dir data/processed/test   # E10 테스트 영상
옵션: --base 파일 이름 앞부분, --dir 결과 폴더, --labels / --video / --meta (생략하면 자동으로 찾음)
필요 파일: <dir>/<base>_{raw,target,refined_e4,refined_e9,refined_final}.npy 중 있는 것 (raw는 필수),
          라벨 csv (없으면 상태 표시·바로가기 생략), 원본 영상(없으면 영상 패널 생략)
바로가기: 라벨에서 회차별 최고점(공중 구간에서 2D 골반이 가장 높은 프레임)과 스쿼트 최저점(이륙 전 가장 낮은 프레임)을 찾는다.
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd
import viser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "How_to_Do_Squat_Jumps_(Full_Depth)"


def _first(*paths):
    return next((p for p in paths if p and os.path.exists(p)), None)


_ap = argparse.ArgumentParser()
_ap.add_argument("port", nargs="?", type=int, default=8090)
_ap.add_argument("--base", default=NAME)
_ap.add_argument("--dir", default=os.path.join(ROOT, "data", "processed"))
_ap.add_argument("--port", dest="port_opt", type=int, help="port (위치 인자 대신)")
_ap.add_argument("--labels"); _ap.add_argument("--video"); _ap.add_argument("--meta")
ARGS = _ap.parse_args()
if ARGS.port_opt:
    ARGS.port = ARGS.port_opt
PROC = ARGS.dir if os.path.isabs(ARGS.dir) else os.path.join(ROOT, ARGS.dir)
BASE = os.path.join(PROC, ARGS.base)
LABELS = _first(ARGS.labels, f"{BASE}_labels.csv",
                os.path.join(ROOT, "data", "output", "tables", "e1_frame_labels.csv") if ARGS.base == NAME else None)
VIDEO = _first(ARGS.video, os.path.join(ROOT, "data", "raw_videos", f"{ARGS.base}.mp4"),
               os.path.join(ROOT, "data", "raw_videos", "test", f"{ARGS.base}.mp4"))
META = _first(ARGS.meta, os.path.join(ROOT, "data", "raw_keypoints", f"{ARGS.base}_meta.json"),
              os.path.join(ROOT, "data", "test_keypoints", f"{ARGS.base}_meta.json"))

PORT = ARGS.port
FPS = float(json.load(open(META, encoding="utf-8"))["fps"]) if META else 29.97002997

BODY = [
    (11, 12), (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (28, 30), (30, 32), (27, 31), (28, 32),
    (0, 11), (0, 12),
]
L_ARM = [(11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19)]
R_ARM = [(12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20)]
L_COL, R_COL = (0.0, 0.80, 0.90), (0.90, 0.15, 0.80)

VERSIONS = [
    ("1. raw (BlazePose)", f"{BASE}_raw.npy", (0.85, 0.25, 0.25)),
    ("2. provided method", f"{BASE}_target.npy", (0.55, 0.55, 0.55)),
    ("3. E4 (jump recovery)", f"{BASE}_refined_e4.npy", (0.15, 0.45, 0.85)),
    ("4. E9 (+ arm depth fix)", f"{BASE}_refined_e9.npy", (0.85, 0.50, 0.05)),
    ("5. FINAL (arm fix + smoothing)", f"{BASE}_refined_final.npy", (0.20, 0.65, 0.25)),
]
if not os.path.exists(VERSIONS[0][1]):
    sys.exit(f"missing {VERSIONS[0][1]} (run scripts/run_all.py or scripts/exp_j_generalization.py first)")
skipped = [n for n, p, _ in VERSIONS if not os.path.exists(p)]
VERSIONS = [v for v in VERSIONS if os.path.exists(v[1])]      # 있는 버전만 (테스트 영상: raw / provided / FINAL)
if skipped:
    print("not found, skipped:", ", ".join(skipped))

MID = (len(VERSIONS) - 1) / 2
SPACING = 1.1

seqs = [np.load(p) for _, p, _ in VERSIONS]
T = seqs[0].shape[0]
JUMPS = {}   # rep → (apex frame, squat bottom frame), 라벨에서 자동으로 찾음
if LABELS:
    labels = pd.read_csv(LABELS)
    state, rep = labels["state"].tolist(), labels["rep"].tolist()
    hh = labels["hip_height_m"].values
    for r in sorted(set(rep) - {0}):
        fr_r = np.flatnonzero(labels["rep"].values == r)
        air_r = fr_r[labels["state"].values[fr_r] == "airborne"]
        if len(air_r):
            pre = fr_r[fr_r < air_r[0]]
            JUMPS[r] = (int(air_r[np.argmax(hh[air_r])]), int(pre[np.argmin(hh[pre])]) if len(pre) else int(air_r[0]))
else:
    state, rep = ["-"] * T, [0] * T

server = viser.ViserServer(port=PORT, verbose=False)
server.scene.set_up_direction("+y")

# floor grid (y = 0)
xs = np.arange(-1.0, len(VERSIONS) * SPACING + 0.01, 0.2) - SPACING * MID
zs = np.arange(-1.0, 1.01, 0.2)
grid = [[[x, 0, zs[0]], [x, 0, zs[-1]]] for x in xs] + [[[xs[0], 0, z], [xs[-1], 0, z]] for z in zs]
grid = np.array(grid)
server.scene.add_line_segments("/floor", points=grid, colors=np.full((len(grid), 2, 3), 0.8), line_width=1.5)


def segs(p, conn):
    return np.array([[p[a], p[b]] for a, b in conn])


handles = []
for i, (name, _, color) in enumerate(VERSIONS):
    dx = (i - MID) * SPACING
    h = dict(dx=dx)
    h["pts"] = server.scene.add_point_cloud(f"/v{i}/pts", points=np.zeros((33, 3)),
                                            colors=np.tile(color, (33, 1)), point_size=0.03)
    h["body"] = server.scene.add_line_segments(f"/v{i}/body", points=np.zeros((len(BODY), 2, 3)),
                                               colors=np.tile(color, (len(BODY), 2, 1)), line_width=4.0)
    h["larm"] = server.scene.add_line_segments(f"/v{i}/larm", points=np.zeros((len(L_ARM), 2, 3)),
                                               colors=np.tile(L_COL, (len(L_ARM), 2, 1)), line_width=5.0)
    h["rarm"] = server.scene.add_line_segments(f"/v{i}/rarm", points=np.zeros((len(R_ARM), 2, 3)),
                                               colors=np.tile(R_COL, (len(R_ARM), 2, 1)), line_width=5.0)
    server.scene.add_label(f"/v{i}/label", text=name, position=(dx, -0.15, 0.0))
    handles.append(h)

# original video frames (downscaled) shown in the side panel
frames = []
if VIDEO and os.path.exists(VIDEO):   # 영상이 없으면(저장소에는 mp4 없음) 영상 패널 없이 골격만 재생
    cap = cv2.VideoCapture(VIDEO)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(cv2.resize(fr, (216, 384)), cv2.COLOR_BGR2RGB))
    cap.release()

info = server.gui.add_markdown("")
server.gui.add_markdown("arms: **cyan = LEFT**, **magenta = RIGHT**")
video = server.gui.add_image(frames[0], label="original video", format="jpeg") if frames else None
slider = server.gui.add_slider("Frame", min=0, max=T - 1, step=1, initial_value=0)
playing = server.gui.add_checkbox("Play", initial_value=True)
speed = server.gui.add_slider("Speed", min=0.1, max=2.0, step=0.1, initial_value=1.0)
if JUMPS:
    rep_dd = server.gui.add_dropdown("Rep", options=[str(r) for r in JUMPS], initial_value=str(2 if 2 in JUMPS else min(JUMPS)))
    jump_btn = server.gui.add_button("Go to jump apex (selected rep)")
    squat_btn = server.gui.add_button("Go to squat bottom (selected rep)")

    @jump_btn.on_click
    def _(_):
        playing.value = False
        slider.value = JUMPS[int(rep_dd.value)][0]

    @squat_btn.on_click
    def _(_):
        playing.value = False
        slider.value = JUMPS[int(rep_dd.value)][1]
focus = server.gui.add_dropdown("View target", options=[v[0] for v in VERSIONS], initial_value=VERSIONS[-1][0])
front_btn = server.gui.add_button("Front view (body)")
side_btn = server.gui.add_button("Side view (from body's right)")
top_btn = server.gui.add_button("Top view")
all_btn = server.gui.add_button("Overview (all)")


def body_axes(p):
    """horizontal forward / right unit vectors and chest point of one frame (33, 3)."""
    sh = (p[11] + p[12]) / 2
    right = p[12] - p[11]
    right[1] = 0
    right /= np.linalg.norm(right) + 1e-9
    fwd = np.cross(np.array([0.0, 1.0, 0.0]), right)
    if np.dot(p[0] - sh, fwd) < 0:
        fwd = -fwd
    return sh, fwd, right


def set_camera(pos, target):
    for client in server.get_clients().values():
        client.camera.look_at = tuple(target)
        client.camera.position = tuple(pos)


def view(kind):
    i = [v[0] for v in VERSIONS].index(focus.value)
    p = seqs[i][int(slider.value)].copy()
    p[:, 0] += handles[i]["dx"]
    chest, fwd, right = body_axes(p)
    target = chest - np.array([0.0, 0.15, 0.0])
    if kind == "front":
        set_camera(target + fwd * 1.6, target)
    elif kind == "side":
        set_camera(target + right * 1.6, target)
    else:
        set_camera(target + np.array([0.0, 1.8, 0.0]) + fwd * 0.05, target)


front_btn.on_click(lambda _: view("front"))
side_btn.on_click(lambda _: view("side"))
top_btn.on_click(lambda _: view("top"))


@all_btn.on_click
def _(_):
    set_camera(np.array([0.0, 1.6, 4.5]), np.array([0.0, 0.7, 0.0]))


def draw(f):
    for h, seq in zip(handles, seqs):
        p = seq[f].copy()
        p[:, 0] += h["dx"]
        h["pts"].points = p
        h["body"].points = segs(p, BODY)
        h["larm"].points = segs(p, L_ARM)
        h["rarm"].points = segs(p, R_ARM)
    if video is not None and f < len(frames):
        video.image = frames[f]
    r = f"rep {rep[f]}" if rep[f] else "-"
    info.content = f"**frame {f} / {T - 1}**  ·  t = {f / FPS:.2f} s  ·  state: **{state[f]}**  ·  {r}"


if __name__ == "__main__":
    print(f"Open http://localhost:{PORT}")
    last = -1
    while True:
        if playing.value:
            slider.value = (slider.value + 1) % T
        f = int(slider.value)
        if f != last:
            draw(f)
            last = f
        time.sleep(1.0 / (FPS * speed.value))
