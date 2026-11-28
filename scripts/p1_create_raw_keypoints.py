# scripts/download_and_extract.py
#
# Output: data/raw_keypoints/<name>.npz
#   data          (N_det*33, 6)  [frame, landmark, x, y, z, visibility]
#                 - 기존 형식 그대로 (p1_2, p2 호환). 검출된 프레임만 포함, frame = 원본 프레임 번호
#                 - 3D world 좌표 (m, 원점 = 골반 중심, y는 위쪽이 +)
#   world         (T, 33, 4)     [x, y, z, visibility]  전체 프레임, 미검출 프레임은 NaN
#   image         (T, 33, 3)     [u_px, v_px, visibility] 2D 이미지 좌표(픽셀), 미검출 프레임은 NaN
#                 - u: 왼쪽→오른쪽, v: 위→아래 (이미지 좌표계 그대로, 뒤집지 않음)
#   detected      (T,)  bool     프레임별 검출 여부
#   timestamps_ms (T,)  float    프레임별 영상 시간 (ms)
#   fps, width, height, n_frames, n_frames_reported, n_detected   (scalar)
# Output: data/raw_keypoints/<name>_meta.json  (위 scalar 메타정보 + url, stream 정보)

import os
import re
import sys
import json
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

N_LANDMARKS = 33

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def _safe_filename(title):
    # Windows 파일명에 쓸 수 없는 문자 제거
    name = title.replace(" ", "_")
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    return name.strip("._") or "video"


def download_youtube(url, video_dir=RAW_VIDEO_DIR):
    yt = YouTube(url)
    name = _safe_filename(yt.title)
    os.makedirs(video_dir, exist_ok=True)
    filepath = os.path.join(video_dir, f"{name}.mp4")

    # 가장 해상도 높은 progressive(영상+음성 한 파일) mp4
    stream = (yt.streams
              .filter(progressive=True, file_extension="mp4")
              .order_by("resolution").desc().first())
    if stream is None:
        # progressive가 없으면 video-only mp4 중 최고 해상도 (포즈 추출엔 음성 불필요)
        stream = (yt.streams
                  .filter(only_video=True, file_extension="mp4")
                  .order_by("resolution").desc().first())
    stream_info = {
        "itag": stream.itag,
        "resolution": stream.resolution,
        "fps": getattr(stream, "fps", None),
        "progressive": stream.is_progressive,
    }
    print(f"🎞  Stream: {stream_info}")

    if os.path.exists(filepath):
        print(f"🎬 Already downloaded → {filepath}")
    else:
        stream.download(output_path=video_dir, filename=f"{name}.mp4")
        print(f"🎬 Downloaded → {filepath}")
    return filepath, name, stream_info


def extract_3d_keypoints(video_path, dir_path=RAW_KEYPOINT_DIR, name="Data", extra_meta=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 컨테이너 헤더 값 (부정확할 수 있음)

    world_frames = []   # 프레임별 (33,4)
    image_frames = []   # 프레임별 (33,3)
    detected = []
    timestamps_ms = []

    pbar = tqdm(total=n_frames_reported, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        timestamps_ms.append(cap.get(cv2.CAP_PROP_POS_MSEC))

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        world = np.full((N_LANDMARKS, 4), np.nan)
        image = np.full((N_LANDMARKS, 3), np.nan)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                world[i] = [lm.x, -lm.y, lm.z, lm.visibility]   # flip y for unity-like coords
        if res.pose_landmarks:
            for i, lm in enumerate(res.pose_landmarks.landmark):
                # normalized [0,1] → pixel (화면 밖이면 범위를 벗어날 수 있음)
                image[i] = [lm.x * width, lm.y * height, lm.visibility]

        is_det = bool(res.pose_world_landmarks)
        detected.append(is_det)
        world_frames.append(world)
        image_frames.append(image)

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    world_all = np.stack(world_frames) if world_frames else np.empty((0, N_LANDMARKS, 4))
    image_all = np.stack(image_frames) if image_frames else np.empty((0, N_LANDMARKS, 3))
    detected = np.array(detected, dtype=bool)
    timestamps_ms = np.array(timestamps_ms, dtype=float)
    n_frames = len(detected)

    # 기존 형식 (N_det*33, 6): 검출된 프레임만 → p1_2 / p2 그대로 호환
    det_idx = np.flatnonzero(detected)
    rows = []
    for f in det_idx:
        for i in range(N_LANDMARKS):
            x, y, z, v = world_all[f, i]
            rows.append({"frame": int(f), "landmark": i, "x": x, "y": y, "z": z, "visibility": v})
    df = pd.DataFrame(rows, columns=["frame", "landmark", "x", "y", "z", "visibility"])

    meta = {
        "video_path": os.path.relpath(video_path, ROOT),
        "fps": fps,
        "width": width,
        "height": height,
        "n_frames": n_frames,                    # 실제로 읽은 프레임 수
        "n_frames_reported": n_frames_reported,  # 영상 헤더의 프레임 수
        "n_detected": int(detected.sum()),
        "n_missing": int(n_frames - detected.sum()),
        "duration_s": n_frames / fps if fps > 0 else None,
    }
    if extra_meta:
        meta.update(extra_meta)

    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(
        out_path,
        data=df.to_numpy(),
        world=world_all,
        image=image_all,
        detected=detected,
        timestamps_ms=timestamps_ms,
        fps=fps, width=width, height=height,
        n_frames=n_frames, n_frames_reported=n_frames_reported,
        n_detected=int(detected.sum()),
    )
    meta_path = os.path.join(dir_path, f"{name}_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f"📌 Saved 3D keypoints → {out_path}")
    print(f"📝 Saved meta → {meta_path}")
    print(f"   frames={n_frames} (header {n_frames_reported}), detected={meta['n_detected']}, "
          f"missing={meta['n_missing']}, fps={fps:.3f}, size={width}x{height}")
    return meta


def main():
    # url_list=["https://youtube.com/shorts/fNvA0dU5fZM?si=FFBbj_IprAQ4S_fs",
    # "https://youtube.com/shorts/rCECyHdKGnA?si=CQ_qbTmh2p0k3oJ3",
    # "https://youtube.com/shorts/GX6Tl9KtQgE?si=hNApdx7ZNOY_U0su",
    # 'https://youtube.com/shorts/Xuzazm0VAik?si=2ugZmNk6XtKHCkxe',
    # "https://youtube.com/shorts/Z5IKezdRTKU?si=n7hRZHvkP2Z809hy",
    # "https://youtube.com/shorts/-XgnHvuScP8?si=yxnOz7JfpsjHnv7q"]
    # url_list = ["https://youtube.com/shorts/vl8sBA0oIYU?si=4qZn3gt-5u2hs2YY",
    #             "https://youtube.com/shorts/xXNFSn_GU7Y?si=xh9T-XFXJxbsSA5I",
    #             "https://youtube.com/shorts/cakv_6_PTBA?si=gqxtP8QKsfpJGsoY",
    #             "https://youtube.com/shorts/N62KmR7zN0A?si=vstkCnOmTsC60D1x",
    #             "https://youtube.com/shorts/3tvVRaFbKKE?si=afZR4ymGQJWGhvRQ"
    #             ]
    #url_list=["https://youtube.com/shorts/ogufY7Ak7dU?si=QnjmZOwAR0nAhRn-"]
    # url_list=["https://youtube.com/shorts/-5LhNSMBrEs?si=2QPPzJ2rRr5jDduz",
    #           "https://youtube.com/shorts/bT2iY8IjEU0?si=oeAC9nITvjEihN4N",
    #           "https://youtube.com/shorts/pILmKQe5V94?si=NxizuiMq1_wAk0oW"]
    # url_list=["https://youtube.com/shorts/636IhyuvN-4?si=mbA9cwv1UcDXlG-_",
    #           "https://youtube.com/shorts/4Ntle88WdKU?si=CaS2ZVKJzPsHAEHr",
    #           "https://youtube.com/shorts/p8eMhRdeX4g?si=Rn84gSdaR0aLualY",]
    # url_list=["https://youtube.com/shorts/ATYX9LAbpdY?si=ZYhnxaaltSJROsCA"]
    url_list = ["https://youtube.com/shorts/uLu-_zD6gD0"]   # 점프 스쿼트 (고정 카메라, 전신)

    # E10: --test 이면 data/test_keypoints/ (영상은 data/raw_videos/test/)에 저장해 기존 데이터와 섞이지 않게 한다.
    #      --url 로 URL을 직접 줄 수 있다. 인자가 없으면 위 url_list → data/raw_keypoints/ (기존 동작 그대로)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="결과를 data/test_keypoints/ 에 저장 (RAW_TEST_DIR)")
    ap.add_argument("--url", nargs="+", help="처리할 YouTube URL (생략하면 코드의 url_list)")
    args = ap.parse_args()
    if args.url:
        url_list = args.url
    out_dir = RAW_TEST_DIR if args.test else RAW_KEYPOINT_DIR
    video_dir = os.path.join(RAW_VIDEO_DIR, "test") if args.test else RAW_VIDEO_DIR
    os.makedirs(out_dir, exist_ok=True)

    for url in url_list:
        video_path, name, stream_info = download_youtube(url, video_dir)
        extract_3d_keypoints(video_path, out_dir, name,
                             extra_meta={"url": url, "stream": stream_info})
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    main()
