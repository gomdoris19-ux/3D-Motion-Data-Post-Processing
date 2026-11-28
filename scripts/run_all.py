"""전체 실행 스크립트: 추출 → 제공 후처리 → (실험 E0–E9) → 최종 파이프라인 → 그림·표·Unity CSV.

사용법 (어느 폴더에서든):
    python scripts/run_all.py                 # 제공 후처리 + 최종 (기본, 1분 안팎)
    python scripts/run_all.py --experiments   # E0–E9 실험을 모두 다시 실행한 뒤 최종 (오래 걸림, 실험 표·그림을 덮어씀)
    python scripts/run_all.py --extract       # 영상 다운로드 + BlazePose 추출부터 (인터넷 필요)
    python scripts/run_all.py --list          # 단계 목록만 출력

단계
  1. extract     scripts/p1_create_raw_keypoints.py  → data/raw_keypoints/<base>.npz, _meta.json  (--extract)
  2. provided    제공 코드와 같은 처리 (p1_2_post_processing.main에서 viser 재생만 뺀 것)
                 → data/processed/<base>_raw.npy, _target.npy, _target.csv
  3. experiments E0–E9 스크립트 (--experiments). E1 라벨(e1_*.csv)과 E6·E7 판정 파일은 최종 단계에 필요하다.
                 E6–E9 스크립트는 실행 시 refined_final / final_decision.json을 자기 판정으로 덮어쓰므로,
                 최종 단계(final_build)를 반드시 그 뒤에 실행한다.
  4. final       final_build.py   → refined_e9b = refined_final (E9 (c) 팔 보정 → E8 땅 구간 스무딩 → E4 refine)
                 final_compare.py → PPT 그림·표
                 export_raw_csv.py, unity_checks.py → Unity용 raw CSV, Unity 보조 계산
"""
import argparse
import glob
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
TAB = os.path.join(ROOT, "data", "output", "tables")
RAW_KP = os.path.join(ROOT, "data", "raw_keypoints")
PROC = os.path.join(ROOT, "data", "processed")

EXPERIMENTS = [
    ("E0", "e0_verify_extraction.py"),
    ("E1", "exp_a_problem_analysis.py"),
    ("E1 보완", "exp_a_supplement.py"),
    ("E2", "exp_b_jump_recovery.py"),
    ("E3", "exp_c_contact_timing.py"),
    ("E4", "exp_d_ground_refine.py"),
    ("E5", "exp_e_pose_fix.py"),
    ("E6", "exp_f_camera_roll.py"),
    ("E7", "exp_g_pose_smoothing.py"),
    ("E7 보완", "e7_bone_metric_check.py"),
    ("E8", "exp_h_ground_only_smoothing.py"),
    ("E9", "exp_i_arm_depth.py"),
]
FINAL = [
    ("최종 생성", "final_build.py"),
    ("PPT 그림·표", "final_compare.py"),
    ("Unity raw CSV", "export_raw_csv.py"),
    ("Unity 보조 계산", "unity_checks.py"),
    ("재현 확인", "verify_reproduction.py"),
]
# 최종 단계가 읽는 실험 산출물
FINAL_NEEDS = ["e1_frame_labels.csv", "e1_reps.csv", "e1_summary.json", "e6_decision.json", "e7_decision.json"]


def run_script(label, name):
    path = os.path.join(ROOT, "scripts", name)
    if not os.path.exists(path):  # 실험 스크립트는 experiments/ 폴더에 있다
        path = os.path.join(ROOT, "experiments", name)
    print(f"\n=== [{label}] {name} ===", flush=True)
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, path], cwd=ROOT, env=env)
    if r.returncode != 0:
        sys.exit(f"[{label}] {name} failed (exit {r.returncode})")
    print(f"--- [{label}] done in {time.time() - t0:.1f} s", flush=True)


def run_provided():
    """제공 코드(p1_2_post_processing.main)와 같은 저장. 마지막 viser 재생은 하지 않는다."""
    import numpy as np
    from scripts.p1_2_post_processing import load_raw_keypoints, create_height_corrected_target, export_unity_csv
    paths = sorted(glob.glob(os.path.join(glob.escape(RAW_KP), "*.npz")))  # 폴더 이름에 [ ]가 있어도 동작하도록
    if not paths:
        sys.exit("data/raw_keypoints/*.npz 가 없습니다. --extract 로 추출부터 실행하세요.")
    print("\n=== [제공 후처리] raw / target ===")
    for path in paths:
        base = os.path.basename(path)[:-4]
        raw = load_raw_keypoints(path)
        np.save(os.path.join(PROC, f"{base}_raw.npy"), raw)
        tgt = create_height_corrected_target(raw)
        np.save(os.path.join(PROC, f"{base}_target.npy"), tgt)
        export_unity_csv(tgt, os.path.join(PROC, f"{base}_target.csv"))
        print(f"{base}: raw {raw.shape}, target saved")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="영상 다운로드 + BlazePose 추출부터 실행 (인터넷 필요)")
    ap.add_argument("--experiments", action="store_true", help="E0–E9 실험을 모두 다시 실행 (실험 표·그림 덮어씀)")
    ap.add_argument("--list", action="store_true", help="단계 목록만 출력")
    a = ap.parse_args()

    steps = (["extract"] if a.extract else []) + ["provided"] + \
            [f"{l}: {n}" for l, n in EXPERIMENTS] * a.experiments + [f"{l}: {n}" for l, n in FINAL]
    if a.list:
        print("\n".join(steps))
        return

    t0 = time.time()
    if a.extract:
        run_script("추출", "p1_create_raw_keypoints.py")
    run_provided()
    if a.experiments:
        for label, name in EXPERIMENTS:
            run_script(label, name)
    missing = [f for f in FINAL_NEEDS if not os.path.exists(os.path.join(TAB, f))]
    if missing:
        sys.exit(f"최종 단계에 필요한 실험 결과가 없습니다: {missing}\n→ python scripts/run_all.py --experiments")
    for label, name in FINAL:
        run_script(label, name)
    print(f"\nAll done in {time.time() - t0:.1f} s")
    print("결과: data/processed/<base>_refined_final.npy/.csv, data/output/figures/final_*.png, data/output/tables/final_*.csv")
    print("비교 뷰어: python utils/compare_viewer.py  → http://localhost:8090")


if __name__ == "__main__":
    main()
