# [Assignment 3] 3D Motion Data Post Processing

점프 스쿼트 영상에서 BlazePose로 3D 동작을 뽑고, 수업에서 제공된 높이 보정(`create_height_corrected_target`)의 문제를 실험으로 찾아 고친 프로젝트다.
모든 선택은 실험 결과를 근거로 했고, 실험 기록은 [EXPERIMENTS.md](EXPERIMENTS.md)에 있다(E0–E10, Unity 시각화, 최종 요약).

- 영상: <https://youtube.com/shorts/uLu-_zD6gD0> (점프 스쿼트 11.4초, 342프레임, 29.97 fps, 1080×1920)
- 최종 결과: `data/processed/How_to_Do_Squat_Jumps_(Full_Depth)_refined_final.npy` / `.csv`
- 과제 제출물: 보고서(pptx), `1_비교뷰어_더블클릭.html`(설치 없이 여는 뷰어), `2_Unity_5버전_재생_녹화.mp4`(Unity 재생 녹화). 코드는 이 저장소에 있다.

## 실행 방법 한눈에 보기

| 하고 싶은 것 | 방법 (Windows) | 필요한 것 | 걸리는 시간 |
|---|---|---|---|
| 결과만 바로 보기 | `web_viewer/MotionCompare_viewer.html` 더블클릭 | 브라우저 | 바로 |
| 결과를 다시 만들고 제출본과 같은지 확인 | `1_setup.bat`(처음 한 번) → `2_reproduce.bat` | conda (Miniconda 또는 Anaconda) | 설치 약 6분(인터넷 속도에 따라 다름), 실행 약 30초 |
| viser 비교 뷰어로 보기 | `3_viewer.bat` (다른 영상은 `3_viewer.bat test`) | 위와 같음 | 바로 |
| Unity에서 캐릭터 5명으로 보기 | `4_unity_setup.bat` → Unity에서 씬을 열고 Play → **Spawn & Play All** | 수업 Unity 프로젝트, Unity 2022.3 | 1–2분 |

`.bat` 파일은 conda를 자동으로 찾아 `conda run -n ai_ml_final`로 실행한다. conda를 못 찾으면 "Anaconda Prompt"에서 이 폴더로 이동해 같은 파일을 실행하면 된다.

### 1. 설치 없이 보기

- `web_viewer/MotionCompare_viewer.html`: 데이터가 파일 안에 들어 있어서 Python이나 인터넷 없이 브라우저로 열린다. 보고서와 함께 낸 `1_비교뷰어_더블클릭.html`과 같은 파일이다.
  - raw / 제공 방법 / E4 / E9 / 최종을 같은 프레임에 나란히 재생한다.
  - 정면·옆·위 시점, 회차별 점프 최고점·스쿼트 최저점 바로가기, 일반화 테스트(E10) 영상 선택이 있다.
  - 왼팔은 청록, 오른팔은 자홍이다(손을 모을 때 팔이 X자로 꼬이는지 보는 용도).
- 이 HTML은 `python utils/export_web_viewer.py`로 다시 만들 수 있다.

### 2. 결과 재현 (Python)

1. `1_setup.bat`: conda 환경 `ai_ml_final`을 만든다. 패키지 버전은 제출 결과를 만든 환경과 같게 고정했다(`environment.yml`).
2. `2_reproduce.bat`: 들어 있는 키포인트에서 시작해 제공 후처리 → 최종 파이프라인 → 그림·표 → Unity용 CSV를 다시 만들고, 마지막에 `scripts/verify_reproduction.py`가 제출본과 비교한다.
   - 비교 기준은 `data/reference/`에 있는 제출본이다. 최종 좌표(npy)는 PC 차이를 고려해 1e-6 m 오차까지 같다고 보고, 결과 표는 글자 그대로 비교한다.
   - 끝에 **"결과: 제출한 결과와 같습니다 (재현 성공)"**이 나오면 된다.

직접 명령으로 할 때 (Anaconda Prompt):

```
conda env create -f environment.yml
conda activate ai_ml_final
python scripts/run_all.py                 # 재현 + 제출본 비교 (약 30초)
python scripts/verify_reproduction.py     # 비교만 다시
```

conda 없이 pip으로 할 때 (Python 3.10 필요. python.org에서 3.10을 설치하면 `py -3.10`으로 쓸 수 있다. 고정한 mediapipe 0.10.21과 numpy 1.26.4는 Python 3.13 이상용 설치 파일이 없다. 설치 약 5분):

```
py -3.10 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/run_all.py
```

> conda 환경을 활성화하지 않고 환경 폴더의 `python.exe`를 바로 실행하면 SciPy가 DLL을 못 찾아 `0xc06d007f` 오류로 멈출 수 있다. `.bat` 파일이나 `conda activate`를 쓰면 생기지 않는다.

### 3. viser 비교 뷰어

```
3_viewer.bat              # 또는: python utils/compare_viewer.py 8090
3_viewer.bat test         # 일반화 테스트(E10) 영상: python utils/compare_viewer.py 8090 --base Jump_Squats --dir data/processed/test
```

- 브라우저에서 <http://localhost:8090>이 열린다. 화면이 비어 보이면 한 번 클릭하거나 오른쪽 위 "Reset View"를 누른다.
- 시점 버튼(정면 / 옆 / 위)은 "View target"으로 고른 골격의 몸 방향을 기준으로 카메라를 놓는다. 회차를 고르면 그 회차의 점프 최고점·스쿼트 최저점으로 간다(기존 영상 2회차 최고점 f=152).
- `data/raw_videos/`에 원본 영상이 있으면 옆에 영상도 같이 보여 준다(영상은 저장소에 없음, 아래 "처음부터 다시 하기" 참고).
- 포트가 이미 쓰이고 있으면 `python utils/compare_viewer.py 8091`처럼 다른 번호를 준다.

### 4. Unity (5개 버전 동시 재생)

1. `4_unity_setup.bat`을 실행하고 수업 Unity 프로젝트 폴더(`Assets`, `ProjectSettings`가 있는 폴더)를 입력한다. 폴더를 이 파일 위에 끌어다 놓아도 된다.
   - `unity/Assets/...`의 바뀐 파일(스크립트 3개, 씬)을 프로젝트에 복사한다. 원래 파일은 `UnityProject/_backup_before_assignment3/`에 백업된다.
   - CSV 5개(raw / 제공 방법 / E4 / E9 / 최종)를 `UnityProject/MotionCSV/`에 복사한다. `MultiVersionPlayer`가 이 폴더를 자동으로 찾으므로 폴더 배치는 상관없다.
2. Unity 2022.3에서 프로젝트를 열고 `Assets/Scenes/BlazePose.unity`를 연다.
3. Play를 누르고, Hierarchy의 `Multiplayer` 오브젝트를 골라 Inspector의 **Spawn & Play All**을 누른다.
   - 재생·정지, 프레임 이동(152 최고점, 217 최저점), 손 방향·손 IK 옵션이 Inspector에 있다. 자세한 설명은 `unity/README_MultiVersionPlayer.md`.
   - 재생 장면 녹화본(`2_Unity_5버전_재생_녹화.mp4`)은 보고서와 함께 따로 제출했다.

Unity에서는 **떨림 차이가 거의 안 보인다.** 수업 CSV 로더가 불러올 때 모든 버전에 ±2프레임 이동평균을 걸기 때문이다(최종 0.50배가 Unity에서는 0.96배). 떨림은 viser 뷰어나 수치로 비교한다.

### 처음부터 다시 하기 (영상 다운로드·추출, 실험 전부)

```
python scripts/run_all.py --extract                 # 영상 다운로드 + BlazePose 추출부터 (인터넷 필요, 약 3분)
python scripts/run_all.py --extract --experiments   # E0–E9 실험을 모두 다시 실행 (오래 걸림, 실험 그림·표를 다시 만듦)
```

- 영상은 저작권과 용량 때문에 넣지 않았다. YouTube 쪽 변경으로 다운로드가 막히면 위 링크에서 받은 영상을 `data/raw_videos/How_to_Do_Squat_Jumps_(Full_Depth).mp4`로 두고 `python scripts/p1_create_raw_keypoints.py`를 실행하면 된다.
- 추출(MediaPipe)은 실행 환경에 따라 값이 아주 조금 달라질 수 있다. 그래서 제출 결과를 만든 키포인트(`data/raw_keypoints/`)를 함께 넣어 두었고, `2_reproduce.bat`은 이 키포인트에서 시작한다. 이 저장소를 만든 PC에서는 다시 추출해도 제출본과 같았지만, 다른 PC에서 추출부터 하면 마지막 재현 확인이 "다릅니다"로 나올 수 있다(차이는 아주 작음).

## 최종 파이프라인

```
BlazePose world 좌표 (raw, 골반 원점)
 → ① 팔 깊이 보정 (E9)           손 모은 프레임에서 두 손목의 몸통 앞쪽 좌표를 맞추고 팔꿈치를 2-bone IK로 다시 계산
 → ② 땅 구간 자세 스무딩 (E8)     Butterworth 2차 6 Hz, filtfilt. 공중 구간 ± 5프레임은 제외하고 경계를 5프레임 ramp로 섞음
 → ③ 제공 높이 보정               두 발끝 최솟값을 프레임마다 뺌 (create_height_corrected_target과 같은 기준)
 → ④ 점프 복원 (E2·E3)            공중 구간 골반에 탄도 포물선. 이륙·착지 시각은 2D 발 높이로 프레임 사이까지 추정
 → ⑤ 바닥값 필터 (E4)             foot_y만 Savitzky–Golay(3차, 7프레임), 땅 구간별, 바닥 아래로 내려가지 않게(floor-safe)
```

| 단계 | 스크립트 | 출력 |
|---|---|---|
| 1. 추출 | `scripts/p1_create_raw_keypoints.py` | `data/raw_keypoints/<base>.npz`, `_meta.json` |
| 2. 제공 후처리 | `run_all.py` 안에서 실행 (`p1_2_post_processing.main`에서 viser 재생만 뺀 것) | `data/processed/<base>_raw.npy`, `_target.npy/.csv` |
| 3. 실험 (선택) | `experiments/e0_*.py`, `exp_a_*.py` – `exp_i_*.py` | `data/output/tables/e*_*.csv`, `figures/e*_*.png` |
| 4. 최종 | `final_build.py` → `final_compare.py` → `export_raw_csv.py`, `unity_checks.py` → `verify_reproduction.py` | `refined_final`, `final_*.png/csv`, `<base>_raw.csv`, `unity_*`, 재현 확인 |

- 최종 단계는 E1 라벨(`e1_*.csv`)과 E6·E7 판정 파일이 필요하다. 저장소에 들어 있다.
- E6–E9 스크립트는 실행할 때 `refined_final`을 자기 판정으로 덮어쓴다. 그래서 `run_all.py`는 `final_build.py`를 항상 그 뒤에 실행한다.

## 결과 요약

[`data/output/tables/final_summary_table.csv`](data/output/tables/final_summary_table.csv) 발췌. 그림: `data/output/figures/final_summary_table.png`.

| 지표 | 2D 기준 | 제공 방법 | **최종 (E9+E8)** |
|---|---|---|---|
| 최고점 골반 상승 (m) | 0.466 | 0.026 | **0.401** |
| 공중 발 RMSE vs 2D (m) | 0 | 0.293 | **0.020** |
| 땅 골반 RMSE vs 2D (m) | 0 | 0.021 | **0.021** |
| 바닥 아래 프레임 | – | 0% | **0%** |
| 정지 떨림: 머리 / 손목·무릎 (raw 대비) | – | ×2.08 / ×1.05 | **×1.39 / ×0.50** |
| 팔 X자 교차 (몸통 기준) | 0.3% (2D) | 22.8% | **0.3%** |
| 뼈 길이 변화 (뼈별 중앙값의 최대 / p95) | – | 0 / 0 | 0.39% / 4.0% |
| 오른발 뜸 (R−L 발끝) | 0 | 6.2 cm | 6.2 cm (미해결) |

E4보다 나빠진 지표도 모두 기록했다(`final_vs_e4.csv`, EXPERIMENTS.md 최종 요약). 크게 나빠진 것은 두 가지다.
- 뼈 길이 변화: 프레임별 최대 8.4%(0.6 cm)
- 팔꿈치 각도 변화: 중앙값 14°, 최대 42°

## 주요 발견

1. **제공 방법은 점프를 지운다.** 매 프레임 가장 낮은 발을 0으로 맞추므로, 공중에서도 발이 바닥에 붙는다. 최고점이 0.466 m에서 0.026 m로 줄어든다(E1).
2. **점프는 탄도 포물선으로 복원된다.**
   - 이륙·착지 시각과 체공시간만 알면, 2D를 프레임마다 쓰지 않아도 공중 발 RMSE가 0.020 m다(E2).
   - 시각을 프레임 사이까지 추정하면 g = 8.16(골격 단위)이 맞는다(E3).
3. **바닥 보정이 떨림을 퍼뜨린다.** 발끝 노이즈가 전신에 더해져 머리 떨림이 ×2.08이 된다. foot_y만 필터하면 ×1.64로 준다(E4).
4. **오른발이 6 cm 뜨는 것은 카메라 기울기 때문이 아니다.** 배경 수직선으로 잰 카메라 기울기는 −0.84°로, 바닥 평면 추정에서 나온 7.27°와 맞지 않는다. 그래서 BlazePose의 좌우 편향으로 판단했다(E4–E6). 이를 고치는 방법(수평화, 오른발 내리기, IK)은 모두 부작용이 커서 기각했다.
5. **손을 모으면 3D에서 팔이 X자로 교차한다**(22.8% 프레임). 2D에서는 교차가 0.3%뿐이다. 두 손목의 몸통 앞쪽 좌표를 맞추고 팔꿈치를 IK로 다시 놓으면 0.3%가 된다(E9).
6. **자세 스무딩은 땅 구간에만 걸어야 한다.** 전 구간에 걸면 최고점이 낮아진다(E7). 공중 구간을 빼면 점프는 그대로 두고 떨림을 절반으로 줄인다(E8).

## 한계

- **영상 1개(점프 4회)로 파라미터를 정했다.** 다른 영상 1개로 일반화를 시험했다(E10).
  - 바닥 보정·떨림 감소·공중 발 높이는 일반화됐다.
  - 낮은 점프에서는 최고점 골반이 2D보다 48% 낮았다. 주원인은 최고점에서 3D 다리가 덜 펴지는 것이다.
  - 스쿼트를 오래 유지하는 영상에서는 E1 회차 분리 규칙이 깨졌다.
- **3D 정답이 없다.** 평가는 2D 영상 좌표를 기준으로 했다. 깊이(z) 방향의 정확도는 직접 측정하지 못했다.
- **E8의 스무딩 설정(k5 r5)은 사후 결정이다.** 사전 규칙에서 동점 11개로 판정이 보류된 것을, 결과를 본 뒤 정했다.
- **해결하지 못한 문제가 있다.**
  - 오른발 뜸 6.2 cm(BlazePose 편향).
  - 공중 구간의 떨림.
  - 두 손목 거리가 2D 추정보다 큼(13.8 cm vs 약 7 cm).
- **팔 보정의 기준축이 과대 회전일 수 있다.** 기준인 BlazePose 어깨선이 2D 추정보다 7–10° 더 돌아가 있다(E9).
- **Unity 결과는 화면으로만 확인했다.** Unity 안에서 교차율이나 IK 도달 불가 비율을 측정하지 않았다.

## 코드 구조

| 파일 | 역할 |
|---|---|
| `scripts/p1_create_raw_keypoints.py` | 영상 다운로드 + BlazePose 추출 (제공 코드 수정: 1080p, 2D 좌표·fps 저장) |
| `scripts/p1_2_post_processing.py` | **제공 함수**(`load_raw_keypoints`, `create_height_corrected_target`, `export_unity_csv`, `main`, 수정 안 함) + **최종 파이프라인 함수** |
| `experiments/experimental_methods.py` | 기각된 방법 9개 (재현용). docstring 첫 줄에 [기각, 실험, 이유] |
| `scripts/eval_common.py` | 공통 평가 지표 (E9 이후, 최종 비교에 사용) |
| `scripts/final_build.py` | 최종본 생성 → `refined_final`, `final_decision.json`, `final_vs_e4.csv` |
| `scripts/final_compare.py` | PPT용 그림·표 (`final_*.png/csv`) |
| `scripts/run_all.py` | 전체 실행 |
| `scripts/export_raw_csv.py` | Unity용 raw CSV |
| `scripts/unity_checks.py` | Unity 보조 계산 (로더 이동평균, 손 IK 목표 교차율) |
| `experiments/e0_verify_extraction.py` | E0 추출 검증 |
| `experiments/exp_a_problem_analysis.py`, `exp_a_supplement.py` | E1 제공 방법의 문제 진단 |
| `experiments/exp_b_jump_recovery.py` | E2 점프 복원 |
| `experiments/exp_c_contact_timing.py` | E3 이륙·착지 시각, g |
| `experiments/exp_d_ground_refine.py` | E4 떨림·오른발 뜸 |
| `experiments/exp_e_pose_fix.py` | E5 자세 오류 보정 (기각) |
| `experiments/exp_f_camera_roll.py` | E6 카메라 기울기 측정 |
| `experiments/exp_g_pose_smoothing.py`, `e7_bone_metric_check.py` | E7 전 구간 자세 스무딩 |
| `experiments/exp_h_ground_only_smoothing.py` | E8 땅 구간 스무딩 |
| `experiments/exp_i_arm_depth.py` | E9 팔 교차 보정 |
| `experiments/exp_j_generalization.py` | E10 일반화 테스트 (다른 영상, 파라미터 고정) |
| `utils/compare_viewer.py` | viser 5개 버전 비교 뷰어 |
| `utils/viser_test.py` | 제공 viser 재생기 (`PoseViser`) |
| `utils/export_web_viewer.py` | 설치 없이 여는 HTML 뷰어(`web_viewer/`) 생성 |
| `scripts/verify_reproduction.py` | 다시 만든 결과를 제출본(`data/reference/`)과 비교 |
| `1_setup.bat` – `4_unity_setup.bat`, `tools/` | Windows용 실행 파일 (환경 설치, 재현, 뷰어, Unity 적용) |
| `unity/` | 수업 Unity 프로젝트에서 바꾸거나 추가한 파일 (`4_unity_setup.bat`이 복사) |

데이터 폴더:
- `data/raw_videos/`: 원본 영상. 저작권과 용량 때문에 넣지 않았다(`python scripts/run_all.py --extract`로 받음).
- `data/reference/`: 제출한 결과 사본(재현 확인용, `run_all.py`가 덮어쓰지 않음)
- `data/raw_keypoints/`: BlazePose 추출 결과
- `data/processed/`: raw, target, `refined_*` (npy, Unity용 csv)
- `data/output/figures/`, `data/output/tables/`: 최종 그림·표와 최종 단계에 필요한 실험 결과(E1 라벨, E6·E7 판정)만 넣었다. 실험별 그림·표는 `python scripts/run_all.py --extract --experiments`로 다시 만든다.
- `data/test_keypoints/`, `data/processed/test/`: 일반화 테스트(E10) 영상의 추출 결과와 출력
