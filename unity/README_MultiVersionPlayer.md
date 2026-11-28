# MultiVersionPlayer: 5개 버전 나란히 동시 재생

raw, 제공 방법, E4, E9, 최종 다섯 버전의 BlazePose CSV를 캐릭터 5개로 나란히 놓고 동시에 재생한다. Python viser 비교 뷰어와 같은 구성이다.

## 준비 (Python)

```
cd AI_ML_Python_Final/final_project
python scripts/export_raw_csv.py        # data/processed/{base}_raw.csv 생성
```

`data/processed/`에 아래 5개 파일이 있어야 한다. 여기서 base는 `How_to_Do_Squat_Jumps_(Full_Depth)`이다.

| 라벨 | 파일 |
|---|---|
| raw | `{base}_raw.csv` |
| provided | `{base}_target.csv` |
| E4 | `{base}_refined_e4.csv` |
| E9 (arm fix) | `{base}_refined_e9.csv` |
| FINAL | `{base}_refined_final.csv` |

## 사용법 (Unity)

1. `Assets/Scenes/BlazePose.unity`를 연다.
2. 빈 GameObject를 만들고 `MultiVersionPlayer`를 추가한다.
3. `templateController`에 씬의 `BlazeDataExtraction` 컴포넌트를 연결한다. Source Actor가 연결된 것이어야 한다.
4. `csvFolder`를 지정한다.
   - 기본값은 `../../AI_ML_Python_Final/final_project/data/processed`이다(UnityProject 폴더 기준 상대 경로).
   - "Browse CSV Folder" 버튼으로 골라도 된다.
   - 인스펙터에 파일마다 OK 또는 MISSING이 표시된다.
   - 지정한 폴더에 CSV가 없으면 `UnityProject/MotionCSV/`를 자동으로 찾는다. 저장소의 `4_unity_setup.bat`이 CSV를 여기에 복사한다.
5. Play 모드에 들어가 **Spawn & Play All**을 누른다.

## 버튼

| 버튼 | 동작 |
|---|---|
| Spawn & Play All | 템플릿 캐릭터를 entries 수만큼 복제하고, x축으로 `spacing`(기본 2.5) 간격을 둔다. 각 복제본에 CSV 하나를 연결해 같은 프레임에 동시에 재생한다. 머리 위에 라벨을 붙이고 템플릿 캐릭터는 숨긴다. |
| Pause / Resume All | 모두 멈추거나 다시 재생한다. 재생이 끝난 뒤 누르면 처음(StartFrame)부터 다시 재생한다. |
| Go to frame (Go / 152 / 217) | 모든 캐릭터를 같은 프레임으로 맞추고 그 자세를 한 번 그린다. 멈춘 상태에서 쓰면 비교하기 좋다. |
| Clear | 복제본을 지우고 템플릿 캐릭터를 다시 보이게 한다. |

## 손·팔 옵션 (v2)

기존 재생은 뼈 방향만 캐릭터에 옮기고, 팔 길이는 캐릭터 자신의 길이를 쓴다. 그래서 캐릭터 손이 데이터 손목과 다른 곳에 가고, 손은 T-pose 방향 그대로였다. 그 결과 팔 보정(E9) 효과가 viser만큼 보이지 않았다.

아래 옵션은 MultiVersionPlayer 인스펙터에서 켜고 끈다. 모든 복제본에 똑같이 적용된다. 원래 씬의 컨트롤러는 모두 꺼진 상태라 기존과 똑같이 재생된다.

| 옵션 | 기본 | 내용 |
|---|---|---|
| applyHandRotation | 켬 | 손 방향 = 손목 → (검지 + 새끼)/2, 비틀림(roll) = 검지 − 새끼 방향 |
| applyHandIK | 켬 | 팔마다 2-bone IK. 목표 = 캐릭터 어깨 + (데이터 손목 − 데이터 어깨) × (캐릭터 팔 길이 ÷ 그 프레임 데이터 팔 길이) |
| claspAssist | 끔 | 손 모은 프레임에서 두 손을 가운데로 당긴다. 켜면 모든 버전의 손이 모여 E4와 E9의 차이가 사라진다. |
| hideActorSkeleton | 켬 | 복제본의 하늘색 뼈대(Actor.DrawSkeleton)를 숨긴다. |

멈춘 상태에서 체크박스를 바꾸면 지금 프레임을 바로 다시 그린다. 예를 들어 Go to frame 152에서 IK를 켜고 끄며 비교할 수 있다.

수정 전 파일은 `_backup/`에 있다.
- `v0_original`: 처음 원본
- `v1_multiversion`: v2 수정 직전

## 알아둘 점

- **Unity에서 보이는 떨림은 CSV보다 작다.** `BlazePoseDataFile.ImportCSVData`가 불러올 때 모든 버전에 ±2프레임 이동 평균을 똑같이 적용하기 때문이다(기존 코드 동작). 떨림 수치는 Python 분석 결과를 기준으로 한다.
- **raw 캐릭터는 다른 버전보다 아래에 서 있고, 점프해도 골반이 뜨지 않는다.** 골반이 늘 원점(y = 0)에 있기 때문이다. 바닥 보정을 하지 않은 데이터라서 그렇다.
- 프레임 번호는 CSV의 `frame` 열(= Python 배열 인덱스, 0부터)과 같다. 재생은 템플릿의 `StartFrame`(기본 1)부터 시작한다.
- 복제본의 rest pose는 Play를 시작한 시점의 템플릿 자세(T-pose)로 맞춘다. 템플릿을 먼저 재생했더라도 복제본 자세가 틀어지지 않는다.

## 바뀐 기존 코드

원본은 `_backup/`에 있다.

- `BlazeDataExtraction.cs`
  - v2: `applyHandRotation`, `applyHandIK`, `claspAssist`, `claspThreshold`, `handGap` 추가. 기본값은 모두 꺼짐이다.
  - `worldOffset` 추가: 기본값 0이면 기존 동작과 같다.
  - `StartPlayback()` 분리: "reset & play animation" 버튼이 이 함수를 호출한다.
  - `skel_build_bp`가 null이면 새로 만든다.
- `BlazePoseDataFile.cs`: `SetSingleFile(path)` 추가.
