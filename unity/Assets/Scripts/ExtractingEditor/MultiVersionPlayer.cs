// MultiVersionPlayer
// 여러 버전의 BlazePose CSV(raw / 제공 방법 / E4 / E9 / 최종)를 캐릭터 5개로 나란히 동시에 재생한다.
// (Python viser 비교 뷰어와 같은 구성)
//
// 사용법
//  1. BlazePose 씬에서 빈 GameObject를 만들고 MultiVersionPlayer를 추가한다.
//  2. templateController에 씬의 BlazeDataExtraction(Source Actor가 연결된 것)을 끌어다 놓는다.
//  3. csvFolder에 Python 출력 폴더를 지정한다 ("Browse CSV Folder" 버튼, 또는 절대/상대 경로 입력).
//     상대 경로는 Unity 프로젝트 폴더(UnityProject) 기준이다.
//     기본값: ../../AI_ML_Python_Final/final_project/data/processed
//     인스펙터에 각 파일이 있는지(OK / MISSING) 표시된다.
//  4. Play → 인스펙터의 "Spawn & Play All".
//     - 템플릿 캐릭터를 entries 수만큼 복제하고, x축으로 spacing 간격을 두고 세운 뒤 같은 프레임에 동시 재생한다.
//     - 원래 템플릿 캐릭터는 비활성화된다(겹침 방지). 템플릿의 재생도 멈춘다.
//  5. "Pause / Resume All", "Go to frame"(숫자 입력, 152·217 바로가기), "Clear"(복제본 삭제 + 템플릿 다시 활성화).
//
// 참고
//  - BlazePoseDataFile.ImportCSVData는 불러올 때 ±2프레임 이동 평균을 모든 버전에 똑같이 적용한다(기존 동작).
//    그래서 Unity에서 보이는 떨림은 CSV 원본보다 작다.
//  - 프레임 번호는 CSV의 frame 열(= Python 배열 인덱스, 0부터)과 같다. 재생은 템플릿의 StartFrame(기본 1)부터 시작한다.
//
// 손·팔 표시 개선 (v2)
//  왜: 기존 재생(UpdateBlazePose)은 뼈 "방향"만 캐릭터에 적용하고 길이는 캐릭터 자기 길이를 쓴다.
//      데이터 팔 길이는 좌우가 달라서(위팔 L 0.18 / R 0.28 m, 아래팔 0.18 / 0.21 m) 캐릭터 손이 데이터 손목과
//      다른 곳에 가고, 손(15, 16)은 directionChildMap에 없어 T-pose 방향 그대로였다. 그래서 팔 보정(E9) 효과가
//      viser만큼 보이지 않았다.
//  BlazeDataExtraction.cs에 옵션 추가 (기본값은 모두 false → 기존과 똑같이 재생. 원래 씬의 컨트롤러는 그대로 꺼져 있음):
//   - applyHandRotation: 손 방향 = 손목 → (검지 + 새끼)/2, roll = 검지 - 새끼 방향.
//       손 rest 방향은 캐릭터 본(중지 근위 마디, 없으면 검지 근위 마디 - 손)으로 구한다.
//       손가락 본이 없으면 아래팔 → 손 방향을 쓰고 roll은 맞추지 않는다.
//   - applyHandIK: 회전 적용 뒤 팔마다 2-bone IK(위팔, 아래팔, 손).
//       목표 = 캐릭터 어깨 + (데이터 손목 - 데이터 어깨) × s, s = 캐릭터 팔 길이 / 그 프레임 데이터 팔 길이(팔마다 따로).
//       굽는 방향 = 회전 적용 후 팔꿈치. 도달 불가면 목표를 팔 길이 안으로 당긴다. IK 뒤 손 방향을 다시 맞춘다.
//   - claspAssist(기본 false): 두 데이터 손목 거리 < 데이터 어깨폭 × claspThreshold(0.6) 인 프레임에서
//       두 손 목표 간격을 handGap(0.05 m × human_size_scale)으로 좁힌다.
//       켜면 모든 버전의 손이 모여 E4와 E9의 차이가 사라지므로 비교용으로는 끈다.
//  MultiVersionPlayer 인스펙터 (아래 체크박스는 Spawn 때와 재생 중 매 프레임 모든 복제본에 똑같이 적용 → 공정한 비교):
//   - applyHandRotation(true), applyHandIK(true), claspAssist(false), claspThreshold, handGap
//   - hideActorSkeleton(true): 복제본 Actor의 DrawSkeleton = false (하늘색 선 = Actor.DrawSkeleton이 그리는 UltiDraw 뼈대)
//  재생 중에 체크박스를 바꾸면 바로 모든 복제본에 반영된다. Go to frame으로 멈춘 프레임에서 켜고 끄며 비교할 수 있다.
//  수정 전 파일 백업: UnityProject/_backup/ (v0_original = 처음 원본, v1_multiversion = 이번 수정 직전)
using System.Collections.Generic;
using System.IO;
using UnityEngine;
#if UNITY_EDITOR
using UnityEditor;
#endif

public class MultiVersionPlayer : MonoBehaviour
{
    [System.Serializable]
    public class Entry
    {
        public string label;
        public string fileName;
        public Color color = Color.white;
    }

    public const string BASE = "How_to_Do_Squat_Jumps_(Full_Depth)";

    [Tooltip("씬의 BlazeDataExtraction (Source Actor가 연결된 것). 이 캐릭터를 복제한다.")]
    public BlazeDataExtraction templateController;

    [Tooltip("CSV 폴더. 상대 경로는 Unity 프로젝트 폴더 기준")]
    public string csvFolder = "../../AI_ML_Python_Final/final_project/data/processed";

    public List<Entry> entries = DefaultEntries();

    [Tooltip("캐릭터 사이 간격 (Unity 단위, human_size_scale 적용 후 좌표 기준)")]
    public float spacing = 2.5f;

    [Tooltip("머리 위 라벨 높이 (Unity 단위)")]
    public float labelHeight = 0.35f;
    [Tooltip("라벨 글자 크기 (TextMesh.characterSize)")]
    public float labelSize = 0.04f;

    [Header("Hand / Arm (all clones, same settings)")]
    [Tooltip("손 방향 적용 (손목 → 검지·새끼 중점, roll 포함)")]
    public bool applyHandRotation = true;
    [Tooltip("손 위치 2-bone IK (데이터 손목 위치를 따라감, 비율은 ikBodyScale 참고)")]
    public bool applyHandIK = true;
    [Tooltip("손 모은 프레임에서 두 손을 가운데로 당김. 켜면 E4/E9 차이가 사라지므로 비교 때는 끔")]
    public bool claspAssist = false;
    public float claspThreshold = 0.6f;
    [Tooltip("m 단위. human_size_scale을 곱해 사용")]
    public float handGap = 0.05f;
    [Tooltip("손 IK 목표를 어깨 중점 + 어깨폭 비율 하나로 계산 (권장). 끄면 팔마다 팔 길이 비율(이전 방식, X자 교차 생김)")]
    public bool ikBodyScale = true;
    [Tooltip("복제본 Actor의 하늘색 뼈대(DrawSkeleton) 숨김")]
    public bool hideActorSkeleton = true;

    [HideInInspector] public int gotoFrame = 152;

    [Header("실행 파일(.exe)용")]
    [Tooltip("빌드한 실행 파일에서는 시작하자마자 5개 버전을 재생한다. CSV는 실행 파일 옆 csv 폴더에서 읽는다.")]
    public bool autoStartInBuild = true;
    [Tooltip("화면 왼쪽 위 조작 패널 (실행 파일에서는 항상 표시, 에디터에서는 이 값으로 결정)")]
    public bool showPanelInEditor = false;

    // ---- 런타임 상태 ----
    private readonly List<BlazeDataExtraction> controllers = new List<BlazeDataExtraction>();
    private readonly List<BlazePoseSkeletonBuilder> builders = new List<BlazePoseSkeletonBuilder>();
    private readonly List<Transform> heads = new List<Transform>();
    private readonly List<TextMesh> labels = new List<TextMesh>();
    private GameObject spawnRoot;
    private bool templateWasActive = true;
    private int lastOptionsHash;
    // true: 화면에 보이는 프레임 = Frame (GoToFrame 직후). false: 보이는 프레임 = Frame - 1 (Feed가 그린 뒤 Frame++ 하므로)
    private bool shownIsFrame = false;

    // 템플릿 캐릭터의 처음 자세(T-pose). 템플릿이 이미 재생돼 자세가 바뀐 뒤 복제해도
    // 복제본의 rest pose(CaptureRestPose)가 틀어지지 않게, Play 시작 시점의 자세를 저장해 둔다.
    private Vector3[] restLocalPos;
    private Quaternion[] restLocalRot;
    private Vector3[] restLocalScale;
    private Vector3 restRootPos;
    private Quaternion restRootRot;

    public bool IsSpawned { get { return spawnRoot != null; } }
    public int Count { get { return controllers.Count; } }

    public static List<Entry> DefaultEntries()
    {
        return new List<Entry>
        {
            new Entry { label = "raw",          fileName = BASE + "_raw.csv",           color = new Color(0.75f, 0.75f, 0.75f) },
            new Entry { label = "provided",     fileName = BASE + "_target.csv",        color = new Color(0.95f, 0.35f, 0.30f) },
            new Entry { label = "E4",           fileName = BASE + "_refined_e4.csv",    color = new Color(1.00f, 0.65f, 0.20f) },
            new Entry { label = "E9 (arm fix)", fileName = BASE + "_refined_e9.csv",    color = new Color(0.35f, 0.60f, 1.00f) },
            new Entry { label = "FINAL",        fileName = BASE + "_refined_final.csv", color = new Color(0.35f, 0.90f, 0.40f) },
        };
    }

    private void Awake()
    {
        SnapshotRestPose();
    }

    // ------------------------------------------------------------------
    // 실행 파일(.exe): 자동 재생 + 화면 패널 + 마우스 카메라
    // ------------------------------------------------------------------
    private Vector3 camPivot;
    private float camYaw, camPitch, camDist, camBaseDist;
    private bool camReady;

    private void Start()
    {
        if (Application.isEditor || !autoStartInBuild) return;
        string exeCsv = Path.Combine(Path.GetDirectoryName(Application.dataPath), "csv");
        if (Directory.Exists(exeCsv)) csvFolder = exeCsv;
        SpawnAndPlayAll();
        InitCamera();
    }

    private void InitCamera()
    {
        Camera cam = Camera.main;
        if (cam == null || heads.Count == 0) return;
        Vector3 c = Vector3.zero;
        foreach (Transform h in heads) c += h.position;
        c /= heads.Count;
        camPivot = new Vector3(c.x, c.y * 0.55f, c.z);
        Vector3 off = cam.transform.position - camPivot;
        camDist = Mathf.Max(off.magnitude, spacing * heads.Count * 0.9f);
        camBaseDist = camDist;
        camYaw = Mathf.Atan2(off.x, off.z) * Mathf.Rad2Deg;
        camPitch = Mathf.Asin(Mathf.Clamp(off.y / off.magnitude, -1f, 1f)) * Mathf.Rad2Deg;
        camReady = true;
        ApplyCamera();
    }

    private void SetView(float yawFromFront, float pitch, float minDist = 0f)
    {
        if (!camReady) InitCamera();
        if (!camReady) return;
        Transform body = templateController != null && templateController.Character != null ? templateController.Character.transform : null;
        float front = body != null ? body.eulerAngles.y : 0f;   // 캐릭터가 바라보는 방향 = 정면 카메라 방향
        camYaw = front + yawFromFront;
        camPitch = pitch;
        camDist = Mathf.Max(camBaseDist, minDist);
        ApplyCamera();
    }

    private void ApplyCamera()
    {
        Camera cam = Camera.main;
        if (cam == null) return;
        Quaternion q = Quaternion.Euler(-camPitch, camYaw, 0f);
        cam.transform.position = camPivot + q * new Vector3(0f, 0f, camDist);
        cam.transform.LookAt(camPivot);
    }

    private void OnGUI()
    {
        if (Application.isEditor && !showPanelInEditor) return;
        if (!IsSpawned) return;

        // 마우스: 오른쪽(또는 왼쪽) 드래그 = 회전, 휠 = 확대/축소. 패널 밖에서만.
        Event ev = Event.current;
        Rect panel = new Rect(10, 10, 300, 290);
        if (camReady && !panel.Contains(ev.mousePosition))
        {
            if (ev.type == EventType.MouseDrag)
            {
                camYaw += ev.delta.x * 0.3f;
                camPitch = Mathf.Clamp(camPitch + ev.delta.y * 0.3f, -10f, 80f);
                ApplyCamera(); ev.Use();
            }
            else if (ev.type == EventType.ScrollWheel)
            {
                camDist = Mathf.Clamp(camDist * (1f + ev.delta.y * 0.05f), 1f, 60f);
                ApplyCamera(); ev.Use();
            }
        }

        GUI.skin.button.fontSize = 15;
        GUI.skin.label.fontSize = 15;
        GUILayout.BeginArea(panel, GUI.skin.box);
        int total = TotalFrames();
        int last = total > 0 ? total - 1 : 0;
        GUILayout.Label(string.Format("frame {0} / {1}   {2}", Mathf.Min(CurrentFrame(), last), last, AnyPlaying() ? "재생 중" : "멈춤"));
        if (GUILayout.Button(AnyPlaying() ? "일시정지" : "재생", GUILayout.Height(32))) PauseResumeAll();
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("◀ -1")) { if (AnyPlaying()) PauseResumeAll(); GoToFrame(Mathf.Max(0, CurrentFrame() - 1)); }
        if (GUILayout.Button("+1 ▶")) { if (AnyPlaying()) PauseResumeAll(); GoToFrame(CurrentFrame() + 1); }
        GUILayout.EndHorizontal();
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("점프 최고점 152")) { if (AnyPlaying()) PauseResumeAll(); GoToFrame(152); }
        if (GUILayout.Button("스쿼트 최저점 217")) { if (AnyPlaying()) PauseResumeAll(); GoToFrame(217); }
        GUILayout.EndHorizontal();
        GUILayout.Label("카메라");
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("정면")) SetView(0f, 8f);
        if (GUILayout.Button("옆")) SetView(65f, 12f, spacing * heads.Count * 1.4f);   // 90°면 5명이 한 줄로 겹쳐 보여서 비스듬히
        if (GUILayout.Button("위")) SetView(0f, 75f);
        GUILayout.EndHorizontal();
        GUILayout.Label("드래그: 회전   휠: 확대/축소");
        GUILayout.Label("머리 위 이름: raw / provided / E4 / E9 / FINAL");
        if (GUILayout.Button("종료")) Application.Quit();
        GUILayout.EndArea();
    }

    public string ResolveFolder()
    {
        // Unity 에디터의 현재 폴더 = 프로젝트 폴더
        string root = Directory.GetCurrentDirectory();
        List<string> candidates = new List<string>();
        if (!string.IsNullOrEmpty(csvFolder))
            candidates.Add(Path.IsPathRooted(csvFolder) ? csvFolder : Path.GetFullPath(Path.Combine(root, csvFolder)));
        // 지정한 폴더에 CSV가 없으면 UnityProject/MotionCSV를 찾는다 (4_unity_setup.bat이 CSV를 복사하는 곳)
        candidates.Add(Path.Combine(root, "MotionCSV"));
        foreach (string c in candidates)
            if (File.Exists(Path.Combine(c, BASE + "_raw.csv"))) return c;
        return candidates[0];
    }

    public string EntryPath(Entry e)
    {
        return Path.Combine(ResolveFolder(), e.fileName);
    }

    // ------------------------------------------------------------------
    // Spawn & Play All
    // ------------------------------------------------------------------
    public void SpawnAndPlayAll()
    {
        if (!Application.isPlaying)
        {
            Debug.LogWarning("[MultiVersionPlayer] Play 모드에서만 동작합니다.");
            return;
        }
        if (templateController == null || templateController.Character == null)
        {
            Debug.LogError("[MultiVersionPlayer] templateController 또는 그 Character(Source Actor)가 비어 있습니다.");
            return;
        }
        if (IsSpawned) Clear();
        if (restLocalPos == null) SnapshotRestPose();

        GameObject templateChar = templateController.Character.gameObject;
        spawnRoot = new GameObject("MultiVersion_Spawned");

        Font font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
        if (font == null) font = Font.CreateDynamicFontFromOSFont("Arial", 64);

        // 복제 컨트롤러용 캡슐 자리표시자(보이지 않음).
        // BlazeDataExtraction.Feed는 첫 프레임에 EnsureCapsulesExist를 부르는데, 목록이 비어 있으면
        // 원점에 캡슐 33개를 새로 만든다. 캡슐은 재생에 쓰이지 않으므로(UpdateCapsules 미호출)
        // 비활성 빈 오브젝트로 목록을 채워 원점에 쌓이지 않게 한다.
        List<GameObject> capsulePlaceholders = null;

        int n = entries.Count;
        for (int i = 0; i < n; i++)
        {
            Entry e = entries[i];
            string path = EntryPath(e);
            if (!File.Exists(path))
            {
                Debug.LogError($"[MultiVersionPlayer] CSV not found, skipped: {path}");
                continue;
            }

            // 1) 캐릭터 복제 + 처음 자세 복원
            GameObject clone = Instantiate(templateChar, spawnRoot.transform);
            clone.name = $"{templateChar.name}_{e.label}";
            clone.SetActive(true);
            ApplyRestPose(clone);
            Actor actor = clone.GetComponent<Actor>();

            // 2) 컨트롤러: 템플릿 컨트롤러가 캐릭터에 붙어 있었다면 함께 복제된 것을 쓰고, 아니면 새로 붙인다
            BlazeDataExtraction c = clone.GetComponentInChildren<BlazeDataExtraction>(true);
            if (c == null)
            {
                c = clone.AddComponent<BlazeDataExtraction>(); // Awake → Setup()에서 _BlazeMotionData 생성
                CopySettings(templateController, c);
            }
            c.Character = actor;
            c.human_size_scale = templateController.human_size_scale;
            c.StartFrame = templateController.StartFrame;
            c.worldOffset = new Vector3((i - (n - 1) * 0.5f) * spacing, 0f, 0f);
            c.b_play = false;

            BlazePoseSkeletonBuilder builder = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
            c.skel_build_bp = builder;

            if (capsulePlaceholders == null)
            {
                capsulePlaceholders = new List<GameObject>();
                GameObject phRoot = new GameObject("_capsule_placeholders");
                phRoot.transform.SetParent(spawnRoot.transform, false);
                phRoot.SetActive(false);
                for (int k = 0; k < builder.blazePoseBones.GetLength(0); k++)
                {
                    GameObject ph = new GameObject($"placeholder_{k}");
                    ph.transform.SetParent(phRoot.transform, false);
                    capsulePlaceholders.Add(ph);
                }
            }
            c.capsules = new List<GameObject>(capsulePlaceholders);

            if (c._BlazeMotionData == null)
                c._BlazeMotionData = ScriptableObject.CreateInstance<BlazePoseDataFile>();
            c._BlazeMotionData.SetSingleFile(path);
            ApplyOptions(c);

            // 3) 머리 위 라벨
            Transform head = null;
            Animator anim = clone.GetComponentInChildren<Animator>();
            if (anim != null && anim.isHuman) head = anim.GetBoneTransform(HumanBodyBones.Head);
            if (head == null) head = clone.transform;
            TextMesh tm = CreateLabel(e, font);

            controllers.Add(c);
            builders.Add(builder);
            heads.Add(head);
            labels.Add(tm);
        }

        if (controllers.Count == 0)
        {
            Debug.LogError("[MultiVersionPlayer] 재생할 CSV가 없습니다. csvFolder를 확인하세요.");
            Clear();
            return;
        }

        // 4) 템플릿 캐릭터 비활성화 (겹침 방지) + 템플릿 재생 정지
        templateWasActive = templateChar.activeSelf;
        templateController.b_play = false;
        templateChar.SetActive(false);

        // 5) 같은 프레임에서 모두 시작 → 다음 FixedUpdate부터 동시에 진행
        foreach (BlazeDataExtraction c in controllers) c.StartPlayback();
        shownIsFrame = false;
        lastOptionsHash = OptionsHash();
        UpdateLabels();

        Debug.Log($"[MultiVersionPlayer] Spawned & playing {controllers.Count} versions.");
    }

    // 손·팔 옵션과 뼈대 표시를 복제본에 똑같이 적용 (Spawn 때 + 매 LateUpdate)
    private void ApplyOptions(BlazeDataExtraction c)
    {
        if (c == null) return;
        c.applyHandRotation = applyHandRotation;
        c.applyHandIK = applyHandIK;
        c.claspAssist = claspAssist;
        c.claspThreshold = claspThreshold;
        c.handGap = handGap;
        c.ikBodyScale = ikBodyScale;
        if (c.Character != null) c.Character.DrawSkeleton = !hideActorSkeleton;
    }

    private int OptionsHash()
    {
        unchecked
        {
            int h = (applyHandRotation ? 1 : 0) | (applyHandIK ? 2 : 0) | (claspAssist ? 4 : 0) | (hideActorSkeleton ? 8 : 0) | (ikBodyScale ? 16 : 0);
            h = h * 31 + claspThreshold.GetHashCode();
            h = h * 31 + handGap.GetHashCode();
            return h;
        }
    }

    private void RedrawShownFrame()
    {
        int f = CurrentFrame();
        if (f < 0) return;
        if (!shownIsFrame) f -= 1;
        if (f < 0) return;
        GoToFrame(f);
    }

    private static void CopySettings(BlazeDataExtraction src, BlazeDataExtraction dst)
    {
        dst.Framerate = src.Framerate;
        dst.StartFrame = src.StartFrame;
        dst.human_size_scale = src.human_size_scale;
        dst.cube_scale = src.cube_scale;
        dst.bone_size = src.bone_size;
        dst.capsuleRadius = src.capsuleRadius;
        dst.capsulePrefab = src.capsulePrefab;
    }

    private TextMesh CreateLabel(Entry e, Font font)
    {
        GameObject go = new GameObject($"Label_{e.label}");
        go.transform.SetParent(spawnRoot.transform, false);
        TextMesh tm = go.AddComponent<TextMesh>();
        tm.text = e.label;
        tm.font = font;
        tm.fontSize = 64;
        tm.characterSize = labelSize;
        tm.anchor = TextAnchor.LowerCenter;
        tm.alignment = TextAlignment.Center;
        tm.color = e.color;
        MeshRenderer mr = go.GetComponent<MeshRenderer>();
        if (mr == null) mr = go.AddComponent<MeshRenderer>();
        if (font != null) mr.sharedMaterial = font.material;
        return tm;
    }

    // ------------------------------------------------------------------
    // Pause / Resume, Go to frame, Clear
    // ------------------------------------------------------------------
    public bool AnyPlaying()
    {
        foreach (BlazeDataExtraction c in controllers)
            if (c != null && c.b_play) return true;
        return false;
    }

    public void PauseResumeAll()
    {
        if (!IsSpawned) return;

        if (AnyPlaying())
        {
            foreach (BlazeDataExtraction c in controllers)
                if (c != null) c.b_play = false;
            shownIsFrame = false; // 재생 중이었으므로 보이는 프레임 = Frame - 1
            return;
        }

        // 하나라도 끝났거나 아직 데이터를 안 읽었으면 모두 StartFrame부터 다시 (동기 유지)
        bool restart = false;
        foreach (BlazeDataExtraction c in controllers)
        {
            if (c == null) continue;
            Dictionary<int, List<Vector3>> fd = c._BlazeMotionData != null ? c._BlazeMotionData.frameDict : null;
            if (fd == null || c.Frame >= fd.Count) restart = true;
        }
        foreach (BlazeDataExtraction c in controllers)
        {
            if (c == null) continue;
            if (restart) c.Frame = c.StartFrame;
            c.b_play = true;
        }
        shownIsFrame = false;
    }

    public void GoToFrame(int f)
    {
        if (!IsSpawned) return;
        gotoFrame = f;
        shownIsFrame = true;
        foreach (BlazeDataExtraction c in controllers)
        {
            if (c == null || c._BlazeMotionData == null) continue;
            BlazePoseDataFile data = c._BlazeMotionData;
            if (data.frameDict == null || data.frameDict.Count == 0)
                data.ImportCSVData(data.selectedData, 1.0f); // Feed와 같은 scale
            if (data.frameDict == null || data.frameDict.Count == 0) continue;

            int ff = Mathf.Clamp(f, 0, data.frameDict.Count - 1);
            List<Vector3> pose;
            if (!data.frameDict.TryGetValue(ff, out pose)) continue;

            c.Frame = ff;
            c.UpdateBlazePose(c.skel_build_bp, pose.ToArray());
        }
        UpdateLabels();
    }

    public int CurrentFrame()
    {
        foreach (BlazeDataExtraction c in controllers)
            if (c != null) return c.Frame;
        return -1;
    }

    public int TotalFrames()
    {
        foreach (BlazeDataExtraction c in controllers)
            if (c != null && c._BlazeMotionData != null && c._BlazeMotionData.frameDict != null)
                return c._BlazeMotionData.frameDict.Count;
        return -1;
    }

    public void Clear()
    {
        foreach (BlazeDataExtraction c in controllers)
        {
            if (c == null) continue;
            c.b_play = false;
            if (c._BlazeMotionData != null) DestroyObj(c._BlazeMotionData);
        }
        foreach (BlazePoseSkeletonBuilder b in builders)
            if (b != null) DestroyObj(b);

        if (spawnRoot != null) DestroyObj(spawnRoot);
        spawnRoot = null;
        controllers.Clear();
        builders.Clear();
        heads.Clear();
        labels.Clear();

        if (templateController != null && templateController.Character != null)
            templateController.Character.gameObject.SetActive(templateWasActive);
    }

    private static void DestroyObj(Object o)
    {
        if (Application.isPlaying) Destroy(o);
        else DestroyImmediate(o);
    }

    // ------------------------------------------------------------------
    // 매 프레임: 라벨 위치, 매핑 보호
    // ------------------------------------------------------------------
    private void LateUpdate()
    {
        if (!IsSpawned) return;

        // 재생 중 복제본을 Hierarchy에서 선택하면 BlazeDataExtraction 에디터의 Awake가
        // skel_build_bp를 빈 것으로 바꾼다(기존 코드). 그러면 그 캐릭터가 멈추므로 원래 매핑으로 되돌린다.
        for (int i = 0; i < controllers.Count; i++)
        {
            if (controllers[i] != null && controllers[i].skel_build_bp != builders[i])
                controllers[i].skel_build_bp = builders[i];
            ApplyOptions(controllers[i]); // 재생 중 체크박스를 바꿔도 모든 복제본이 같은 설정
        }

        // 멈춘 상태에서 옵션을 바꾸면 지금 보이는 프레임을 다시 그려 바로 비교할 수 있게 한다
        int h = OptionsHash();
        if (h != lastOptionsHash)
        {
            lastOptionsHash = h;
            if (!AnyPlaying()) RedrawShownFrame();
        }
        UpdateLabels();
    }

    private void UpdateLabels()
    {
        Camera cam = Camera.main;
        for (int i = 0; i < labels.Count; i++)
        {
            if (labels[i] == null || heads[i] == null) continue;
            labels[i].characterSize = labelSize;
            labels[i].transform.position = heads[i].position + Vector3.up * labelHeight;
            if (cam != null) labels[i].transform.rotation = cam.transform.rotation; // 카메라를 향하게
        }
    }

    // ------------------------------------------------------------------
    // 템플릿의 처음 자세 저장/복원
    // ------------------------------------------------------------------
    private void SnapshotRestPose()
    {
        if (templateController == null || templateController.Character == null) return;
        Transform root = templateController.Character.transform;
        Transform[] ts = root.GetComponentsInChildren<Transform>(true);
        restLocalPos = new Vector3[ts.Length];
        restLocalRot = new Quaternion[ts.Length];
        restLocalScale = new Vector3[ts.Length];
        for (int i = 0; i < ts.Length; i++)
        {
            restLocalPos[i] = ts[i].localPosition;
            restLocalRot[i] = ts[i].localRotation;
            restLocalScale[i] = ts[i].localScale;
        }
        restRootPos = root.position;
        restRootRot = root.rotation;
    }

    private void ApplyRestPose(GameObject clone)
    {
        if (restLocalPos == null) return;
        Transform[] ts = clone.GetComponentsInChildren<Transform>(true);
        if (ts.Length != restLocalPos.Length)
        {
            Debug.LogWarning("[MultiVersionPlayer] 복제본 계층이 템플릿과 달라 처음 자세를 복원하지 못했습니다.");
            return;
        }
        for (int i = 1; i < ts.Length; i++)
        {
            ts[i].localPosition = restLocalPos[i];
            ts[i].localRotation = restLocalRot[i];
            ts[i].localScale = restLocalScale[i];
        }
        ts[0].SetPositionAndRotation(restRootPos, restRootRot);
        ts[0].localScale = restLocalScale[0];
    }

#if UNITY_EDITOR
    [CustomEditor(typeof(MultiVersionPlayer))]
    public class MultiVersionPlayer_Editor : Editor
    {
        public override bool RequiresConstantRepaint()
        {
            return Application.isPlaying; // 재생 중 현재 프레임 표시 갱신
        }

        public override void OnInspectorGUI()
        {
            MultiVersionPlayer p = (MultiVersionPlayer)target;

            DrawDefaultInspector();

            EditorGUILayout.Space(6);
            if (GUILayout.Button("Browse CSV Folder"))
            {
                // OnInspectorGUI 안에서 바로 패널을 열면 레이아웃 오류가 나므로 delayCall 사용 (BlazePoseDataFile과 같은 방식)
                EditorApplication.delayCall += () =>
                {
                    string folder = EditorUtility.OpenFolderPanel("CSV Folder", p.ResolveFolder(), "");
                    if (!string.IsNullOrEmpty(folder))
                    {
                        Undo.RecordObject(p, "Set CSV Folder");
                        p.csvFolder = folder;
                        EditorUtility.SetDirty(p);
                    }
                };
            }

            // 파일 확인
            string resolved = p.ResolveFolder();
            EditorGUILayout.HelpBox("CSV folder: " + resolved, Directory.Exists(resolved) ? MessageType.None : MessageType.Warning);
            foreach (Entry e in p.entries)
            {
                bool ok = File.Exists(p.EntryPath(e));
                EditorGUILayout.LabelField((ok ? "OK       " : "MISSING  ") + e.label, e.fileName);
            }

            EditorGUILayout.Space(6);
            if (!Application.isPlaying)
                EditorGUILayout.HelpBox("Play 모드에서 버튼이 활성화됩니다.", MessageType.Info);

            using (new EditorGUI.DisabledScope(!Application.isPlaying))
            {
                if (GUILayout.Button("Spawn & Play All", GUILayout.Height(28)))
                    p.SpawnAndPlayAll();

                using (new EditorGUI.DisabledScope(!p.IsSpawned))
                {
                    if (GUILayout.Button("Pause / Resume All"))
                        p.PauseResumeAll();

                    EditorGUILayout.BeginHorizontal();
                    p.gotoFrame = EditorGUILayout.IntField("Go to frame", p.gotoFrame);
                    if (GUILayout.Button("Go", GUILayout.Width(40))) p.GoToFrame(p.gotoFrame);
                    if (GUILayout.Button("152", GUILayout.Width(45))) p.GoToFrame(152);
                    if (GUILayout.Button("217", GUILayout.Width(45))) p.GoToFrame(217);
                    EditorGUILayout.EndHorizontal();

                    if (GUILayout.Button("Clear"))
                        p.Clear();
                }
            }

            if (p.IsSpawned)
            {
                EditorGUILayout.HelpBox($"Versions: {p.Count}   Frame: {p.CurrentFrame()} / {p.TotalFrames()}   {(p.AnyPlaying() ? "playing" : "paused")}", MessageType.None);
            }
        }
    }
#endif
}
