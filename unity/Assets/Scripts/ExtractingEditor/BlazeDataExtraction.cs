using System;
using System.Collections;
using System.Collections.Generic;
//using System.Diagnostics;
using System.IO;
using System.Text;
using Unity.VisualScripting;
using UnityEditor;
using UnityEditor.Experimental.GraphView;
using UnityEditorInternal;
using UnityEngine;
using UnityEngine.TextCore.Text;
//using System.Diagnostics;

public class BlazeDataExtraction : RealTimeAnimation
{
    public bool b_play = false;
    public int StartFrame = 1;
    public BlazePoseDataFile _BlazeMotionData;
    public Actor Character;

    // joint root cubes
    public Transform jointRoot;
    public float cube_scale = 0.02f;
    public float human_size_scale = 5f;
    public float bone_size = 0.12f;

    // 여러 버전을 나란히 재생할 때 캐릭터를 옮기는 오프셋 (Unity 좌표, human_size_scale 적용 후 더함)
    // 기본값 0 → 기존 동작과 같음
    public Vector3 worldOffset = Vector3.zero;

    // ---- 손 방향 / 팔 IK (기본값 false → 기존 동작과 같음. MultiVersionPlayer에서만 켠다) ----
    [Header("Hand / Arm (default off = original behavior)")]
    [Tooltip("손 방향 적용: 손목 → (검지 + 새끼)/2, 검지-새끼 방향으로 비틀림(roll)도 맞춤")]
    public bool applyHandRotation = false;
    [Tooltip("손 위치 IK: 캐릭터 손이 데이터 손목(팔 길이 비율로 스케일)을 따라가게 2-bone IK")]
    public bool applyHandIK = false;
    [Tooltip("손 모은 프레임에서 두 손 목표를 가운데로 당김 (켜면 모든 버전의 손이 모여 E4/E9 차이가 사라짐)")]
    public bool claspAssist = false;
    [Tooltip("두 데이터 손목 거리 < 데이터 어깨폭 × claspThreshold 이면 손 모은 프레임으로 봄")]
    public float claspThreshold = 0.6f;
    [Tooltip("claspAssist에서 두 손 목표 사이 간격 (m, human_size_scale을 곱해 Unity 단위로 사용)")]
    public float handGap = 0.05f;
    [Tooltip("손 IK 목표를 어깨 중점 + 어깨폭 비율 하나로 계산 (true, 권장). false면 팔마다 팔 길이 비율로 계산(이전 방식, 팔이 긴 캐릭터에서 X자 교차)")]
    public bool ikBodyScale = true;

    // 손 rest 정보 (CaptureRestPose에서 캐릭터 본으로 구함). key = 캐릭터 bone index
    private Dictionary<int, Vector3> handRestDir = new Dictionary<int, Vector3>();
    private Dictionary<int, Vector3> handRestSide = new Dictionary<int, Vector3>(); // 검지 - 새끼 (없으면 key 없음)
    private Dictionary<int, Quaternion> handRestLocalRot = new Dictionary<int, Quaternion>(); // 옵션을 끌 때 복귀용
    private bool handRotationDirty = false;

    // 팔 정의: (어깨, 팔꿈치, 손목, 검지, 새끼) BlazePose index
    private static readonly int[,] armJoints = new int[,]
    {
        {11, 13, 15, 19, 17}, // left
        {12, 14, 16, 20, 18}, // right
    };

    public GameObject capsulePrefab;     // 기본 캡슐 프리팹
    [SerializeField] 
    public List<GameObject> capsules = new List<GameObject>();
    public float capsuleRadius = 0.15f;


    private List<GameObject> jointCubes = new List<GameObject>();
    public BlazePoseSkeletonBuilder skel_build_bp;

    // 회전 리타게팅용 캐시
    private Dictionary<int, Quaternion> boneRestRotations = new Dictionary<int, Quaternion>();
    private Dictionary<int, Vector3> boneRestDir = new Dictionary<int, Vector3>(); // 본이 바라보는 기본 방향
    private bool restPoseCaptured = false;

    // Blaze index별로 "어느 자식을 보고 방향을 잡을지" 정의
    // (부모 Blaze → 자식 Blaze)
    private static readonly Dictionary<int, int> directionChildMap = new Dictionary<int, int>
    {
        {11, 13}, // LeftUpperArm  -> LeftElbow
        {13, 15}, // LeftLowerArm  -> LeftWrist
        {12, 14}, // RightUpperArm -> RightElbow
        {14, 16}, // RightLowerArm -> RightWrist
        {23, 25}, // LeftUpperLeg  -> LeftKnee
        {25, 27}, // LeftLowerLeg  -> LeftAnkle
        {24, 26}, // RightUpperLeg -> RightKnee
        {26, 28}, // RightLowerLeg -> RightAnkle
        {27, 31}, // LeftFoot -> LeftToes
        {28, 32}, // RightFoot -> RightToes
    };

    protected override void Setup()
    {
        _BlazeMotionData = ScriptableObject.CreateInstance<BlazePoseDataFile>();
        b_play = false;
        cube_scale = 0.02f;
    }
    protected override void Close()
    {

    }
    
    //feed functions
    Vector3 ConvertBlazeToUnity(Vector3 bp)
    {
        // y축 반전, z축 방향 전환 (필요 시)
        return new Vector3(-bp.x, bp.y, -bp.z);
    }
    public void UpdateCubes(Transform jointRoot, Vector3[] currentPose)
    {
        if (jointRoot == null)
        {
            Debug.LogWarning(" joint_root is null. Please assign it first.");
            return;
        }

        if (currentPose == null || currentPose.Length == 0)
        {
            Debug.LogWarning("currentPose is empty.");
            return;
        }

        // joint_root 아래의 자식들 중 joint_i 이름을 가진 오브젝트를 찾아 업데이트
        for (int i = 0; i < currentPose.Length; i++)
        {
            Transform joint = jointRoot.Find($"joint_{i}");
            if (joint != null)
            {
                Vector3 position_blaze_to_unity = ConvertBlazeToUnity(currentPose[i])*human_size_scale;
                joint.localPosition = position_blaze_to_unity;
                joint.transform.localScale = new Vector3(capsuleRadius, capsuleRadius, capsuleRadius);
            
            }
            else
            {
                Debug.LogWarning($"⚠️ joint_{i} not found under {jointRoot.name}");
            }
        }
    }
    public Quaternion ComputeRotation(Vector3[] worldJointPos)
    {
        // 1. compute forward
        Vector3 leftShoulder = worldJointPos[11];
        Vector3 rightShoulder = worldJointPos[12];
        Vector3 leftHip = worldJointPos[23];
        Vector3 rightHip = worldJointPos[24];
        // 1.1. right vector
        Vector3 right_axis = rightShoulder - leftShoulder;
        right_axis[1] = 0; // horizontal projection of shoulder vector
        right_axis = right_axis.normalized;
        // 1.2. up vector
        Vector3 shoulder_center = (leftShoulder + rightShoulder)/2;
        Vector3 hip_center      = (leftHip + rightHip)/2;
        Vector3 up = (shoulder_center - hip_center).normalized;
        // 1.3. compute forward & orthogonalized up axis
        Vector3 forward_axis = Vector3.Cross(right_axis,up).normalized;
        Vector3 up_axis = Vector3.Cross(forward_axis,right_axis).normalized;

        // 2. compute rotation
        Matrix4x4 rotMatrix = Matrix4x4.identity;
        rotMatrix.SetColumn(0, new Vector4(right_axis.x, right_axis.y, right_axis.z, 0f));     // X axis
        rotMatrix.SetColumn(1, new Vector4(up_axis.x,    up_axis.y,    up_axis.z,    0f));     // Y axis
        rotMatrix.SetColumn(2, new Vector4(forward_axis.x, forward_axis.y, forward_axis.z, 0f)); // Z axis
        rotMatrix.SetColumn(3, new Vector4(0,0,0,1));
        
        return rotMatrix.rotation;
    }
    Vector3 ToPelvisLocal(Vector3 worldJoint, Quaternion pelvisRot, Vector3 pelvisPos)
    {
        // 1) translation 제거
        Vector3 p = worldJoint - pelvisPos;

        // 2) rotation 역변환 적용
        //   world → local 이므로 inverse 회전 적용
        return Quaternion.Inverse(pelvisRot) * p;
    }

    public void ComputeLocalPositions(Vector3[] worldJointPos, out Matrix4x4 origin, out Vector3[] localJointPos)
    {
        int hipL = 23;
        int hipR = 24;
        // pelvis position
        Vector3 hipPos = (worldJointPos[hipL] + worldJointPos[hipR]) * 0.5f;
        // pelvis rotation
        Quaternion hipRot = ComputeRotation(worldJointPos);
        // pelvis world origin
        Matrix4x4 pelvis = Matrix4x4.identity; 
        pelvis.SetTRS(hipPos,hipRot,pelvis.GetScale());
        origin = pelvis;
        // compute local positions
        Vector3[] _localJntPos = new Vector3[worldJointPos.Length];
        for (int i=0; i <worldJointPos.Length; i++)
        {
            _localJntPos[i] = ToPelvisLocal(worldJointPos[i],hipRot,hipPos);
        }
        localJointPos = _localJntPos;

    }
    public void UpdateBlazePose(BlazePoseSkeletonBuilder skel_bp, Vector3[] currentPose)
    {
        if (currentPose == null || currentPose.Length == 0) return;
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0) return;
        if (Character == null || Character.Bones == null) return;

        // 첫 프레임에 아직 캡처 안 했으면 T-pose 기준 정보 저장
        if (!restPoseCaptured)
        {
            CaptureRestPose(skel_bp);
        }

        // 1) BlazePose 좌표를 Unity 좌표로 모두 변환
        Vector3[] worldJointPos = new Vector3[currentPose.Length];
        for (int i = 0; i < currentPose.Length; i++)
        {
            worldJointPos[i] = ConvertBlazeToUnity(currentPose[i]) * human_size_scale + worldOffset;
        }

        // 2) compute pelvis origin
        Matrix4x4 pelvis = Matrix4x4.identity;
        Vector3[] local_positions = new Vector3[currentPose.Length];
        ComputeLocalPositions(worldJointPos,out pelvis,out local_positions);
        Character.Bones[2].Transform.SetPositionAndRotation(pelvis.GetPosition(),pelvis.rotation);

        // 3) 각 본의 회전을 방향 벡터 기반으로 갱신
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue;

            if (parentBlaze < 0 || parentBlaze >= worldJointPos.Length) continue;
            if (childBlaze < 0 || childBlaze >= worldJointPos.Length) continue;

            if (!boneRestRotations.ContainsKey(parentBone) ||
                !boneRestDir.ContainsKey(parentBone))
                continue;

            // BlazePose 기준 현재 방향 (부모 -> 자식)
            Vector3 targetDir = worldJointPos[childBlaze] - worldJointPos[parentBlaze];
            if (targetDir.sqrMagnitude < 1e-6f) continue;
            targetDir.Normalize();

            // 캐릭터 기본 포즈에서의 방향 / 회전
            Vector3 restDir = boneRestDir[parentBone];
            Quaternion restRot = boneRestRotations[parentBone];

            // 기본 방향 -> 현재 방향으로 회전 델타 계산
            Quaternion delta = Quaternion.FromToRotation(pelvis.rotation * restDir, targetDir);
            
            // 최종 회전 = 델타 * 기본 회전
            Character.Bones[parentBone].Transform.rotation = delta * pelvis.rotation * restRot;
        }

        // 4) (옵션) 손 방향, 손 위치 IK. 둘 다 끄면 위까지만 실행되어 기존과 같다.
        if (applyHandRotation)
        {
            for (int arm = 0; arm < 2; arm++) ApplyHandRotation(skel_bp, worldJointPos, pelvis.rotation, arm);
            handRotationDirty = true;
        }
        else if (handRotationDirty)
        {
            // 재생 중 손 방향 옵션을 끈 경우: 손 local 회전을 rest로 되돌려 기존 동작(손이 아래팔을 따라감)으로 복귀
            foreach (var kv in handRestLocalRot)
                if (kv.Key >= 0 && kv.Key < Character.Bones.Length) Character.Bones[kv.Key].Transform.localRotation = kv.Value;
            handRotationDirty = false;
        }
        if (applyHandIK)
        {
            ApplyArmIK(skel_bp, worldJointPos, pelvis.rotation);
        }
    }

    // ------------------------------------------------------------------
    // 손 방향 (수정 1)
    // ------------------------------------------------------------------
    // 캐릭터 bone index를 찾는다 (없으면 -1)
    int MappedBone(BlazePoseSkeletonBuilder skel_bp, int blaze)
    {
        int b;
        if (skel_bp.boneMap.TryGetValue(blaze, out b) && b >= 0 && b < Character.Bones.Length && Character.Bones[b] != null)
            return b;
        return -1;
    }

    // 손 하나의 world 회전을 데이터 손 방향(+ roll)에 맞춘다. arm: 0 = left, 1 = right
    void ApplyHandRotation(BlazePoseSkeletonBuilder skel_bp, Vector3[] worldJointPos, Quaternion pelvisRot, int arm)
    {
        int wrist = armJoints[arm, 2], index = armJoints[arm, 3], pinky = armJoints[arm, 4];
        if (worldJointPos.Length <= Mathf.Max(wrist, Mathf.Max(index, pinky))) return;

        int hand = MappedBone(skel_bp, wrist);
        if (hand < 0) return;
        if (!handRestDir.ContainsKey(hand) || !boneRestRotations.ContainsKey(hand)) return;

        // 데이터: 손목 → (검지 + 새끼)/2
        Vector3 targetDir = (worldJointPos[index] + worldJointPos[pinky]) * 0.5f - worldJointPos[wrist];
        if (targetDir.sqrMagnitude < 1e-8f) return;
        targetDir.Normalize();

        Vector3 restDir = pelvisRot * handRestDir[hand];
        Quaternion delta = Quaternion.FromToRotation(restDir, targetDir);

        // roll: 검지 - 새끼 방향을 맞춘다 (캐릭터 손가락 본이 있을 때만)
        if (handRestSide.ContainsKey(hand))
        {
            Vector3 targetSide = worldJointPos[index] - worldJointPos[pinky];
            Vector3 restSide = pelvisRot * handRestSide[hand];
            if (Vector3.Cross(targetDir, targetSide).sqrMagnitude > 1e-10f &&
                Vector3.Cross(restDir, restSide).sqrMagnitude > 1e-10f)
            {
                // LookRotation(forward, up): forward = 손 방향, up = 검지-새끼를 forward에 직교화한 것
                delta = Quaternion.LookRotation(targetDir, targetSide) *
                        Quaternion.Inverse(Quaternion.LookRotation(restDir, restSide));
            }
        }

        Character.Bones[hand].Transform.rotation = delta * pelvisRot * boneRestRotations[hand];
    }

    // ------------------------------------------------------------------
    // 손 위치 IK (수정 2)
    // ------------------------------------------------------------------
    void ApplyArmIK(BlazePoseSkeletonBuilder skel_bp, Vector3[] worldJointPos, Quaternion pelvisRot)
    {
        if (worldJointPos.Length <= 20) return;

        Transform[] up = new Transform[2], low = new Transform[2], hand = new Transform[2];
        Vector3[] target = new Vector3[2];
        bool[] ok = new bool[2];

        // 1) 팔마다 목표 = 캐릭터 어깨 + (데이터 손목 - 데이터 어깨) × s
        //    s = (캐릭터 위팔 + 아래팔) / (이 프레임 데이터 위팔 + 아래팔)
        for (int arm = 0; arm < 2; arm++)
        {
            int jS = armJoints[arm, 0], jE = armJoints[arm, 1], jW = armJoints[arm, 2];
            int bS = MappedBone(skel_bp, jS), bE = MappedBone(skel_bp, jE), bW = MappedBone(skel_bp, jW);
            if (bS < 0 || bE < 0 || bW < 0) continue;

            up[arm] = Character.Bones[bS].Transform;
            low[arm] = Character.Bones[bE].Transform;
            hand[arm] = Character.Bones[bW].Transform;

            float charLen = Vector3.Distance(up[arm].position, low[arm].position) +
                            Vector3.Distance(low[arm].position, hand[arm].position);
            float dataLen = Vector3.Distance(worldJointPos[jS], worldJointPos[jE]) +
                            Vector3.Distance(worldJointPos[jE], worldJointPos[jW]);
            if (charLen < 1e-6f || dataLen < 1e-6f) continue;

            float s = charLen / dataLen;
            target[arm] = up[arm].position + (worldJointPos[jW] - worldJointPos[jS]) * s;
            ok[arm] = true;
        }

        // 1b) ikBodyScale: 두 손 목표를 "어깨 중점 기준 + 어깨폭 비율 하나"로 다시 계산한다.
        //     팔마다 따로 늘리면(위 1) 캐릭터 팔이 데이터보다 길 때(어깨폭 대비) 손이 몸 중앙을 넘어가 X자로 교차한다.
        //     같은 비율을 쓰면 데이터에서 두 손의 상대 위치(교차 여부, 앞뒤 차)가 그대로 유지된다.
        if (ikBodyScale && ok[0] && ok[1])
        {
            float avatarW = Vector3.Distance(up[0].position, up[1].position);
            float dataW = Vector3.Distance(worldJointPos[11], worldJointPos[12]);
            if (avatarW > 1e-6f && dataW > 1e-6f)
            {
                float sb = avatarW / dataW;
                Vector3 avatarMid = (up[0].position + up[1].position) * 0.5f;
                Vector3 dataMid = (worldJointPos[11] + worldJointPos[12]) * 0.5f;
                for (int arm = 0; arm < 2; arm++)
                    target[arm] = avatarMid + (worldJointPos[armJoints[arm, 2]] - dataMid) * sb;
            }
        }

        // 2) (옵션) 손 모은 프레임: 두 목표를 가운데로 당김
        if (claspAssist && ok[0] && ok[1])
        {
            float wristDist = Vector3.Distance(worldJointPos[15], worldJointPos[16]);
            float shoulderW = Vector3.Distance(worldJointPos[11], worldJointPos[12]);
            if (wristDist < shoulderW * claspThreshold)
            {
                Vector3 mid = (target[0] + target[1]) * 0.5f;
                Vector3 lr = target[0] - target[1];
                if (lr.sqrMagnitude < 1e-10f) lr = worldJointPos[15] - worldJointPos[16];
                if (lr.sqrMagnitude < 1e-10f) lr = pelvisRot * Vector3.right;
                float gap = Mathf.Min(lr.magnitude, handGap * human_size_scale);
                lr.Normalize();
                target[0] = mid + lr * (gap * 0.5f);
                target[1] = mid - lr * (gap * 0.5f);
            }
        }

        // 3) 2-bone IK + 손 방향 다시 적용
        for (int arm = 0; arm < 2; arm++)
        {
            if (!ok[arm]) continue;

            SolveTwoBoneIK(up[arm], low[arm], hand[arm], target[arm]);

            // IK가 위팔·아래팔을 돌리면 손도 따라 돌아가므로 손 방향을 다시 맞춘다.
            // (손 방향 옵션이 꺼져 있으면 손은 기존처럼 아래팔을 따라간다: local 회전 = rest)
            if (applyHandRotation) ApplyHandRotation(skel_bp, worldJointPos, pelvisRot, arm);
        }
    }

    // 2-bone IK (코사인 법칙). pole = 현재(회전 적용 후) 팔꿈치 위치. 도달 불가면 목표를 팔 길이 안으로 당김
    static void SolveTwoBoneIK(Transform upper, Transform lower, Transform end, Vector3 target)
    {
        Vector3 S = upper.position, E = lower.position, H = end.position;
        float L1 = Vector3.Distance(S, E), L2 = Vector3.Distance(E, H);
        if (L1 < 1e-6f || L2 < 1e-6f) return;

        Vector3 toT = target - S;
        float d = toT.magnitude;
        Vector3 dir = d > 1e-6f ? toT / d : (H - S).normalized;
        if (dir.sqrMagnitude < 1e-10f) return;

        // 도달 가능 범위 [|L1-L2|, L1+L2] 안으로
        float eps = 1e-4f * (L1 + L2);
        d = Mathf.Clamp(d, Mathf.Abs(L1 - L2) + eps, L1 + L2 - eps);

        // 굽는 방향: 현재 팔꿈치에서 어깨-목표 직선에 수직인 성분
        Vector3 pole = E - S;
        Vector3 bend = pole - dir * Vector3.Dot(pole, dir);
        if (bend.sqrMagnitude < 1e-10f)
        {
            bend = Vector3.Cross(dir, Vector3.up);
            if (bend.sqrMagnitude < 1e-10f) bend = Vector3.Cross(dir, Vector3.forward);
        }
        bend.Normalize();

        float cosA = Mathf.Clamp((L1 * L1 + d * d - L2 * L2) / (2f * L1 * d), -1f, 1f);
        float sinA = Mathf.Sqrt(Mathf.Max(0f, 1f - cosA * cosA));
        Vector3 newE = S + dir * (L1 * cosA) + bend * (L1 * sinA);
        Vector3 goal = S + dir * d;

        // 위팔: 현재 팔꿈치 → 새 팔꿈치
        upper.rotation = Quaternion.FromToRotation(E - S, newE - S) * upper.rotation;
        // 아래팔: (위팔 회전 후) 현재 손 → 목표
        Vector3 E2 = lower.position, H2 = end.position;
        lower.rotation = Quaternion.FromToRotation(H2 - E2, goal - E2) * lower.rotation;
    }


    public void DrawBlazeSkel(BlazePoseSkeletonBuilder skel_bp, float boneSize, Color boneColor)
    {
        // 1. boneMap이 없거나 비어있으면 바로 리턴
        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] boneMap is not initialized — skipping draw.");
            return;
        }

        // 2. blazePoseBones도 체크
        if (skel_bp.blazePoseBones == null || skel_bp.blazePoseBones.GetLength(0) == 0)
        {
            Debug.LogWarning("[DrawBlazeSkel] blazePoseBones is not defined — skipping draw.");
            return;
        }

        UltiDraw.Begin();

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= Character.Bones.Length) continue;
            if (child < 0 || child >= Character.Bones.Length) continue;
            if (Character.Bones[map_parent] == null || Character.Bones[map_child] == null) continue;

            Vector3 parentPos = Character.Bones[map_parent].Transform.position;
            Vector3 childPos = Character.Bones[map_child].Transform.position;

            float length = Vector3.Distance(parentPos, childPos);

            //UltiDraw.DrawLine(parentPos, childPos,boneSize, boneColor);

            UltiDraw.DrawBone(
                parentPos,
                Quaternion.FromToRotation(Vector3.forward, (childPos - parentPos).normalized),
                12.5f * boneSize * length,
                length,
                Color.grey
            ); // boneColor.Transparent(1f)
        }

        UltiDraw.End();
    }
    
    // Capsule visualization
    public void BuildCapsules(BlazePoseSkeletonBuilder skel_bp)
    {
        // 이전 캡슐 제거
        foreach (var cap in capsules)
            DestroyImmediate(cap);
        capsules.Clear();

        if (capsulePrefab == null)
        {
            capsulePrefab = GameObject.CreatePrimitive(PrimitiveType.Capsule);
            capsulePrefab.name = "CapsulePrefab";
            capsulePrefab.SetActive(true); // 템플릿용
        }

        GameObject capsuleRoot = new GameObject("Capsules");
        // 캡슐 생성
        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            GameObject capsule = Instantiate(capsulePrefab, capsuleRoot.transform);
            capsule.name = $"Capsule_{i}";
            capsule.transform.localScale = new Vector3(capsuleRadius, 0.05f, capsuleRadius);
            capsules.Add(capsule);
        }
    }

    public void EnsureCapsulesExist(BlazePoseSkeletonBuilder skel_bp)
    {
        if (capsules == null)
            capsules = new List<GameObject>();

        // 리스트 길이, null 요소까지 모두 체크해서 이상하면 재빌드
        bool needRebuild = false;

        int expectedCount = skel_bp.blazePoseBones.GetLength(0);

        if (capsules.Count != expectedCount)
        {
            needRebuild = true;
        }
        else
        {
            for (int i = 0; i < capsules.Count; i++)
            {
                if (capsules[i] == null)
                {
                    needRebuild = true;
                    break;
                }
            }
        }

        if (needRebuild)
        {
            Debug.Log("Capsules are missing or invalid — rebuilding.");
            BuildCapsules(skel_build_bp);
        }
        else
        {
            Debug.Log("Using existing capsules from Inspector.");
        }
    }


    public void UpdateCapsules(BlazePoseSkeletonBuilder skel_bp, Actor actor)
    {
        // 안전장치
        if (skel_bp == null || skel_bp.boneMap == null) return;
        if (capsules == null || capsules.Count == 0) return;

        for (int i = 0; i < skel_bp.blazePoseBones.GetLength(0); i++)
        {
            int parent = skel_bp.blazePoseBones[i, 0];
            int child = skel_bp.blazePoseBones[i, 1];

            // boneMap에 인덱스가 없으면 그냥 스킵
            if (!skel_bp.boneMap.ContainsKey(parent) ||
                !skel_bp.boneMap.ContainsKey(child))
            {
                continue;
            }

            int map_parent = skel_bp.boneMap[parent];
            int map_child = skel_bp.boneMap[child];

            if (parent < 0 || parent >= actor.Bones.Length) continue;
            if (child < 0 || child >= actor.Bones.Length) continue;
            if (actor.Bones[map_parent] == null || actor.Bones[map_child] == null) continue;

            // 캡슐 null 체크 방어코드
            if (i >= capsules.Count || capsules[i] == null) continue;

            Vector3 parentPos = actor.Bones[map_parent].Transform.position;
            Vector3 childPos = actor.Bones[map_child].Transform.position;

            bool isHand = false;
            UpdateCapsuleTransform(capsules[i], parentPos, childPos, isHand);
        }
    }


    // ============================
    // ③ 캡슐 위치/회전 업데이트
    // ============================
    private void UpdateCapsuleTransform(GameObject capsule, Vector3 start, Vector3 end, bool isHand)
    {
        Vector3 offset = end - start;
        Vector3 position = start + offset / 2.0f;
        capsule.transform.position = position;
        capsule.transform.rotation = Quaternion.FromToRotation(Vector3.up, offset);

        float length = offset.magnitude;
        capsule.transform.localScale = new Vector3(capsuleRadius, length / 2.0f + 0.03f, capsuleRadius);

        if (isHand && capsule.transform.childCount > 0)
        {
            Transform hand = capsule.transform.GetChild(0);
            if (hand != null)
            {
                hand.localScale = new Vector3(capsuleRadius, 1.0f, capsuleRadius);
                hand.localRotation = Quaternion.FromToRotation(Vector3.up, offset);
                hand.position = end;
            }
        }
    }

    /// <summary>
    /// 캐릭터 T-pose 상태에서
    /// - 각 본의 기본 회전
    /// - 각 본이 바라보는 기본 방향(부모→자식)
    /// 을 한 번만 저장
    /// </summary>
    public void CaptureRestPose(BlazePoseSkeletonBuilder skel_bp)
    {
        boneRestRotations.Clear();
        boneRestDir.Clear();
        restPoseCaptured = false;

        if (Character == null || Character.Bones == null)
        {
            Debug.LogWarning("[BlazeDataExtraction] Character is null, cannot capture rest pose.");
            return;
        }

        if (skel_bp == null || skel_bp.boneMap == null || skel_bp.boneMap.Count == 0)
        {
            Debug.LogWarning("[BlazeDataExtraction] skel_bp / boneMap not ready.");
            return;
        }

        // 1) 각 본의 월드 기준 기본 회전 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int boneIndex = kv.Value;
            if (boneIndex < 0 || boneIndex >= Character.Bones.Length) continue;

            Transform t = Character.Bones[boneIndex].Transform;
            boneRestRotations[boneIndex] = t.rotation;
        }

        // 2) 각 본이 바라보는 방향 저장
        foreach (var kv in skel_bp.boneMap)
        {
            int parentBlaze = kv.Key;
            int parentBone = kv.Value;

            int childBlaze;
            if (!directionChildMap.TryGetValue(parentBlaze, out childBlaze))
                continue; // Blaze joint는 방향을 정의X

            if (!skel_bp.boneMap.ContainsKey(childBlaze))
                continue; // 자식 Blaze가 매핑돼 있지 않으면 스킵

            int childBone = skel_bp.boneMap[childBlaze];

            Transform tParent = Character.Bones[parentBone].Transform;
            Transform tChild = Character.Bones[childBone].Transform;

            Vector3 dir = tChild.position - tParent.position;
            if (dir.sqrMagnitude < 1e-6f) continue;
            dir.Normalize();

            boneRestDir[parentBone] = dir;
        }

        // 3) 손 rest 방향 (손 방향 옵션용. 저장만 하므로 옵션을 끄면 재생에 영향 없음)
        CaptureHandRest(skel_bp);

        restPoseCaptured = true;
        Debug.Log("[BlazeDataExtraction] Rest pose captured.");
    }


    /// <summary>
    /// 인스펙터 "reset &amp; play animation" 버튼과 같은 동작:
    /// 휴머노이드(또는 joint_i 이름) 매핑을 만들고 StartFrame부터 재생을 시작한다.
    /// MultiVersionPlayer가 여러 복제본을 같은 프레임에 동시에 시작할 때도 이 함수를 부른다.
    /// </summary>
    public void StartPlayback()
    {
        // 에디터 Awake를 거치지 않은 복제본(AddComponent 등)은 skel_build_bp가 비어 있을 수 있음
        if (skel_build_bp == null)
        {
            skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        }

        if (Character != null)
        {
            Animator anim = Character.GetComponentInChildren<Animator>();

            if (anim != null && anim.isHuman)
            {
                // 휴머노이드 캐릭터라면 자동 Humanoid 매핑 사용
                skel_build_bp.BuildHumanoidMapping(Character, anim);
            }
            else
            {
                // 아니면 기존 매핑 사용
                skel_build_bp.BuildMapping(Character);
            }
        }

        Frame = StartFrame;
        b_play = true;
    }

    // 손 rest 방향: (중지 근위 마디, 없으면 검지 근위 마디) - 손. 손가락 본이 없으면 아래팔 → 손 방향.
    // 손 rest 옆 방향(roll용): 검지 근위 마디 - 새끼 근위 마디 (둘 다 있을 때만)
    void CaptureHandRest(BlazePoseSkeletonBuilder skel_bp)
    {
        handRestDir.Clear();
        handRestSide.Clear();
        handRestLocalRot.Clear();

        Animator anim = Character.GetComponentInChildren<Animator>();
        bool human = anim != null && anim.isHuman;

        HumanBodyBones[,] fingers = new HumanBodyBones[,]
        {   // middle, index, little
            { HumanBodyBones.LeftMiddleProximal,  HumanBodyBones.LeftIndexProximal,  HumanBodyBones.LeftLittleProximal },
            { HumanBodyBones.RightMiddleProximal, HumanBodyBones.RightIndexProximal, HumanBodyBones.RightLittleProximal },
        };

        for (int arm = 0; arm < 2; arm++)
        {
            int hand = MappedBone(skel_bp, armJoints[arm, 2]);
            if (hand < 0) continue;
            Transform tHand = Character.Bones[hand].Transform;
            handRestLocalRot[hand] = tHand.localRotation;

            Transform tMiddle = human ? anim.GetBoneTransform(fingers[arm, 0]) : null;
            Transform tIndex = human ? anim.GetBoneTransform(fingers[arm, 1]) : null;
            Transform tLittle = human ? anim.GetBoneTransform(fingers[arm, 2]) : null;

            Vector3 dir = Vector3.zero;
            if (tMiddle != null) dir = tMiddle.position - tHand.position;
            if (dir.sqrMagnitude < 1e-10f && tIndex != null) dir = tIndex.position - tHand.position;
            if (dir.sqrMagnitude < 1e-10f)
            {
                int lower = MappedBone(skel_bp, armJoints[arm, 1]);
                if (lower >= 0) dir = tHand.position - Character.Bones[lower].Transform.position;
            }
            if (dir.sqrMagnitude < 1e-10f) continue;
            handRestDir[hand] = dir.normalized;

            if (tIndex != null && tLittle != null)
            {
                Vector3 side = tIndex.position - tLittle.position;
                if (side.sqrMagnitude > 1e-10f) handRestSide[hand] = side.normalized;
            }
        }
    }

    protected override void Feed()
    {
        // Vector3 vector = _BlazeMotionData.frameDict[0][0];
        // Debug.Log("see " + vector);
        if (b_play)
        {

            // import single data from csvList;
            if (Frame == StartFrame)
            {
                _BlazeMotionData.ImportCSVData(_BlazeMotionData.selectedData, 1.0f);
                EnsureCapsulesExist(skel_build_bp);
            }

            // initialize the data
            if (Frame >= _BlazeMotionData.frameDict.Count)
            {
                b_play = false;
                return;
            }
            else
            {
                Vector3[] currentPose = _BlazeMotionData.frameDict[Frame].ToArray();

                //Debug.Log($" Frame : {Frame} , currentPose {currentPose[0]} / {currentPose.Length}");
                UpdateBlazePose(skel_build_bp, currentPose);
                
                Frame++;
            }
        }

    }
    protected override void Read()
    {
    }
    protected override void Postprocess()
    { }
    protected override void OnGUIDerived()
    { }
    protected override void OnRenderObjectDerived()
    {
        //DrawBlazeSkel(skel_build_bp, bone_size, Color.cyan);
    }

    
    [CustomEditor(typeof(BlazeDataExtraction), true)]
    public class BlazeDataExtraction_Editor : Editor
    {
        public BlazeDataExtraction Target;
        public void Awake()
        {
            Target = (BlazeDataExtraction)target;
            //Target.is_random = true;
            Target.skel_build_bp = ScriptableObject.CreateInstance<BlazePoseSkeletonBuilder>();
        }
        public override void OnInspectorGUI()
        {
            Inspector();
        }
        private void Inspector()
        {
            Utility.ResetGUIColor();
            Utility.SetGUIColor(UltiDraw.LightGrey);

            // Assigning Target Avatar
            EditorGUILayout.BeginVertical();
            Target.Character = (Actor)EditorGUILayout.ObjectField("Source Actor", Target.Character, typeof(Actor), true);
            EditorGUILayout.EndVertical();

            if (Target._BlazeMotionData != null)
            {
                //BlazeData
                Target._BlazeMotionData.MotionCSVFile_Inspector(Target.Character);
            }

            Target.human_size_scale = EditorGUILayout.FloatField("human_scale", Target.human_size_scale);

            EditorGUILayout.Space(10);

            // play button
            if (Utility.GUIButton("reset & play animation", Color.white, Color.red))
            {
                // 로직은 StartPlayback()으로 옮김 (휴머노이드 매핑 + Frame = StartFrame + b_play = true)
                Target.StartPlayback();
            }

        }

    }
}
