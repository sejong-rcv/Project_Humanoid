// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Networking;

namespace PassthroughCameraSamples.RobotPlacement
{
    internal sealed class RobotPlacementService
    {
        private readonly RobotProfile m_profile;
        private readonly CalibrationPairService m_pairService;
        private readonly GameObject m_robotPrefab;
        private readonly Transform m_configuredRobotRoot;
        private readonly Vector3 m_robotRootEulerCorrectionDegrees;
        private readonly float m_robotScale;
        private readonly bool m_useTeleportRoot;
        private readonly bool m_freezeRobotPhysics;
        private readonly bool m_disableArticulationSimulationAfterQpos;

        private Transform m_robotInstanceRoot;
        private PoseValue m_robotBaseToRobotMarker = PoseValue.Identity;
        private bool m_hasRobotBaseToRobotMarker;
        private bool m_hasTableCalibration;
        private bool m_hasRobotMarkerCalibration;
        private bool m_warnedMissingRobotBase;
        private string m_robotBaseToRightEeError = "";

        public bool IsPrepared { get; private set; }
        public string PreparationError { get; private set; } = "";
        public string LastJsonSaveStatus { get; private set; } = "json save: none";

        public string CalibrationStatus =>
            m_profile.use_table_marker_only_placement
                ? $"Table={(m_hasTableCalibration ? "ok" : "missing")}, " +
                  "RobotBase=predefined TableMarker relation"
                : $"Table={(m_hasTableCalibration ? "ok" : "missing")}, " +
                  $"RobotMarker={(m_hasRobotMarkerCalibration ? "ok" : "missing")}, " +
                  $"RobotBaseRightEE={RobotBaseRightEeStatus}";

        public bool UsesTableMarkerOnlyPlacement =>
            m_profile.use_table_marker_only_placement;

        private string RobotBaseRightEeStatus =>
            m_hasRobotBaseToRobotMarker
                ? "ok"
                : string.IsNullOrEmpty(m_robotBaseToRightEeError)
                    ? "missing"
                    : "diagnostic unavailable";

        public RobotPlacementService(
            RobotProfile profile,
            GameObject robotPrefab,
            Transform configuredRobotRoot,
            string tableCalibrationCaptureDirectoryName,
            string tableMarkerToRobotMarkerSessionFileName,
            string meanVrTableMarkerSessionFileName,
            Vector3 robotRootEulerCorrectionDegrees,
            float robotScale,
            bool useTeleportRoot,
            bool freezeRobotPhysics,
            bool disableArticulationSimulationAfterQpos)
        {
            m_profile = profile ?? RobotProfile.Default();
            m_pairService = new CalibrationPairService(
                Application.persistentDataPath,
                m_profile,
                tableCalibrationCaptureDirectoryName,
                meanVrTableMarkerSessionFileName,
                tableMarkerToRobotMarkerSessionFileName);
            m_robotPrefab = robotPrefab;
            m_configuredRobotRoot = configuredRobotRoot;
            m_robotRootEulerCorrectionDegrees = robotRootEulerCorrectionDegrees;
            m_robotScale = robotScale;
            m_useTeleportRoot = useTeleportRoot;
            m_freezeRobotPhysics = freezeRobotPhysics;
            m_disableArticulationSimulationAfterQpos = disableArticulationSimulationAfterQpos;
        }

        public IEnumerator PrepareRobot()
        {
            IsPrepared = false;
            PreparationError = "";
            m_hasRobotBaseToRobotMarker = false;
            m_robotBaseToRobotMarker = PoseValue.Identity;
            m_robotBaseToRightEeError = "";

            var qposPath = CombineStreamingPath(
                Application.streamingAssetsPath,
                m_profile.qpos_streaming_relative_path);
            string qposText = null;
            string qposLoadError = null;
            yield return LoadStreamingText(
                qposPath,
                text => qposText = text,
                error => qposLoadError = error);
            if (!string.IsNullOrEmpty(qposLoadError))
            {
                Debug.LogWarning($"RobotPlacement {qposLoadError}");
            }

            var qpos = ParseQpos(qposText, qposPath);

            var urdfPath = CombineStreamingPath(
                Application.streamingAssetsPath,
                m_profile.urdf_streaming_relative_path);
            string urdfText = null;
            string urdfLoadError = null;
            yield return LoadStreamingText(
                urdfPath,
                text => urdfText = text,
                error => urdfLoadError = error);
            if (!string.IsNullOrEmpty(urdfLoadError))
            {
                Debug.LogWarning($"RobotPlacement {urdfLoadError}");
            }

            if (!TryPrepareRobotRoot(out var rootError))
            {
                FailPreparation(rootError);
                yield break;
            }

            ConfigureRobotPhysicsForPlacement();
            DisableRobotArticulationSimulationAfterQpos();
            try
            {
                if (!RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                        m_robotInstanceRoot,
                        urdfText,
                        qpos,
                        out _,
                        out var fkSummary))
                {
                    Debug.LogWarning(
                        $"RobotPlacement failed to apply qpos with URDF FK; " +
                        $"no ArticulationBody fallback will be used. " +
                        $"{fkSummary}, urdf={urdfPath}");
                }
                else
                {
                    Debug.Log(
                        $"RobotPlacement applied qpos directly with URDF FK: " +
                        $"{fkSummary}, qpos={qposPath}, urdf={urdfPath}");
                }
            }
            catch (Exception e)
            {
                Debug.LogWarning(
                    $"RobotPlacement failed to apply qpos with URDF FK; " +
                    $"no ArticulationBody fallback will be used. " +
                    $"{e.GetType().Name}, urdf={urdfPath}");
            }

            if (m_profile.use_table_marker_only_placement)
            {
                IsPrepared = true;
                Debug.Log(
                    "RobotPlacement table-only profile: skipped RobotMarker " +
                    "mount transform preparation.");
                yield break;
            }

            var robotBaseToRightEePath = Path.Combine(
                Application.persistentDataPath,
                m_profile.robot_base_to_right_ee_relative_path);
            if (!TryLoadInputPose(
                    robotBaseToRightEePath,
                    "T_RobotBase_RightEE",
                    out var robotBaseToRightEe,
                    out var poseError))
            {
                m_robotBaseToRightEeError = poseError;
                IsPrepared = true;
                Debug.LogWarning(
                    $"RobotPlacement mounting comparison unavailable: " +
                    $"{poseError}. Pair placement remains available because " +
                    "the pair original already includes the mount transform.");
                yield break;
            }

            m_robotBaseToRightEeError = "";
            var rightEeToRobotMarker = new PoseValue(
                m_profile.right_tcp_to_detected_marker_position_meters,
                m_profile.RightTcpToDetectedMarkerRotation());
            m_robotBaseToRobotMarker = Compose(robotBaseToRightEe, rightEeToRobotMarker);
            m_hasRobotBaseToRobotMarker = true;
            IsPrepared = true;
            Debug.Log(
                $"RobotPlacement loaded mounting source: {robotBaseToRightEePath}; " +
                $"T_RobotBase_RobotMarker=T_RobotBase_RightEE*T_RightEE_RobotMarker " +
                $"{FormatPose(m_robotBaseToRobotMarker)}");
            LogRobotBaseToRightEeSourceComparison(robotBaseToRightEe);
        }

        public bool TryLoadInitialPlacement(
            out RobotPlacementPose placement,
            out string error)
        {
            placement = default;
            error = "";
            m_hasTableCalibration = false;
            m_hasRobotMarkerCalibration = false;

            if (!IsPrepared)
            {
                error = string.IsNullOrEmpty(PreparationError)
                    ? "robot preparation is incomplete"
                    : PreparationError;
                return false;
            }

            if (m_profile.use_table_marker_only_placement)
            {
                if (!m_pairService.TryResolveLatestTableMarker(
                        out var tableMarker,
                        out error))
                {
                    return false;
                }

                m_hasTableCalibration = true;
                var detectedVrTableMarkerPose = ToPoseValue(tableMarker);
                var tableMarkerFrameCorrection = new PoseValue(
                    Vector3.zero,
                    m_profile.TableMarkerFrameCorrection());
                var vrTableMarkerPose = Compose(
                    detectedVrTableMarkerPose,
                    tableMarkerFrameCorrection);
                var tableMarkerToRobotBase = new PoseValue(
                    m_profile.table_marker_to_robot_base_position_meters,
                    m_profile.TableMarkerToRobotBaseRotation());
                var vrRobotBase = Compose(vrTableMarkerPose, tableMarkerToRobotBase);
                placement = new RobotPlacementPose(
                    default,
                    vrTableMarkerPose,
                    PoseValue.Identity,
                    vrRobotBase,
                    vrRobotBase);
                Debug.Log(
                    $"RobotPlacement table-only placement selected: " +
                    $"T_VR_RobotBase=(T_VR_TableMarkerDetected*R_TableMarkerCorrection)" +
                    "*T_TableMarker_RobotBase, " +
                    $"tableDetected={FormatPose(detectedVrTableMarkerPose)}, " +
                    $"tableCorrected={FormatPose(vrTableMarkerPose)}, " +
                    $"relation={FormatPose(tableMarkerToRobotBase)}, " +
                    $"base={FormatPose(vrRobotBase)}");
                return true;
            }

            if (!m_pairService.TryResolveCurrentPair(
                    out var pair,
                    out error))
            {
                return false;
            }

            m_hasTableCalibration = true;
            m_hasRobotMarkerCalibration = true;

            var vrTableMarker = ToPoseValue(pair.vrTableMarker);
            var vrRobotMarker = ToPoseValue(pair.vrRobotMarker);
            var originalVrRobotBase = ToPoseValue(pair.originalVrRobotBase);
            var effectiveVrRobotBase = ToPoseValue(pair.effectiveVrRobotBase);

            placement = new RobotPlacementPose(
                pair,
                vrTableMarker,
                vrRobotMarker,
                originalVrRobotBase,
                effectiveVrRobotBase);
            Debug.Log(
                $"RobotPlacement pair selected: " +
                $"tableSession={pair.tableSessionId}, " +
                $"robotMarkerSession={pair.robotMarkerSessionId}, " +
                $"original={pair.originalPath}, adjusted={pair.adjustedPath}, " +
                $"hasAdjusted={pair.hasAdjusted}; " +
                $"effective={FormatPose(effectiveVrRobotBase)}");
            return true;
        }

        public void PlaceRobotBase(PoseValue vrRobotBase, bool logPlacement)
        {
            if (!IsPrepared || m_robotInstanceRoot == null)
            {
                return;
            }

            SetRobotVisible(true);
            var correctedRotation =
                vrRobotBase.rotation *
                Quaternion.Euler(m_robotRootEulerCorrectionDegrees);
            var visualRobotBasePosition =
                vrRobotBase.position + Vector3.up * m_profile.visual_ground_offset_meters;
            m_robotInstanceRoot.localScale = Vector3.one * m_robotScale;
            var robotBase = ResolveRobotBaseTransform();

            if (m_useTeleportRoot &&
                robotBase != null &&
                robotBase.TryGetComponent<ArticulationBody>(out var robotBaseBody) &&
                robotBaseBody.enabled)
            {
                robotBaseBody.TeleportRoot(
                    visualRobotBasePosition,
                    correctedRotation);
            }
            else
            {
                PlaceInstanceRootFromBasePose(
                    robotBase,
                    new PoseValue(visualRobotBasePosition, correctedRotation));
            }

            if (logPlacement)
            {
                Debug.Log(
                    $"RobotPlacement placed RobotBase '{robotBase?.name ?? "<missing>"}' " +
                    $"{FormatPose(new PoseValue(visualRobotBasePosition, correctedRotation))}, " +
                    $"visualGroundOffset={m_profile.visual_ground_offset_meters:F3}m, " +
                    $"instanceRoot={m_robotInstanceRoot.name}");
            }
        }

        public bool SaveAdjusted(
            CalibrationPairSelection pair,
            PoseValue vrRobotBase,
            string reason)
        {
            if (!IsPrepared)
            {
                LastJsonSaveStatus =
                    "adjusted pair save skipped: robot not prepared";
                Debug.LogWarning(
                    $"RobotPlacement skipped adjusted pair save ({reason}): " +
                    "robot preparation is incomplete.");
                return false;
            }

            var saved = m_pairService.SaveAdjusted(
                pair,
                ToPose(vrRobotBase),
                out var status);
            LastJsonSaveStatus = status;
            if (saved)
            {
                Debug.Log(
                    $"RobotPlacement saved adjusted pair ({reason}): " +
                    $"{status}, {FormatPose(vrRobotBase)}");
            }
            else
            {
                Debug.LogWarning(
                    $"RobotPlacement failed adjusted pair save ({reason}): " +
                    status);
            }

            return saved;
        }

        public bool DeleteAdjusted(
            CalibrationPairSelection pair,
            string reason)
        {
            var deleted = m_pairService.DeleteAdjusted(pair, out var status);
            LastJsonSaveStatus = status;
            if (deleted)
            {
                Debug.Log(
                    $"RobotPlacement reset adjusted pair ({reason}): {status}");
            }
            else
            {
                Debug.LogWarning(
                    $"RobotPlacement failed adjusted pair reset ({reason}): " +
                    status);
            }

            return deleted;
        }

        private static PoseValue ToPoseValue(Pose pose)
        {
            return new PoseValue(pose.position, pose.rotation);
        }

        private static Pose ToPose(PoseValue pose)
        {
            return new Pose(pose.position, pose.rotation);
        }

        internal static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return new PoseValue(
                a.position + a.rotation * b.position,
                a.rotation * b.rotation);
        }

        internal static PoseValue Inverse(PoseValue pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new PoseValue(
                inverseRotation * -pose.position,
                inverseRotation);
        }

        private void FailPreparation(string error)
        {
            PreparationError = error;
            IsPrepared = false;
            Debug.LogWarning($"RobotPlacement preparation failed: {error}");
        }

        private bool TryPrepareRobotRoot(out string error)
        {
            error = "";
            if (m_configuredRobotRoot != null)
            {
                return UseRobotRoot(m_configuredRobotRoot);
            }

            if (m_robotPrefab != null)
            {
                var robotRoot = UnityEngine.Object.Instantiate(m_robotPrefab).transform;
                robotRoot.name = m_robotPrefab.name;
                return UseRobotRoot(robotRoot);
            }

            var profilePrefab = Resources.Load<GameObject>($"Robots/{m_profile.robot_id}");
            if (profilePrefab != null)
            {
                var robotRoot = UnityEngine.Object.Instantiate(profilePrefab).transform;
                robotRoot.name = m_profile.robot_root_name;
                return UseRobotRoot(robotRoot);
            }

            if (!string.IsNullOrWhiteSpace(m_profile.robot_root_name))
            {
                foreach (var candidate in UnityEngine.Object.FindObjectsByType<Transform>(
                             FindObjectsInactive.Include,
                             FindObjectsSortMode.None))
                {
                    if (candidate.name == m_profile.robot_root_name && candidate.CompareTag("robot"))
                    {
                        return UseRobotRoot(candidate);
                    }
                }
            }

            error = $"robot root not found: {m_profile.robot_root_name}";
            return false;
        }

        private bool UseRobotRoot(Transform robotRoot)
        {
            m_robotInstanceRoot = robotRoot;
            m_robotInstanceRoot.gameObject.SetActive(true);
            foreach (var candidate in UnityEngine.Object.FindObjectsByType<Transform>(
                         FindObjectsInactive.Include,
                         FindObjectsSortMode.None))
            {
                if (candidate == m_robotInstanceRoot ||
                    candidate.IsChildOf(m_robotInstanceRoot) ||
                    m_robotInstanceRoot.IsChildOf(candidate) ||
                    !candidate.CompareTag("robot"))
                {
                    continue;
                }

                candidate.gameObject.SetActive(false);
            }

            return true;
        }

        private void ConfigureRobotPhysicsForPlacement()
        {
            if (!m_freezeRobotPhysics || m_robotInstanceRoot == null)
            {
                return;
            }

            var articulationBodies =
                m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.useGravity = false;
            }

            var robotBase = ResolveRobotBaseTransform();
            var robotBaseBody =
                robotBase != null ? robotBase.GetComponent<ArticulationBody>() : null;
            if (robotBaseBody != null)
            {
                robotBaseBody.immovable = true;
            }

            Debug.Log(
                $"RobotPlacement froze placement physics: bodies={articulationBodies.Length}, " +
                $"robotBase={robotBase?.name ?? "<none>"}, gravity=false, " +
                $"robotBaseImmovable={robotBaseBody != null}");
        }

        private void DisableRobotArticulationSimulationAfterQpos()
        {
            if (!m_disableArticulationSimulationAfterQpos ||
                m_robotInstanceRoot == null)
            {
                return;
            }

            var articulationBodies =
                m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.linearVelocity = Vector3.zero;
                body.angularVelocity = Vector3.zero;
                body.useGravity = false;
                body.enabled = false;
            }

            Physics.SyncTransforms();
            Debug.Log(
                $"RobotPlacement disabled ArticulationBody simulation after qpos: " +
                $"bodies={articulationBodies.Length}");
        }

        private Transform ResolveRobotBaseTransform()
        {
            if (m_robotInstanceRoot == null)
            {
                return null;
            }

            var robotBase = FindChildByName(
                m_robotInstanceRoot,
                m_profile.robot_base_transform_name);
            if (robotBase != null)
            {
                return robotBase;
            }

            if (!m_warnedMissingRobotBase)
            {
                m_warnedMissingRobotBase = true;
                Debug.LogWarning(
                    $"RobotPlacement robot base transform not found: " +
                    $"{m_profile.robot_base_transform_name}. Falling back to " +
                    $"instance root '{m_robotInstanceRoot.name}'.");
            }
            return m_robotInstanceRoot;
        }

        private void PlaceInstanceRootFromBasePose(
            Transform robotBase,
            PoseValue desiredBasePose)
        {
            if (robotBase == null || robotBase == m_robotInstanceRoot)
            {
                m_robotInstanceRoot.SetPositionAndRotation(
                    desiredBasePose.position,
                    desiredBasePose.rotation);
                return;
            }

            var instancePose = new PoseValue(
                m_robotInstanceRoot.position,
                m_robotInstanceRoot.rotation);
            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var instanceToBase = Compose(Inverse(instancePose), basePose);
            var desiredInstance = Compose(
                desiredBasePose,
                Inverse(instanceToBase));
            m_robotInstanceRoot.SetPositionAndRotation(
                desiredInstance.position,
                desiredInstance.rotation);
        }

        private void SetRobotVisible(bool visible)
        {
            if (m_robotInstanceRoot != null &&
                m_robotInstanceRoot.gameObject.activeSelf != visible)
            {
                m_robotInstanceRoot.gameObject.SetActive(visible);
            }
        }

        private void LogRobotBaseToRightEeSourceComparison(
            PoseValue loadedRobotBaseToRightEe)
        {
            var robotBase = ResolveRobotBaseTransform();
            if (!TryComputeChildPose(
                    robotBase,
                    m_profile.robot_marker_transform_name,
                    out var unityRobotBaseToRightEe))
            {
                Debug.LogWarning(
                    $"RobotPlacement T_RobotBase_RightEE compare unavailable: " +
                    $"Unity hierarchy transform '{m_profile.robot_marker_transform_name}' " +
                    "was not found. JSON FK remains authoritative.");
                return;
            }

            var delta = Compose(
                Inverse(loadedRobotBaseToRightEe),
                unityRobotBaseToRightEe);
            Debug.Log(
                $"RobotPlacement T_RobotBase_RightEE compare: " +
                $"json={FormatPose(loadedRobotBaseToRightEe)}, " +
                $"unityHierarchy={FormatPose(unityRobotBaseToRightEe)}, " +
                $"deltaPositionMm={delta.position.magnitude * 1000f:F2}, " +
                $"deltaRotationDeg=" +
                $"{Quaternion.Angle(Quaternion.identity, delta.rotation):F2}. " +
                "JSON FK remains authoritative.");
        }

        private bool TryComputeChildPose(
            Transform reference,
            string targetName,
            out PoseValue referenceToTarget)
        {
            referenceToTarget = PoseValue.Identity;
            if (reference == null || m_robotInstanceRoot == null)
            {
                return false;
            }

            var target = FindChildByName(m_robotInstanceRoot, targetName);
            if (target == null)
            {
                return false;
            }

            var referencePose =
                new PoseValue(reference.position, reference.rotation);
            var targetPose = new PoseValue(target.position, target.rotation);
            referenceToTarget = Compose(Inverse(referencePose), targetPose);
            return true;
        }

        private static bool TryLoadInputPose(
            string path,
            string transformName,
            out PoseValue pose,
            out string error)
        {
            pose = PoseValue.Identity;
            error = "";
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                error = $"missing {transformName}: {path}";
                Debug.LogWarning($"RobotPlacement {error}");
                return false;
            }

            try
            {
                var metadata =
                    JsonUtility.FromJson<InputPoseMetadata>(File.ReadAllText(path));
                if (!metadata.HasRotation())
                {
                    error = $"invalid {transformName} rotation: {path}";
                    Debug.LogWarning($"RobotPlacement {error}");
                    return false;
                }

                pose = metadata.ToPoseValue();
                return true;
            }
            catch (Exception e)
            {
                error =
                    $"failed to load {transformName}: {path} ({e.GetType().Name})";
                Debug.LogWarning($"RobotPlacement {error}");
                return false;
            }
        }

        private static Dictionary<string, float> ParseQpos(
            string json,
            string path)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                Debug.LogWarning(
                    $"RobotPlacement qpos file missing; " +
                    $"using zero for all joints: {path}");
                return qpos;
            }

            var qposMatch = Regex.Match(
                json,
                "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}",
                RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                Debug.LogWarning(
                    $"RobotPlacement qpos object missing; " +
                    $"using zero for all joints: {path}");
                return qpos;
            }

            foreach (Match match in Regex.Matches(
                         qposMatch.Groups["body"].Value,
                         "\"(?<name>[^\"]+)\"\\s*:\\s*(?<value>[-+0-9.eE]+)"))
            {
                if (float.TryParse(
                        match.Groups["value"].Value,
                        NumberStyles.Float,
                        CultureInfo.InvariantCulture,
                        out var value))
                {
                    qpos[match.Groups["name"].Value] = value;
                }
            }

            Debug.Log($"RobotPlacement loaded qpos joints: {qpos.Count}");
            return qpos;
        }

        private static IEnumerator LoadStreamingText(
            string path,
            Action<string> onLoaded,
            Action<string> onError)
        {
            if (IsWebPath(path))
            {
                using var request = UnityWebRequest.Get(path);
                yield return request.SendWebRequest();
                if (request.result == UnityWebRequest.Result.Success)
                {
                    onLoaded?.Invoke(request.downloadHandler.text);
                }
                else
                {
                    onError?.Invoke($"failed to read {path}: {request.error}");
                }
                yield break;
            }

            if (File.Exists(path))
            {
                onLoaded?.Invoke(File.ReadAllText(path));
                yield break;
            }

            onError?.Invoke($"file not found: {path}");
        }

        private static Transform FindChildByName(Transform root, string name)
        {
            if (root == null || string.IsNullOrWhiteSpace(name))
            {
                return null;
            }

            foreach (var child in root.GetComponentsInChildren<Transform>(true))
            {
                if (child.name == name)
                {
                    return child;
                }
            }

            return null;
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 ||
                   path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }

        private static string FormatPose(PoseValue pose)
        {
            var euler = pose.rotation.eulerAngles;
            return
                $"position=({pose.position.x:F4},{pose.position.y:F4},{pose.position.z:F4}), " +
                $"eulerDeg=({euler.x:F2},{euler.y:F2},{euler.z:F2})";
        }

        [Serializable]
        private struct InputPoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static InputPoseMetadata From(PoseValue pose)
            {
                return new InputPoseMetadata
                {
                    position = SerializableVector3.From(pose.position),
                    rotation_xyzw =
                        SerializableQuaternion.From(pose.rotation)
                };
            }

            public bool HasRotation()
            {
                return rotation_xyzw.x * rotation_xyzw.x +
                       rotation_xyzw.y * rotation_xyzw.y +
                       rotation_xyzw.z * rotation_xyzw.z +
                       rotation_xyzw.w * rotation_xyzw.w > 1e-8f;
            }

            public PoseValue ToPoseValue()
            {
                return new PoseValue(
                    position.ToVector3(),
                    rotation_xyzw.ToQuaternion());
            }
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value)
            {
                return new SerializableVector3
                {
                    x = value.x,
                    y = value.y,
                    z = value.z
                };
            }

            public Vector3 ToVector3()
            {
                return new Vector3(x, y, z);
            }
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value)
            {
                return new SerializableQuaternion
                {
                    x = value.x,
                    y = value.y,
                    z = value.z,
                    w = value.w
                };
            }

            public Quaternion ToQuaternion()
            {
                return new Quaternion(x, y, z, w);
            }
        }
    }

    internal readonly struct RobotPlacementPose
    {
        public readonly CalibrationPairSelection pair;
        public readonly PoseValue vrTableMarker;
        public readonly PoseValue vrRobotMarker;
        public readonly PoseValue originalVrRobotBase;
        public readonly PoseValue effectiveVrRobotBase;

        public RobotPlacementPose(
            CalibrationPairSelection pair,
            PoseValue vrTableMarker,
            PoseValue vrRobotMarker,
            PoseValue originalVrRobotBase,
            PoseValue effectiveVrRobotBase)
        {
            this.pair = pair;
            this.vrTableMarker = vrTableMarker;
            this.vrRobotMarker = vrRobotMarker;
            this.originalVrRobotBase = originalVrRobotBase;
            this.effectiveVrRobotBase = effectiveVrRobotBase;
        }
    }
}
