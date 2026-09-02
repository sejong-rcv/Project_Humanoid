// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using UnityEngine;
using UnityEngine.Networking;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    internal sealed class RealTrajectorySendPlacementService
    {
        private readonly CalibrationPairService m_pairService;
        private readonly RobotProfile m_profile;
        private readonly string m_robotQposStreamingRelativePath;
        private readonly string m_robotUrdfStreamingRelativePath;
        private readonly GameObject m_robotPrefab;
        private readonly Transform m_configuredRobotRoot;
        private readonly string m_robotRootName;
        private readonly string m_robotBaseTransformName;
        private readonly string m_robotMarkerTransformName;
        private readonly Vector3 m_robotRootEulerCorrectionDegrees;
        private readonly float m_robotScale;
        private readonly float m_visualGroundOffsetMeters;
        private readonly bool m_useTeleportRoot;
        private readonly bool m_freezeRobotPhysics;
        private readonly bool m_disableArticulationSimulationAfterQpos;
        private Transform m_robotInstanceRoot;

        public bool IsPrepared { get; private set; }
        public bool HasCurrentPlacementPose { get; private set; }
        public string PreparationError { get; private set; } = "";
        public string PlacementLoadStatus { get; private set; } = "placement load: not checked";
        public PoseValue CurrentVrTableMarker { get; private set; } = PoseValue.Identity;
        public PoseValue CurrentVrRobotBase { get; private set; } = PoseValue.Identity;
        public Transform LeftEeTransform => FindChildByName(m_robotInstanceRoot, "left_tcp");
        public Transform RightEeTransform => FindChildByName(m_robotInstanceRoot, m_robotMarkerTransformName);
        public Transform RobotHeadTransform => FindChildByName(m_robotInstanceRoot, "head_link2");

        public RealTrajectorySendPlacementService(
            CalibrationPairService pairService,
            RobotProfile profile,
            string robotQposStreamingRelativePath,
            string robotUrdfStreamingRelativePath,
            GameObject robotPrefab,
            Transform robotRoot,
            string robotRootName,
            string robotBaseTransformName,
            string robotMarkerTransformName,
            Vector3 robotRootEulerCorrectionDegrees,
            float robotScale,
            float visualGroundOffsetMeters,
            bool useTeleportRoot,
            bool freezeRobotPhysics,
            bool disableArticulationSimulationAfterQpos)
        {
            m_pairService = pairService;
            m_profile = profile ?? RobotProfile.Default();
            m_robotQposStreamingRelativePath = robotQposStreamingRelativePath;
            m_robotUrdfStreamingRelativePath = robotUrdfStreamingRelativePath;
            m_robotPrefab = robotPrefab;
            m_configuredRobotRoot = robotRoot;
            m_robotRootName = robotRootName;
            m_robotBaseTransformName = robotBaseTransformName;
            m_robotMarkerTransformName = robotMarkerTransformName;
            m_robotRootEulerCorrectionDegrees = robotRootEulerCorrectionDegrees;
            m_robotScale = robotScale;
            m_visualGroundOffsetMeters = visualGroundOffsetMeters;
            m_useTeleportRoot = useTeleportRoot;
            m_freezeRobotPhysics = freezeRobotPhysics;
            m_disableArticulationSimulationAfterQpos = disableArticulationSimulationAfterQpos;
        }

        public IEnumerator PrepareRobot()
        {
            string loadedQposText = null;
            var streamingQposPath = CombineStreamingPath(
                Application.streamingAssetsPath,
                m_robotQposStreamingRelativePath);
            yield return LoadStreamingText(streamingQposPath, text =>
            {
                loadedQposText = text;
                Debug.Log($"RobotPlacement loaded qpos default: {streamingQposPath}");
            });

            var qpos = ParseQpos(loadedQposText);
            string urdfText = null;
            var urdfPath = CombineStreamingPath(
                Application.streamingAssetsPath,
                m_robotUrdfStreamingRelativePath);
            yield return LoadStreamingText(urdfPath, text => urdfText = text);

            if (!TryPrepareRobotRoot(out var rootStatus))
            {
                PreparationError =
                    rootStatus + "\n" +
                    "Import URDF with Unity Robotics URDF Importer and set robot root";
                yield break;
            }

            ConfigureRobotPhysicsForPlacement();
            DisableRobotArticulationSimulationAfterQpos();
            if (PassthroughCameraSamples.RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                    m_robotInstanceRoot,
                    urdfText,
                    qpos,
                    out _,
                    out var urdfApplySummary))
            {
                Debug.Log(
                    $"RealTrajectorySend applied qpos directly with URDF FK: " +
                    $"{urdfApplySummary}, urdf={urdfPath}");
            }
            else
            {
                Debug.LogWarning(
                    $"RealTrajectorySend failed to apply qpos with URDF FK; " +
                    $"no ArticulationBody fallback will be used. {urdfApplySummary}, urdf={urdfPath}");
            }

            IsPrepared = true;
        }

        public bool TryLoadAndPlaceRobot()
        {
            if (!IsPrepared)
            {
                return false;
            }

            if (!TryLoadPlacementPose(out var vrTableMarker, out var vrRobotBase))
            {
                // Keep a floating-base robot's feet above the local floor even before
                // a RobotMarkerCalibration session has been captured.
                PlaceRobotRoot(PoseValue.Identity);
                return false;
            }

            CurrentVrTableMarker = vrTableMarker;
            CurrentVrRobotBase = vrRobotBase;
            HasCurrentPlacementPose = true;
            PlaceRobotRoot(vrRobotBase);
            return true;
        }

        private bool TryPrepareRobotRoot(out string status)
        {
            status = string.Empty;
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

            var profilePrefab = Resources.Load<GameObject>($"Robots/{m_robotRootName}");
            if (profilePrefab != null)
            {
                var robotRoot = UnityEngine.Object.Instantiate(profilePrefab).transform;
                robotRoot.name = m_robotRootName;
                return UseRobotRoot(robotRoot);
            }

            if (!string.IsNullOrWhiteSpace(m_robotRootName))
            {
                var existing = UnityEngine.Object
                    .FindObjectsByType<Transform>(
                        FindObjectsInactive.Include,
                        FindObjectsSortMode.None)
                    .FirstOrDefault(
                        candidate =>
                            candidate.name == m_robotRootName &&
                            candidate.CompareTag("robot"));
                if (existing != null)
                {
                    return UseRobotRoot(existing);
                }
            }

            status = $"Robot root not found: {m_robotRootName}";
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

        private void PlaceRobotRoot(PoseValue vrRobotBase, bool logPlacement = true)
        {
            SetRobotVisible(true);
            var rotation = vrRobotBase.rotation * Quaternion.Euler(m_robotRootEulerCorrectionDegrees);
            var visualRobotBasePosition =
                vrRobotBase.position + Vector3.up * m_visualGroundOffsetMeters;
            m_robotInstanceRoot.localScale = Vector3.one * m_robotScale;
            var robotBase = ResolveRobotBaseTransform();

            if (m_useTeleportRoot &&
                robotBase != null &&
                robotBase.TryGetComponent<ArticulationBody>(out var robotBaseBody) &&
                robotBaseBody.enabled)
            {
                robotBaseBody.TeleportRoot(visualRobotBasePosition, rotation);
            }
            else
            {
                PlaceInstanceRootFromBasePose(
                    robotBase,
                    new PoseValue(visualRobotBasePosition, rotation));
            }

            if (logPlacement)
            {
                Debug.Log(
                    $"RobotPlacement placed RobotBase '{robotBase?.name ?? "<missing>"}' at " +
                    $"position={visualRobotBasePosition}, rotation={rotation.eulerAngles}, " +
                    $"visualGroundOffset={m_visualGroundOffsetMeters:F3}m. " +
                    $"instanceRoot={m_robotInstanceRoot.name}");
            }
        }

        private int ConfigureRobotPhysicsForPlacement()
        {
            if (!m_freezeRobotPhysics || m_robotInstanceRoot == null)
            {
                return 0;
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
                $"RobotPlacement configured robot physics for AR placement: " +
                $"bodies={articulationBodies.Length}, robotBase={robotBase?.name ?? "<none>"}, " +
                $"gravity=false, robotBaseImmovable={robotBaseBody != null}");
            return articulationBodies.Length;
        }

        private int DisableRobotArticulationSimulationAfterQpos()
        {
            if (!m_disableArticulationSimulationAfterQpos || m_robotInstanceRoot == null)
            {
                return 0;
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
            return articulationBodies.Length;
        }

        private void SetRobotVisible(bool visible)
        {
            if (m_robotInstanceRoot != null &&
                m_robotInstanceRoot.gameObject.activeSelf != visible)
            {
                m_robotInstanceRoot.gameObject.SetActive(visible);
            }
        }

        private Transform ResolveRobotBaseTransform()
        {
            if (m_robotInstanceRoot == null)
            {
                return null;
            }

            var robotBase = FindChildByName(m_robotInstanceRoot, m_robotBaseTransformName);
            if (robotBase != null)
            {
                return robotBase;
            }

            var warning = $"robot base transform not found: {m_robotBaseTransformName}";
            Debug.LogWarning(
                $"RobotPlacement {warning}. " +
                $"Falling back to instance root '{m_robotInstanceRoot.name}'.");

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

            var instancePose =
                new PoseValue(m_robotInstanceRoot.position, m_robotInstanceRoot.rotation);
            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var instanceToBase = Compose(Inverse(instancePose), basePose);
            var desiredInstance = Compose(desiredBasePose, Inverse(instanceToBase));
            m_robotInstanceRoot.SetPositionAndRotation(
                desiredInstance.position,
                desiredInstance.rotation);
        }

        private bool TryLoadPlacementPose(
            out PoseValue vrTableMarker,
            out PoseValue vrRobotBase)
        {
            vrTableMarker = PoseValue.Identity;
            vrRobotBase = PoseValue.Identity;

            if (m_profile.use_table_marker_only_placement)
            {
                if (!m_pairService.TryResolveLatestTableMarker(
                        out var detectedTableMarker,
                        out var tableError))
                {
                    PlacementLoadStatus = $"placement load failed: {tableError}";
                    Debug.LogWarning(
                        $"RealTrajectorySend table-only placement load failed: {tableError}");
                    return false;
                }

                var detectedVrTableMarker = ToPoseValue(detectedTableMarker);
                var tableMarkerFrameCorrection = new PoseValue(
                    Vector3.zero,
                    m_profile.TableMarkerFrameCorrection());
                vrTableMarker = Compose(
                    detectedVrTableMarker,
                    tableMarkerFrameCorrection);
                var tableMarkerToRobotBase = new PoseValue(
                    m_profile.table_marker_to_robot_base_position_meters,
                    m_profile.TableMarkerToRobotBaseRotation());
                vrRobotBase = Compose(vrTableMarker, tableMarkerToRobotBase);
                PlacementLoadStatus =
                    "placement loaded: latest TableCalibration marker with " +
                    "predefined TableMarker-to-RobotBase relation";
                Debug.Log(
                    "RealTrajectorySend table-only placement selected: " +
                    "T_VR_RobotBase=(T_VR_TableMarkerDetected*R_TableMarkerCorrection)" +
                    "*T_TableMarker_RobotBase, " +
                    $"tableDetected={detectedVrTableMarker}, " +
                    $"tableCorrected={vrTableMarker}, robotBase={vrRobotBase}");
                return true;
            }

            if (!m_pairService.TryResolveCurrentPair(
                    out var selection,
                    out var error))
            {
                PlacementLoadStatus = $"placement load failed: {error}";
                Debug.LogWarning(
                    $"RealTrajectorySend placement load failed: {error}");
                return false;
            }

            vrTableMarker = ToPoseValue(selection.vrTableMarker);
            vrRobotBase = ToPoseValue(selection.effectiveVrRobotBase);
            var sourcePath = selection.hasAdjusted
                ? selection.adjustedPath
                : selection.originalPath;
            var fileInfo = new FileInfo(sourcePath);
            PlacementLoadStatus =
                $"placement loaded pair: {Path.GetFileName(sourcePath)} " +
                $"{fileInfo.Length} bytes @ {fileInfo.LastWriteTime:HH:mm:ss}";
            Debug.Log(
                $"RealTrajectorySend loaded calibration pair " +
                $"table={selection.tableSessionId}, " +
                $"robot={selection.robotMarkerSessionId}, " +
                $"source={sourcePath}");
            return true;
        }

        private static PoseValue ToPoseValue(Pose pose)
        {
            return new PoseValue(pose.position, pose.rotation);
        }

        private static Dictionary<string, float> ParseQpos(string json)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                return qpos;
            }

            var qposMatch = Regex.Match(
                json,
                "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}",
                RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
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
            Action<string> onLoaded)
        {
            string text = null;
            if (IsWebPath(path))
            {
                using (var request = UnityWebRequest.Get(path))
                {
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.Success)
                    {
                        text = request.downloadHandler.text;
                    }
                    else
                    {
                        Debug.LogWarning($"Failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }

            onLoaded(text);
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

        private static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return PoseValue.Compose(a, b);
        }

        private static PoseValue Inverse(PoseValue pose)
        {
            return PoseValue.Inverse(pose);
        }
    }
}
