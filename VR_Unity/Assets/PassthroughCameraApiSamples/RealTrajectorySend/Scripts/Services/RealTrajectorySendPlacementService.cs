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
        private readonly string m_robotMarkerCaptureDirectoryName;
        private readonly string m_tableCalibrationCaptureDirectoryName;
        private readonly string m_tableMarkerToRobotMarkerSessionFileName;
        private readonly string m_meanVrTableMarkerSessionFileName;
        private readonly string m_robotQposStreamingRelativePath;
        private readonly string m_robotUrdfStreamingRelativePath;
        private readonly GameObject m_robotPrefab;
        private readonly Transform m_configuredRobotRoot;
        private readonly string m_robotRootName;
        private readonly string m_robotBaseTransformName;
        private readonly string m_robotMarkerTransformName;
        private readonly Vector3 m_robotRootEulerCorrectionDegrees;
        private readonly float m_robotScale;
        private readonly bool m_useTeleportRoot;
        private readonly bool m_freezeRobotPhysics;
        private readonly bool m_disableArticulationSimulationAfterQpos;
        private readonly string m_poseDebugLogDirectoryName;
        private readonly string m_tableMarkerToRobotBaseInputFileName;
        private readonly string m_vrRobotBaseInputFileName;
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
            string robotMarkerCaptureDirectoryName,
            string tableCalibrationCaptureDirectoryName,
            string tableMarkerToRobotMarkerSessionFileName,
            string meanVrTableMarkerSessionFileName,
            string robotQposStreamingRelativePath,
            string robotUrdfStreamingRelativePath,
            GameObject robotPrefab,
            Transform robotRoot,
            string robotRootName,
            string robotBaseTransformName,
            string robotMarkerTransformName,
            Vector3 robotRootEulerCorrectionDegrees,
            float robotScale,
            bool useTeleportRoot,
            bool freezeRobotPhysics,
            bool disableArticulationSimulationAfterQpos,
            string poseDebugLogDirectoryName,
            string tableMarkerToRobotBaseInputFileName,
            string vrRobotBaseInputFileName)
        {
            m_robotMarkerCaptureDirectoryName = robotMarkerCaptureDirectoryName;
            m_tableCalibrationCaptureDirectoryName = tableCalibrationCaptureDirectoryName;
            m_tableMarkerToRobotMarkerSessionFileName = tableMarkerToRobotMarkerSessionFileName;
            m_meanVrTableMarkerSessionFileName = meanVrTableMarkerSessionFileName;
            m_robotQposStreamingRelativePath = robotQposStreamingRelativePath;
            m_robotUrdfStreamingRelativePath = robotUrdfStreamingRelativePath;
            m_robotPrefab = robotPrefab;
            m_configuredRobotRoot = robotRoot;
            m_robotRootName = robotRootName;
            m_robotBaseTransformName = robotBaseTransformName;
            m_robotMarkerTransformName = robotMarkerTransformName;
            m_robotRootEulerCorrectionDegrees = robotRootEulerCorrectionDegrees;
            m_robotScale = robotScale;
            m_useTeleportRoot = useTeleportRoot;
            m_freezeRobotPhysics = freezeRobotPhysics;
            m_disableArticulationSimulationAfterQpos = disableArticulationSimulationAfterQpos;
            m_poseDebugLogDirectoryName = poseDebugLogDirectoryName;
            m_tableMarkerToRobotBaseInputFileName = tableMarkerToRobotBaseInputFileName;
            m_vrRobotBaseInputFileName = vrRobotBaseInputFileName;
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
            if (!IsPrepared ||
                !TryLoadPlacementPose
                (
                    out var vrTableMarker,
                    out var vrRobotBase))
            {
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
                m_robotInstanceRoot = m_configuredRobotRoot;
                return true;
            }

            if (m_robotPrefab != null)
            {
                m_robotInstanceRoot = UnityEngine.Object.Instantiate(m_robotPrefab).transform;
                m_robotInstanceRoot.name = m_robotPrefab.name;
                return true;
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
                    m_robotInstanceRoot = existing;
                    return true;
                }
            }

            status = $"Robot root not found: {m_robotRootName}";
            return false;
        }

        private void PlaceRobotRoot(PoseValue vrRobotBase, bool logPlacement = true)
        {
            SetRobotVisible(true);
            var rotation = vrRobotBase.rotation * Quaternion.Euler(m_robotRootEulerCorrectionDegrees);
            m_robotInstanceRoot.localScale = Vector3.one * m_robotScale;
            var robotBase = ResolveRobotBaseTransform();

            if (m_useTeleportRoot &&
                robotBase != null &&
                robotBase.TryGetComponent<ArticulationBody>(out var robotBaseBody) &&
                robotBaseBody.enabled)
            {
                robotBaseBody.TeleportRoot(vrRobotBase.position, rotation);
            }
            else
            {
                PlaceInstanceRootFromBasePose(
                    robotBase,
                    new PoseValue(vrRobotBase.position, rotation));
            }

            if (logPlacement)
            {
                Debug.Log(
                    $"RobotPlacement placed RobotBase '{robotBase?.name ?? "<missing>"}' at " +
                    $"position={vrRobotBase.position}, rotation={rotation.eulerAngles}. " +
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

            if (TryLoadSavedVrRobotBase(out vrRobotBase, out var vrRobotBasePath))
            {
                var hasTableAxis =
                    TryLoadLatestTableCalibrationMeanTable(
                        out vrTableMarker,
                        out _) &&
                    TryLoadTableMarkerToRobotMarker(out _, out _);
                if (!hasTableAxis)
                {
                    vrTableMarker = PoseValue.Identity;
                }

                Debug.Log(
                    $"RealTrajectorySend loaded T_VR_RobotBase from RobotPlacement adjustment output " +
                    $"and placed RobotBase directly: {vrRobotBasePath}");
                return true;
            }

            if (!TryLoadLatestTableCalibrationMeanTable(
                    out vrTableMarker,
                    out _))
            {
                PlacementLoadStatus =
                    "placement load failed: missing T_VR_TableMarker";
                Debug.LogWarning(
                    "RealTrajectorySend placement load failed: " +
                    "missing latest T_VR_TableMarker from TableCalibration.");
                return false;
            }

            if (!TryLoadSavedTableMarkerToRobotBase(
                    out var tableMarkerToRobotBase,
                    out var tableMarkerToRobotBasePath))
            {
                return false;
            }

            vrRobotBase = Compose(vrTableMarker, tableMarkerToRobotBase);
            Debug.Log(
                $"RealTrajectorySend loaded T_TableMarker_RobotBase from RobotPlacement output " +
                $"and composed T_VR_RobotBase = T_VR_TableMarker * " +
                $"T_TableMarker_RobotBase: {tableMarkerToRobotBasePath}");
            return true;
        }

        private bool TryLoadSavedVrRobotBase(
            out PoseValue vrRobotBase,
            out string path)
        {
            var directory =
                Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
            path = Path.Combine(directory, m_vrRobotBaseInputFileName);
            if (!File.Exists(path))
            {
                vrRobotBase = PoseValue.Identity;
                Debug.Log(
                    $"RealTrajectorySend T_VR_RobotBase not found; " +
                    $"falling back to T_TableMarker_RobotBase: {path}");
                return false;
            }

            if (!TryLoadPoseFile(path, out vrRobotBase))
            {
                PlacementLoadStatus = $"placement load failed: invalid {path}";
                Debug.LogWarning(
                    $"RealTrajectorySend placement load failed: " +
                    $"invalid T_VR_RobotBase at {path}");
                return false;
            }

            var fileInfo = new FileInfo(path);
            PlacementLoadStatus =
                $"placement loaded direct: {Path.GetFileName(path)} " +
                $"{fileInfo.Length} bytes @ {fileInfo.LastWriteTime:HH:mm:ss}";
            Debug.Log(
                $"RealTrajectorySend T_VR_RobotBase load complete: {path}, " +
                $"bytes={fileInfo.Length}, lastWrite={fileInfo.LastWriteTime:O}");
            return true;
        }

        private bool TryLoadSavedTableMarkerToRobotBase(
            out PoseValue tableMarkerToRobotBase,
            out string path)
        {
            var directory =
                Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
            path = Path.Combine(directory, m_tableMarkerToRobotBaseInputFileName);
            if (!File.Exists(path))
            {
                PlacementLoadStatus = $"placement load failed: missing {path}";
                Debug.LogWarning(
                    $"RealTrajectorySend placement load failed: " +
                    $"missing T_TableMarker_RobotBase at {path}");
                tableMarkerToRobotBase = PoseValue.Identity;
                return false;
            }

            if (!TryLoadPoseFile(path, out tableMarkerToRobotBase))
            {
                PlacementLoadStatus = $"placement load failed: invalid {path}";
                Debug.LogWarning(
                    $"RealTrajectorySend placement load failed: " +
                    $"invalid T_TableMarker_RobotBase at {path}");
                return false;
            }

            var fileInfo = new FileInfo(path);
            PlacementLoadStatus =
                $"placement loaded: {Path.GetFileName(path)} " +
                $"{fileInfo.Length} bytes @ {fileInfo.LastWriteTime:HH:mm:ss}";
            Debug.Log(
                $"RealTrajectorySend placement load complete: {path}, " +
                $"bytes={fileInfo.Length}, lastWrite={fileInfo.LastWriteTime:O}");
            return true;
        }

        private bool TryLoadTableMarkerToRobotMarker(
            out PoseValue tableMarkerToRobotMarker,
            out string path)
        {
            tableMarkerToRobotMarker = PoseValue.Identity;
            var sessionDirectory =
                FindLatestSessionDirectory(m_robotMarkerCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDirectory))
            {
                path = Path.Combine(
                    sessionDirectory,
                    m_tableMarkerToRobotMarkerSessionFileName);
                if (TryLoadPoseFile(path, out tableMarkerToRobotMarker))
                {
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDirectory)
                ? null
                : Path.Combine(
                    sessionDirectory,
                    m_tableMarkerToRobotMarkerSessionFileName);
            return false;
        }

        private bool TryLoadLatestTableCalibrationMeanTable(
            out PoseValue vrTable,
            out string path)
        {
            vrTable = PoseValue.Identity;
            var sessionDirectory =
                FindLatestSessionDirectory(m_tableCalibrationCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDirectory))
            {
                var posePath =
                    Path.Combine(sessionDirectory, m_meanVrTableMarkerSessionFileName);
                if (TryLoadPoseFile(posePath, out vrTable))
                {
                    path = posePath;
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDirectory)
                ? null
                : Path.Combine(
                    sessionDirectory,
                    m_meanVrTableMarkerSessionFileName);
            return false;
        }

        private static bool TryLoadPoseFile(string path, out PoseValue pose)
        {
            pose = PoseValue.Identity;
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                return false;
            }

            try
            {
                var metadata =
                    JsonUtility.FromJson<PoseMetadata>(File.ReadAllText(path));
                if (!metadata.HasRotation())
                {
                    Debug.LogWarning($"Pose file has no valid rotation: {path}");
                    return false;
                }

                pose = metadata.ToPoseValue();
                return true;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Failed to load pose file {path}: {e}");
                return false;
            }
        }

        private static string FindLatestSessionDirectory(string directoryName)
        {
            var root = Path.Combine(Application.persistentDataPath, directoryName);
            if (!Directory.Exists(root))
            {
                return null;
            }

            return Directory
                .GetDirectories(root)
                .OrderByDescending(File.GetLastWriteTimeUtc)
                .FirstOrDefault();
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
