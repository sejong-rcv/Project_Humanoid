// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Text.RegularExpressions;
using Meta.XR;
using Meta.XR.Samples;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;
using NetMQ;
using NetMQ.Sockets;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    [MetaCodeSample("PassthroughCameraApiSamples-RealTrajectorySend")]
    public class RealTrajectorySendManager : MonoBehaviour
    {
        private static readonly FieldInfo s_cameraTimestampNsMonotonicField = typeof(PassthroughCameraAccess).GetField(
            "_timestampNsMonotonic",
            BindingFlags.Instance | BindingFlags.NonPublic);

        [SerializeField] private string m_robotMarkerCaptureDirectoryName = "RobotMarkerCalibrationCaptures";
        [SerializeField] private string m_tableCalibrationCaptureDirectoryName = "TableCalibrationCaptures";
        [SerializeField] private string m_tableMarkerToRobotMarkerSessionFileName = "T_TableMarker_RobotMarker.json";
        [SerializeField] private string m_meanVrTableMarkerSessionFileName = "T_VR_TableMarker.json";
        [SerializeField] private string m_robotQposStreamingRelativePath = "RobotMarkerCalibrationInputs/robot_qpos.json";
        [SerializeField] private string m_robotUrdfStreamingRelativePath = "Robots/my_yor/rcv_yor.urdf";
        [SerializeField] private GameObject m_robotPrefab;
        [SerializeField] private Transform m_robotRoot;
        [SerializeField] private string m_robotRootName = "rcv_yor";
        [SerializeField] private string m_robotBaseTransformName = "root";
        [SerializeField] private string m_robotMarkerTransformName = "right_tcp";
        [SerializeField] private string m_leftRobotBaseTransformName = "left_base_link";
        [SerializeField] private string m_rightRobotBaseTransformName = "right_base_link";
        [SerializeField] private Vector3 m_robotRootEulerCorrectionDegrees = Vector3.zero;
        [SerializeField] private float m_robotScale = 1f;
        [SerializeField] private bool m_useTeleportRoot = true;
        [SerializeField] private bool m_freezeRobotPhysics = true;
        [SerializeField] private bool m_disableArticulationSimulationAfterQpos = true;
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(320, 240);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private float m_axisLengthMeters = 0.18f;
        [SerializeField] private float m_poseDebugLogIntervalSeconds = 1f;
        [SerializeField] private string m_poseDebugLogDirectoryName = "RobotPlacementLogs";
        [SerializeField] private string m_poseDebugLogFileName = "robot_placement_pose_debug.json";
        [SerializeField] private string m_tableMarkerToRobotBaseInputFileName = "T_TableMarker_RobotBase.json";
        [SerializeField] private string m_vrRobotBaseInputFileName = "T_VR_RobotBase.json";
        [SerializeField] private Vector3 m_statusLocalPosition = new(-0.48f, 0.27f, 1.1f);
        [SerializeField] private string m_umiCalibrationDirectoryName = "UMICalibrationCaptures";
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private bool m_zmqSendImage = true;
        [SerializeField] private bool m_zmqSendRgb = true;
        [SerializeField] private bool m_zmqImageFlipV = true;
        [SerializeField] private ZmqEePoseReferenceFrame m_zmqEePoseReferenceFrame = ZmqEePoseReferenceFrame.RobotBase;
        [SerializeField] private Vector3 m_rawPreviewLocalPosition = new(0.34f, 0.2f, 1.1f);
        [SerializeField] private Vector2 m_rawPreviewSize = new(320f, 240f);
        [SerializeField] private float m_rawPreviewScale = 0.00065f;
        [SerializeField] private bool m_showControllerRawAxes = true;
        [SerializeField] private bool m_showControllerTcpAxes = true;

        private readonly List<string> m_warnings = new();
        private TextMesh m_statusText;
        private Transform m_leftController;
        private Transform m_rightController;
        private Transform m_trackingSpace;
        private Transform m_robotInstanceRoot;
        private Transform m_head;
        private PoseValue m_tableMarkerToRobotMarker;
        private bool m_hasTableMarkerToRobotMarker;
        private bool m_robotReady;
        private bool m_hasPlacedRobot;
        private LineRenderer[] m_tableMarkerAxes;
        private LineRenderer[] m_robotRightEeAxes;
        private LineRenderer[] m_robotBaseAxes;
        private LineRenderer[] m_leftRobotBaseAxes;
        private LineRenderer[] m_rightRobotBaseAxes;
        private LineRenderer[] m_leftControllerRawAxes;
        private LineRenderer[] m_rightControllerRawAxes;
        private LineRenderer[] m_leftControllerTcpAxes;
        private LineRenderer[] m_rightControllerTcpAxes;
        private RectTransform m_rawPreviewCanvasRect;
        private RawImage m_rawPreviewImage;
        private float m_nextPoseDebugLogTime;
        private float m_nextRightEeAlignmentLogTime;
        private string m_poseDebugLogPath;
        private readonly PoseDebugLogFile m_poseDebugLogFile = new();
        private PoseValue m_currentVrTableMarker;
        private PoseValue m_currentVrRobotMarker;
        private PoseValue m_currentVrRobotBase;
        private bool m_hasCurrentPlacementPose;
        private string m_loadedQposText;
        private string m_loadedQposSource = "none";
        private long m_zmqSequence;
        private RealtimeZmqPublisher m_zmqPublisher;
        private string m_zmqStatus = "off";
        private float m_nextZmqPublishTime;
        private float m_zmqStatsWindowStartRealtime;
        private int m_zmqWindowEePoseCount;
        private int m_zmqWindowPayloadCount;
        private int m_zmqWindowFreshCameraFrameCount;
        private int m_zmqWindowUpdateCount;
        private float m_zmqEePoseHz;
        private float m_zmqPayloadHz;
        private float m_zmqFreshCameraHz;
        private float m_zmqUpdateHz;
        private float m_zmqEeRotationDifferenceDeg;
        private bool m_hasZmqEeRotationDifference;
        private float m_nextZmqPoseLogTime;
        private byte[] m_zmqCachedImageBytes;
        private int m_zmqCachedImageWidth;
        private int m_zmqCachedImageHeight;
        private int m_zmqCachedImageChannels;
        private DateTime m_zmqCachedCameraTimestampUtc;
        private long m_zmqLastObservedCameraTimestampNsMonotonic;
        private PoseValue m_zmqCachedLeftTcp;
        private PoseValue m_zmqCachedRightTcp;
        private PoseValue m_zmqCachedHead;
        private PoseValue m_latestLeftTcpVr;
        private PoseValue m_latestRightTcpVr;
        private PoseValue m_latestHeadVr;
        private bool m_hasLatestLeftTcpVr;
        private bool m_hasLatestRightTcpVr;
        private bool m_hasLatestHeadVr;
        private bool m_zmqHasPendingCameraBundle;
        private string m_zmqLastError = "";
        private bool m_hasLeftControllerToTcp;
        private bool m_hasRightControllerToTcp;
        private bool m_hasRobotBaseToLeftRobotBase;
        private bool m_hasRobotBaseToRightRobotBase;
        private PoseValue m_leftControllerToTcp = PoseValue.Identity;
        private PoseValue m_rightControllerToTcp = PoseValue.Identity;
        private PoseValue m_robotBaseToLeftRobotBase = PoseValue.Identity;
        private PoseValue m_robotBaseToRightRobotBase = PoseValue.Identity;
        private string m_leftControllerToTcpPath;
        private string m_rightControllerToTcpPath;
        private string m_robotBaseToLeftRobotBaseSource;
        private string m_robotBaseToRightRobotBaseSource;
        private string m_placementLoadStatus = "placement load: not checked";
        private RobotProfile m_robotProfile = RobotProfile.Default();

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            yield return RobotProfileService.LoadSelected(ApplyRobotProfile);
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            m_trackingSpace = GameObject.Find("TrackingSpace")?.transform ?? m_leftController?.parent ?? m_rightController?.parent;
            CreateStatusText();
            LoadUmiControllerTcpCalibrations();
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            CreateRawCameraPreview();
            StartCoroutine(InitializeRawCameraPreview());
            SetStatus("Loading robot placement inputs...");

            yield return LoadQposText();
            var qpos = ParseQpos(m_loadedQposText);
            string urdfText = null;
            var urdfPath = CombineStreamingPath(Application.streamingAssetsPath, m_robotUrdfStreamingRelativePath);
            yield return LoadStreamingText(urdfPath, text => urdfText = text);
            if (!TryPrepareRobotRoot(out var rootStatus))
            {
                SetStatus(
                    "Robot placement failed\n" +
                    rootStatus + "\n" +
                    "Import URDF with Unity Robotics URDF Importer and set robot root");
                yield break;
            }

            ConfigureRobotPhysicsForPlacement();
            DisableRobotArticulationSimulationAfterQpos();
            if (PassthroughCameraSamples.RobotUrdfFkApplier.TryApplyQposToLinkTransforms(m_robotInstanceRoot, urdfText, qpos, out var appliedJointCount, out var urdfApplySummary))
            {
                Debug.Log($"RealTrajectorySend applied qpos directly with URDF FK: {urdfApplySummary}, urdf={urdfPath}");
            }
            else
            {
                m_warnings.Add($"URDF FK visual qpos apply failed: {urdfApplySummary}");
                Debug.LogWarning($"RealTrajectorySend failed to apply qpos with URDF FK; no ArticulationBody fallback will be used. {urdfApplySummary}, urdf={urdfPath}");
            }
            ComputeRobotBaseToArmBaseTransforms();

            m_hasTableMarkerToRobotMarker = TryLoadTableMarkerToRobotMarker(out m_tableMarkerToRobotMarker, out _);
            m_robotReady = true;

            if (TryLoadPlacementPose(out var vrTableMarker, out var vrRobotMarker, out var vrRobotBase, out _))
            {
                m_hasPlacedRobot = true;
                LogRobotRenderers();
                SetCurrentPlacementPose(vrTableMarker, vrRobotMarker, vrRobotBase, "saved", true, true);
                StartRealtimeZmqPublisher();
                yield break;
            }

            SetStatus("Placement unavailable\n" + BuildUsageStatus());
        }

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            m_robotMarkerCaptureDirectoryName = m_robotProfile.robot_marker_capture_directory_name;
            m_robotQposStreamingRelativePath = m_robotProfile.qpos_streaming_relative_path;
            m_robotUrdfStreamingRelativePath = m_robotProfile.urdf_streaming_relative_path;
            m_robotRootName = m_robotProfile.robot_root_name;
            m_robotBaseTransformName = m_robotProfile.robot_base_transform_name;
            m_robotMarkerTransformName = m_robotProfile.robot_marker_transform_name;
            m_leftRobotBaseTransformName = m_robotProfile.left_robot_base_transform_name;
            m_rightRobotBaseTransformName = m_robotProfile.right_robot_base_transform_name;
            m_poseDebugLogDirectoryName = m_robotProfile.robot_placement_log_directory_name;
            Debug.Log(
                $"RealTrajectorySend selected robot profile '{m_robotProfile.robot_id}': " +
                $"root={m_robotRootName}, marker={m_robotMarkerTransformName}, qpos={m_robotQposStreamingRelativePath}, urdf={m_robotUrdfStreamingRelativePath}");
        }

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("RobotPlacement disabled OVRManager.AllowRecenter for placement stability.");
        }

        private void LoadUmiControllerTcpCalibrations()
        {
            m_hasLeftControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "left_controller",
                out m_leftControllerToTcp,
                out m_leftControllerToTcpPath);
            m_hasRightControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "right_controller",
                out m_rightControllerToTcp,
                out m_rightControllerToTcpPath);

            Debug.Log(
                $"RobotPlacement UMI TCP calibration: " +
                $"left={(m_hasLeftControllerToTcp ? m_leftControllerToTcpPath : "missing")}, " +
                $"right={(m_hasRightControllerToTcp ? m_rightControllerToTcpPath : "missing")}");
        }

        private bool TryLoadUmiControllerTcpCalibration(string controllerName, out PoseValue controllerToTcp, out string path)
        {
            controllerToTcp = PoseValue.Identity;
            path = "";
            var fileName = $"controller_marker_calibration_{controllerName}.json";
            string bestPath = null;
            var bestWriteTime = DateTime.MinValue;
            foreach (var root in UmiCalibrationRoots())
            {
                if (!Directory.Exists(root))
                {
                    continue;
                }

                foreach (var candidate in Directory.GetFiles(root, fileName, SearchOption.AllDirectories))
                {
                    var writeTime = File.GetLastWriteTimeUtc(candidate);
                    if (bestPath != null && writeTime <= bestWriteTime)
                    {
                        continue;
                    }

                    bestPath = candidate;
                    bestWriteTime = writeTime;
                }
            }

            if (string.IsNullOrEmpty(bestPath))
            {
                return false;
            }

            try
            {
                var calibration = JsonUtility.FromJson<UmiControllerMarkerCalibrationFile>(File.ReadAllText(bestPath));
                if (!string.IsNullOrEmpty(calibration?.target_controller) && calibration.target_controller != controllerName)
                {
                    Debug.LogWarning(
                        $"UMI calibration target mismatch: expected {controllerName}, " +
                        $"file says {calibration.target_controller}: {bestPath}");
                    return false;
                }

                if (calibration?.summary == null || !calibration.summary.mean_controller_marker.HasRotation())
                {
                    Debug.LogWarning($"UMI calibration has no valid mean_controller_marker: {bestPath}");
                    return false;
                }

                var controllerToMarker = calibration.summary.mean_controller_marker.ToPoseValue();
                var isLeftController = controllerName == "left_controller";
                var markerToTcp = isLeftController
                    ? DetectedMarkerToLeftTcpPose()
                    : DetectedMarkerToRightTcpPose();
                var tcpName = isLeftController ? "LeftTCP" : "RightTCP";
                controllerToTcp = Compose(controllerToMarker, markerToTcp);
                path = bestPath;
                Debug.Log(
                    $"UMI calibration loaded {controllerName}: controller->marker={Format6D(controllerToMarker)}, " +
                    $"applied marker->{tcpName} correction={Format6D(markerToTcp)}, " +
                    $"controller->{tcpName}={Format6D(controllerToTcp)}");
                return true;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Failed to load UMI calibration from {bestPath}: {e}");
                return false;
            }
        }

        private IEnumerable<string> UmiCalibrationRoots()
        {
            yield return Path.Combine(Application.persistentDataPath, m_umiCalibrationDirectoryName);
            yield return Path.Combine(Application.dataPath, "..", "ArucoCalibrationCaptures", m_umiCalibrationDirectoryName);
        }

        private void Update()
        {
            UpdateRealtimeZmqPublishing();
        }

        private void CreateRawCameraPreview()
        {
            var canvasGo = new GameObject("RealTrajectorySendLeftRawPreview");
            if (m_head != null)
            {
                canvasGo.transform.SetParent(m_head, false);
            }

            canvasGo.transform.localPosition = m_rawPreviewLocalPosition;
            canvasGo.transform.localRotation = Quaternion.identity;
            canvasGo.transform.localScale = Vector3.one * m_rawPreviewScale;
            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.overrideSorting = true;
            canvas.sortingOrder = 10;
            canvasGo.AddComponent<CanvasScaler>();
            m_rawPreviewCanvasRect = canvasGo.GetComponent<RectTransform>();
            m_rawPreviewCanvasRect.sizeDelta = m_rawPreviewSize;

            var imageGo = new GameObject("LeftRawImage");
            imageGo.transform.SetParent(canvasGo.transform, false);
            var imageRect = imageGo.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_rawPreviewImage = imageGo.AddComponent<RawImage>();
            m_rawPreviewImage.raycastTarget = false;
            m_rawPreviewImage.enabled = false;
        }

        private IEnumerator InitializeRawCameraPreview()
        {
            while (m_rawPreviewImage != null)
            {
                if (m_cameraAccess != null && m_cameraAccess.enabled)
                {
                    var texture = m_cameraAccess.GetTexture();
                    var resolution = m_cameraAccess.CurrentResolution;
                    if (texture != null && resolution.x > 0 && resolution.y > 0)
                    {
                        m_rawPreviewImage.texture = texture;
                        m_rawPreviewCanvasRect.sizeDelta = new Vector2(
                            m_rawPreviewSize.y * resolution.x / resolution.y,
                            m_rawPreviewSize.y);
                        m_rawPreviewImage.enabled = true;
                        yield break;
                    }
                }

                yield return null;
            }
        }

        private void OnApplicationQuit()
        {
            StopRealtimeZmqPublisher();
        }

        private void OnDisable()
        {
            StopRealtimeZmqPublisher();
            if (m_rawPreviewImage != null)
            {
                m_rawPreviewImage.enabled = false;
            }
        }

        private void OnDestroy()
        {
            StopRealtimeZmqPublisher();
            if (m_rawPreviewCanvasRect != null)
            {
                Destroy(m_rawPreviewCanvasRect.gameObject);
            }
        }

        private IEnumerator LoadQposText()
        {
            var streamingPath = CombineStreamingPath(Application.streamingAssetsPath, m_robotQposStreamingRelativePath);
            yield return LoadStreamingText(streamingPath, text =>
            {
                m_loadedQposText = text;
                m_loadedQposSource = $"streaming:{Path.GetFileName(streamingPath)}";
                Debug.Log($"RobotPlacement loaded qpos default: {streamingPath}");
            });
        }

        private void ComputeRobotBaseToArmBaseTransforms()
        {
            var robotBase = ResolveRobotBaseTransform();
            m_hasRobotBaseToLeftRobotBase = TryComputeChildPose(
                robotBase,
                m_leftRobotBaseTransformName,
                out m_robotBaseToLeftRobotBase);
            m_robotBaseToLeftRobotBaseSource = m_hasRobotBaseToLeftRobotBase
                ? $"unity_transform:{m_leftRobotBaseTransformName}"
                : "";

            m_hasRobotBaseToRightRobotBase = TryComputeChildPose(
                robotBase,
                m_rightRobotBaseTransformName,
                out m_robotBaseToRightRobotBase);
            m_robotBaseToRightRobotBaseSource = m_hasRobotBaseToRightRobotBase
                ? $"unity_transform:{m_rightRobotBaseTransformName}"
                : "";

            Debug.Log(
                $"RobotPlacement computed RobotBase arm-base transforms from Unity hierarchy: " +
                $"left={(m_hasRobotBaseToLeftRobotBase ? Format6D(m_robotBaseToLeftRobotBase) : "missing")}, " +
                $"right={(m_hasRobotBaseToRightRobotBase ? Format6D(m_robotBaseToRightRobotBase) : "missing")}");
        }

        private bool TryPrepareRobotRoot(out string status)
        {
            status = string.Empty;
            if (m_robotRoot != null)
            {
                m_robotInstanceRoot = m_robotRoot;
                return true;
            }

            if (m_robotPrefab != null)
            {
                m_robotInstanceRoot = Instantiate(m_robotPrefab).transform;
                m_robotInstanceRoot.name = m_robotPrefab.name;
                return true;
            }

            if (!string.IsNullOrWhiteSpace(m_robotRootName))
            {
                var existing = FindObjectsByType<Transform>(FindObjectsInactive.Include, FindObjectsSortMode.None)
                    .FirstOrDefault(candidate => candidate.name == m_robotRootName && candidate.CompareTag("robot"));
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
                PlaceInstanceRootFromBasePose(robotBase, new PoseValue(vrRobotBase.position, rotation));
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

            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.useGravity = false;
            }

            var robotBase = ResolveRobotBaseTransform();
            var robotBaseBody = robotBase != null ? robotBase.GetComponent<ArticulationBody>() : null;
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

        private void SetRobotVisible(bool visible)
        {
            if (m_robotInstanceRoot != null && m_robotInstanceRoot.gameObject.activeSelf != visible)
            {
                m_robotInstanceRoot.gameObject.SetActive(visible);
            }
        }

        private int DisableRobotArticulationSimulationAfterQpos()
        {
            if (!m_disableArticulationSimulationAfterQpos || m_robotInstanceRoot == null)
            {
                return 0;
            }

            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.linearVelocity = Vector3.zero;
                body.angularVelocity = Vector3.zero;
                body.useGravity = false;
                body.enabled = false;
            }

            Physics.SyncTransforms();
            Debug.Log($"RobotPlacement disabled ArticulationBody simulation after qpos: bodies={articulationBodies.Length}");
            return articulationBodies.Length;
        }

        private Transform ResolveRobotBaseTransform()
        {
            if (m_robotInstanceRoot == null)
            {
                return null;
            }

            var robotBase = FindChildByName(m_robotInstanceRoot, m_robotBaseTransformName);
            if (robotBase == null)
            {
                var warning = $"robot base transform not found: {m_robotBaseTransformName}";
                if (!m_warnings.Contains(warning))
                {
                    m_warnings.Add(warning);
                }
                Debug.LogWarning($"RobotPlacement {warning}. Falling back to instance root '{m_robotInstanceRoot.name}'.");
                return m_robotInstanceRoot;
            }

            return robotBase;
        }

        private bool TryComputeChildPose(Transform reference, string targetName, out PoseValue referenceToTarget)
        {
            referenceToTarget = PoseValue.Identity;
            if (reference == null || m_robotInstanceRoot == null)
            {
                return false;
            }

            var target = FindChildByName(m_robotInstanceRoot, targetName);
            if (target == null)
            {
                var warning = $"robot transform not found: {targetName}";
                if (!m_warnings.Contains(warning))
                {
                    m_warnings.Add(warning);
                }
                Debug.LogWarning($"RobotPlacement {warning}");
                return false;
            }

            var referencePose = new PoseValue(reference.position, reference.rotation);
            var targetPose = new PoseValue(target.position, target.rotation);
            referenceToTarget = Compose(Inverse(referencePose), targetPose);
            return true;
        }

        private void PlaceInstanceRootFromBasePose(Transform robotBase, PoseValue desiredBasePose)
        {
            if (robotBase == null || robotBase == m_robotInstanceRoot)
            {
                m_robotInstanceRoot.SetPositionAndRotation(desiredBasePose.position, desiredBasePose.rotation);
                return;
            }

            var instancePose = new PoseValue(m_robotInstanceRoot.position, m_robotInstanceRoot.rotation);
            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var instanceToBase = Compose(Inverse(instancePose), basePose);
            var desiredInstance = Compose(desiredBasePose, Inverse(instanceToBase));
            m_robotInstanceRoot.SetPositionAndRotation(desiredInstance.position, desiredInstance.rotation);
        }

        private int CountVisibleRenderers()
        {
            if (m_robotInstanceRoot == null)
            {
                return 0;
            }

            return m_robotInstanceRoot
                .GetComponentsInChildren<Renderer>(true)
                .Count(robotRenderer => robotRenderer.enabled && robotRenderer.gameObject.activeInHierarchy);
        }

        private void LogRobotRenderers()
        {
            if (m_robotInstanceRoot == null)
            {
                return;
            }

            var renderers = m_robotInstanceRoot.GetComponentsInChildren<Renderer>(true);
            Debug.Log($"RobotPlacement renderer diagnostics: total={renderers.Length}, root={m_robotInstanceRoot.name}");

            foreach (var robotRenderer in renderers.Take(40))
            {
                var materialSummary = string.Join(
                    ", ",
                    robotRenderer.sharedMaterials.Select(material =>
                    {
                        if (material == null)
                        {
                            return "<null material>";
                        }

                        var shaderName = material.shader != null ? material.shader.name : "<null shader>";
                        return $"{material.name}/{shaderName}";
                    }));

                if (string.IsNullOrEmpty(materialSummary))
                {
                    materialSummary = "<no materials>";
                }

                Debug.Log(
                    "RobotPlacement renderer " +
                    $"path={GetHierarchyPath(robotRenderer.transform)}, " +
                    $"enabled={robotRenderer.enabled}, active={robotRenderer.gameObject.activeInHierarchy}, " +
                    $"boundsCenter={robotRenderer.bounds.center}, boundsSize={robotRenderer.bounds.size}, " +
                    $"materials={materialSummary}");
            }

            if (renderers.Length > 40)
            {
                Debug.Log($"RobotPlacement renderer diagnostics truncated: {renderers.Length - 40} more renderers");
            }
        }

        private static string GetHierarchyPath(Transform transform)
        {
            var names = new Stack<string>();
            var current = transform;
            while (current != null)
            {
                names.Push(current.name);
                current = current.parent;
            }

            return string.Join("/", names);
        }

        private void SetCurrentPlacementPose(
            PoseValue vrTableMarker,
            PoseValue vrRobotMarker,
            PoseValue vrRobotBase,
            string logSource,
            bool logPlacement,
            bool forcePoseLog)
        {
            m_currentVrTableMarker = vrTableMarker;
            m_currentVrRobotMarker = vrRobotMarker;
            m_currentVrRobotBase = vrRobotBase;
            m_hasCurrentPlacementPose = true;
            ApplyCurrentPlacementPose(logSource, logPlacement, forcePoseLog);
        }

        private void ApplyCurrentPlacementPose(string logSource, bool logPlacement, bool forcePoseLog)
        {
            PlaceRobotRoot(m_currentVrRobotBase, logPlacement);
            CreateTableMarkerAxes(m_currentVrTableMarker);
            CreateRobotRightEeAxes();
            CreateRobotBaseAxes(m_currentVrRobotBase);
            CreateArmRobotBaseAxes(m_currentVrRobotBase);
            LogRightEeAlignment(logSource, logPlacement || forcePoseLog);
            LogPlacementPose(logSource, m_currentVrTableMarker, m_currentVrRobotMarker, m_currentVrRobotBase, forcePoseLog);
            SetStatus(BuildUsageStatus(), false);
        }

        private void LogRightEeAlignment(string source, bool force)
        {
            if (!force && Time.unscaledTime < m_nextRightEeAlignmentLogTime)
            {
                return;
            }

            m_nextRightEeAlignmentLogTime = Time.unscaledTime + Mathf.Max(0.25f, m_poseDebugLogIntervalSeconds);
            var rightEe = m_robotInstanceRoot == null ? null : FindChildByName(m_robotInstanceRoot, m_robotMarkerTransformName);
            if (rightEe == null || !m_hasCurrentPlacementPose)
            {
                return;
            }

            var expectedRightEe = Compose(m_currentVrRobotMarker, Inverse(RightTcpToDetectedMarkerPose()));
            var actualRightEe = new PoseValue(rightEe.position, rightEe.rotation);
            var delta = Compose(Inverse(expectedRightEe), actualRightEe);
            Debug.Log(
                $"RealTrajectorySend RightEE visual alignment ({source}): " +
                $"expectedFromMarker={Format6D(expectedRightEe)}, actualUnityRightEE={Format6D(actualRightEe)}, " +
                $"deltaPositionMm={delta.position.magnitude * 1000f:F2}, " +
                $"deltaRotationDeg={Quaternion.Angle(Quaternion.identity, delta.rotation):F2}");
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCameraAccess(configured);
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == PassthroughCameraAccess.CameraPositionType.Left)
                {
                    ConfigureCameraAccess(cameraAccess);
                    return cameraAccess;
                }
            }

            var go = new GameObject("RobotPlacementCameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created);
            created.enabled = true;
            go.SetActive(true);
            return created;
        }

        private void ConfigureCameraAccess(PassthroughCameraAccess cameraAccess)
        {
            if (cameraAccess.enabled)
            {
                Debug.Log($"Using running {nameof(PassthroughCameraAccess)} with resolution {cameraAccess.CurrentResolution}.");
                return;
            }

            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
        }

        private static bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.GetTexture() != null &&
                   cameraAccess.CurrentResolution.x > 0 &&
                   cameraAccess.CurrentResolution.y > 0 &&
                   cameraAccess.GetColors().IsCreated;
        }

        private static byte[] CopyRgbaBytes(NativeArray<Color32> pixels, int pixelCount)
        {
            var copyCount = Mathf.Min(pixels.Length, pixelCount);
            var bytes = new byte[pixelCount * 4];
            for (var i = 0; i < copyCount; i++)
            {
                var offset = i * 4;
                var pixel = pixels[i];
                bytes[offset] = pixel.r;
                bytes[offset + 1] = pixel.g;
                bytes[offset + 2] = pixel.b;
                bytes[offset + 3] = pixel.a;
            }

            return bytes;
        }

        private static byte[] CopyRgbBytes(NativeArray<Color32> pixels, int pixelCount)
        {
            var copyCount = Mathf.Min(pixels.Length, pixelCount);
            var bytes = new byte[pixelCount * 3];
            for (var i = 0; i < copyCount; i++)
            {
                var offset = i * 3;
                var pixel = pixels[i];
                bytes[offset] = pixel.r;
                bytes[offset + 1] = pixel.g;
                bytes[offset + 2] = pixel.b;
            }

            return bytes;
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

        private static bool TryResolveJointName(ArticulationBody body, HashSet<string> qposNames, out string jointName)
        {
            if (qposNames.Contains(body.name))
            {
                jointName = body.name;
                return true;
            }

            var trimmedName = body.name.EndsWith("_vis", StringComparison.Ordinal)
                ? body.name.Substring(0, body.name.Length - 4)
                : body.name;
            if (qposNames.Contains(trimmedName))
            {
                jointName = trimmedName;
                return true;
            }

            if (TryResolveJointNameFromLinkName(trimmedName, qposNames, out jointName))
            {
                return true;
            }

            foreach (var component in body.GetComponents<Component>())
            {
                if (component == null || TryReadJointName(component, out var reflectedJointName) == false)
                {
                    continue;
                }

                if (qposNames.Contains(reflectedJointName))
                {
                    jointName = reflectedJointName;
                    return true;
                }
            }

            jointName = null;
            return false;
        }

        private static bool TryResolveJointNameFromLinkName(string linkName, HashSet<string> qposNames, out string jointName)
        {
            var match = Regex.Match(linkName, "^(?<side>left|right)_link(?<index>[1-6])$");
            if (match.Success)
            {
                var candidate = $"{match.Groups["side"].Value}_joint{match.Groups["index"].Value}";
                if (qposNames.Contains(candidate))
                {
                    jointName = candidate;
                    return true;
                }
            }

            jointName = null;
            return false;
        }

        private static bool TryReadJointName(Component component, out string jointName)
        {
            try
            {
                const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
                var type = component.GetType();
                var field = type.GetField("jointName", Flags);
                if (field?.GetValue(component) is string fieldValue && !string.IsNullOrWhiteSpace(fieldValue))
                {
                    jointName = fieldValue;
                    return true;
                }

                var property = type.GetProperty("jointName", Flags);
                if (property?.GetValue(component) is string propertyValue && !string.IsNullOrWhiteSpace(propertyValue))
                {
                    jointName = propertyValue;
                    return true;
                }
            }
            catch (Exception)
            {
            }

            jointName = null;
            return false;
        }

        private bool TryLoadPlacementPose(out PoseValue vrTableMarker, out PoseValue vrRobotMarker, out PoseValue vrRobotBase, out string source)
        {
            vrTableMarker = new PoseValue(Vector3.zero, Quaternion.identity);
            vrRobotBase = new PoseValue(Vector3.zero, Quaternion.identity);
            vrRobotMarker = new PoseValue(Vector3.zero, Quaternion.identity);
            source = string.Empty;

            if (TryLoadSavedVrRobotBase(out vrRobotBase, out var vrRobotBasePath))
            {
                if (TryLoadLatestTableCalibrationMeanTable(out vrTableMarker, out var directBasePath) &&
                    TryLoadTableMarkerToRobotMarker(out var directTableMarkerToRobotMarker, out var directTableMarkerToRobotMarkerPath))
                {
                    vrRobotMarker = Compose(vrTableMarker, directTableMarkerToRobotMarker);
                    source =
                        $"robot-base-vr: {Path.GetFileName(vrRobotBasePath)}\n" +
                        $"base: {Path.GetFileName(Path.GetDirectoryName(directBasePath))}\n" +
                        $"table-marker: {Path.GetFileName(directTableMarkerToRobotMarkerPath)}";
                }
                else
                {
                    vrTableMarker = PoseValue.Identity;
                    vrRobotMarker = vrRobotBase;
                    source = $"robot-base-vr: {Path.GetFileName(vrRobotBasePath)}";
                }

                Debug.Log(
                    $"RealTrajectorySend loaded T_VR_RobotBase from RobotPlacement adjustment output " +
                    $"and placed RobotBase directly: {vrRobotBasePath}");
                return true;
            }

            if (!TryLoadLatestTableCalibrationMeanTable(out vrTableMarker, out var basePath))
            {
                m_placementLoadStatus = "placement load failed: missing T_VR_TableMarker";
                Debug.LogWarning("RealTrajectorySend placement load failed: missing latest T_VR_TableMarker from TableCalibration.");
                return false;
            }

            if (!TryLoadSavedTableMarkerToRobotBase(out var tableMarkerToRobotBase, out var tableMarkerToRobotBasePath))
            {
                return false;
            }

            vrRobotBase = Compose(vrTableMarker, tableMarkerToRobotBase);
            if (TryLoadTableMarkerToRobotMarker(out var tableMarkerToRobotMarker, out var tableMarkerToRobotMarkerPath))
            {
                vrRobotMarker = Compose(vrTableMarker, tableMarkerToRobotMarker);
                source =
                    $"base: {Path.GetFileName(Path.GetDirectoryName(basePath))}\n" +
                    $"table-marker: {Path.GetFileName(tableMarkerToRobotMarkerPath)}\n" +
                    $"table-marker-robot-base: {Path.GetFileName(tableMarkerToRobotBasePath)}";
            }
            else
            {
                vrRobotMarker = vrRobotBase;
                source =
                    $"base: {Path.GetFileName(Path.GetDirectoryName(basePath))}\n" +
                    $"table-marker-robot-base: {Path.GetFileName(tableMarkerToRobotBasePath)}";
            }

            Debug.Log(
                $"RealTrajectorySend loaded T_TableMarker_RobotBase from RobotPlacement output " +
                $"and composed T_VR_RobotBase = T_VR_TableMarker * T_TableMarker_RobotBase: {tableMarkerToRobotBasePath}");
            return true;
        }

        private bool TryLoadSavedVrRobotBase(out PoseValue vrRobotBase, out string path)
        {
            var directory = Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
            path = Path.Combine(directory, m_vrRobotBaseInputFileName);
            if (!File.Exists(path))
            {
                vrRobotBase = new PoseValue(Vector3.zero, Quaternion.identity);
                Debug.Log($"RealTrajectorySend T_VR_RobotBase not found; falling back to T_TableMarker_RobotBase: {path}");
                return false;
            }

            if (!TryLoadPoseFile(path, out vrRobotBase))
            {
                m_placementLoadStatus = $"placement load failed: invalid {path}";
                Debug.LogWarning($"RealTrajectorySend placement load failed: invalid T_VR_RobotBase at {path}");
                return false;
            }

            var fileInfo = new FileInfo(path);
            m_placementLoadStatus =
                $"placement loaded direct: {Path.GetFileName(path)} {fileInfo.Length} bytes @ {fileInfo.LastWriteTime:HH:mm:ss}";
            Debug.Log($"RealTrajectorySend T_VR_RobotBase load complete: {path}, bytes={fileInfo.Length}, lastWrite={fileInfo.LastWriteTime:O}");
            return true;
        }

        private bool TryLoadSavedTableMarkerToRobotBase(out PoseValue tableMarkerToRobotBase, out string path)
        {
            var directory = Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
            path = Path.Combine(directory, m_tableMarkerToRobotBaseInputFileName);
            if (!File.Exists(path))
            {
                m_placementLoadStatus = $"placement load failed: missing {path}";
                Debug.LogWarning($"RealTrajectorySend placement load failed: missing T_TableMarker_RobotBase at {path}");
                tableMarkerToRobotBase = new PoseValue(Vector3.zero, Quaternion.identity);
                return false;
            }

            if (!TryLoadPoseFile(path, out tableMarkerToRobotBase))
            {
                m_placementLoadStatus = $"placement load failed: invalid {path}";
                Debug.LogWarning($"RealTrajectorySend placement load failed: invalid T_TableMarker_RobotBase at {path}");
                return false;
            }

            var fileInfo = new FileInfo(path);
            m_placementLoadStatus =
                $"placement loaded: {Path.GetFileName(path)} {fileInfo.Length} bytes @ {fileInfo.LastWriteTime:HH:mm:ss}";
            Debug.Log($"RealTrajectorySend placement load complete: {path}, bytes={fileInfo.Length}, lastWrite={fileInfo.LastWriteTime:O}");
            return true;
        }

        private bool TryLoadTableMarkerToRobotMarker(out PoseValue tableMarkerToRobotMarker, out string path)
        {
            tableMarkerToRobotMarker = new PoseValue(Vector3.zero, Quaternion.identity);
            var sessionDir = FindLatestSessionDirectory(m_robotMarkerCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDir))
            {
                path = Path.Combine(sessionDir, m_tableMarkerToRobotMarkerSessionFileName);
                if (TryLoadPoseFile(path, out tableMarkerToRobotMarker))
                {
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDir)
                ? null
                : Path.Combine(sessionDir, m_tableMarkerToRobotMarkerSessionFileName);
            return false;
        }

        private bool TryLoadLatestTableCalibrationMeanTable(out PoseValue vrTable, out string path)
        {
            vrTable = new PoseValue(Vector3.zero, Quaternion.identity);
            var sessionDir = FindLatestSessionDirectory(m_tableCalibrationCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDir))
            {
                var posePath = Path.Combine(sessionDir, m_meanVrTableMarkerSessionFileName);
                if (TryLoadPoseFile(posePath, out vrTable))
                {
                    path = posePath;
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDir)
                ? null
                : Path.Combine(sessionDir, m_meanVrTableMarkerSessionFileName);
            return false;
        }

        private bool TryLoadPoseFile(string path, out PoseValue pose)
        {
            pose = new PoseValue(Vector3.zero, Quaternion.identity);
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                return false;
            }

            try
            {
                var metadata = JsonUtility.FromJson<PoseMetadata>(File.ReadAllText(path));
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

        private string FindLatestSessionDirectory(string directoryName)
        {
            var root = Path.Combine(Application.persistentDataPath, directoryName);
            if (!Directory.Exists(root))
            {
                return null;
            }

            return Directory.GetDirectories(root)
                .OrderByDescending(File.GetLastWriteTimeUtc)
                .FirstOrDefault();
        }

        private Dictionary<string, float> ParseQpos(string json)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                m_warnings.Add("qpos file missing; using zero for all joints");
                return qpos;
            }

            var qposMatch = Regex.Match(json, "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}", RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                m_warnings.Add("qpos object missing; using zero for all joints");
                return qpos;
            }

            foreach (Match match in Regex.Matches(
                         qposMatch.Groups["body"].Value,
                         "\"(?<name>[^\"]+)\"\\s*:\\s*(?<value>[-+0-9.eE]+)"))
            {
                if (float.TryParse(match.Groups["value"].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
                {
                    qpos[match.Groups["name"].Value] = value;
                }
            }

            Debug.Log($"RobotPlacement loaded qpos joints: {qpos.Count}");
            return qpos;
        }

        private void CreateRobotBaseAxes(PoseValue vrRobotBase)
        {
            m_robotBaseAxes ??= new[]
            {
                CreateAxis("RobotBase +X", Color.red),
                CreateAxis("RobotBase +Y", Color.green),
                CreateAxis("RobotBase +Z", Color.blue)
            };

            SetAxis(m_robotBaseAxes[0], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(m_robotBaseAxes[1], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(m_robotBaseAxes[2], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.forward * m_axisLengthMeters);
        }

        private void CreateArmRobotBaseAxes(PoseValue vrRobotBase)
        {
            if (m_hasRobotBaseToLeftRobotBase)
            {
                var vrLeftRobotBase = Compose(vrRobotBase, m_robotBaseToLeftRobotBase);
                m_leftRobotBaseAxes ??= new[]
                {
                    CreateAxis("LeftRobotBase +X", Color.red),
                    CreateAxis("LeftRobotBase +Y", Color.green),
                    CreateAxis("LeftRobotBase +Z", Color.blue)
                };
                SetPoseAxes(m_leftRobotBaseAxes, vrLeftRobotBase);
            }

            if (m_hasRobotBaseToRightRobotBase)
            {
                var vrRightRobotBase = Compose(vrRobotBase, m_robotBaseToRightRobotBase);
                m_rightRobotBaseAxes ??= new[]
                {
                    CreateAxis("RightRobotBase +X", Color.red),
                    CreateAxis("RightRobotBase +Y", Color.green),
                    CreateAxis("RightRobotBase +Z", Color.blue)
                };
                SetPoseAxes(m_rightRobotBaseAxes, vrRightRobotBase);
            }
        }

        private void UpdateControllerTcpAxes(PlacementPoseMetadata leftTcpVr, PlacementPoseMetadata rightTcpVr)
        {
            if (!m_showControllerTcpAxes)
            {
                HideAxes(m_leftControllerTcpAxes);
                HideAxes(m_rightControllerTcpAxes);
                return;
            }

            if (leftTcpVr.valid)
            {
                m_leftControllerTcpAxes ??= CreatePoseAxes("LeftTCP");
                SetPoseAxes(m_leftControllerTcpAxes, leftTcpVr.ToPoseValue());
            }
            else
            {
                HideAxes(m_leftControllerTcpAxes);
            }

            if (rightTcpVr.valid)
            {
                m_rightControllerTcpAxes ??= CreatePoseAxes("RightTCP");
                SetPoseAxes(m_rightControllerTcpAxes, rightTcpVr.ToPoseValue());
            }
            else
            {
                HideAxes(m_rightControllerTcpAxes);
            }
        }

        private void UpdateControllerRawAxes(
            PlacementPoseMetadata leftController,
            PlacementPoseMetadata rightController)
        {
            if (!m_showControllerRawAxes)
            {
                HideAxes(m_leftControllerRawAxes);
                HideAxes(m_rightControllerRawAxes);
                return;
            }

            if (leftController.valid)
            {
                m_leftControllerRawAxes ??= CreatePoseAxes("LeftControllerRaw");
                SetPoseAxes(m_leftControllerRawAxes, leftController.ToPoseValue());
            }
            else
            {
                HideAxes(m_leftControllerRawAxes);
            }

            if (rightController.valid)
            {
                m_rightControllerRawAxes ??= CreatePoseAxes("RightControllerRaw");
                SetPoseAxes(m_rightControllerRawAxes, rightController.ToPoseValue());
            }
            else
            {
                HideAxes(m_rightControllerRawAxes);
            }
        }

        private void CreateTableMarkerAxes(PoseValue vrTableMarker)
        {
            m_tableMarkerAxes ??= new[]
            {
                CreateAxis("TableMarker +X", Color.red),
                CreateAxis("TableMarker +Y", Color.green),
                CreateAxis("TableMarker +Z", Color.blue)
            };

            SetAxis(m_tableMarkerAxes[0], vrTableMarker.position, vrTableMarker.position + vrTableMarker.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(m_tableMarkerAxes[1], vrTableMarker.position, vrTableMarker.position + vrTableMarker.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(m_tableMarkerAxes[2], vrTableMarker.position, vrTableMarker.position + vrTableMarker.rotation * Vector3.forward * m_axisLengthMeters);
        }

        private void CreateRobotRightEeAxes()
        {
            var rightEe = m_robotInstanceRoot == null ? null : FindChildByName(m_robotInstanceRoot, m_robotMarkerTransformName);
            if (rightEe == null)
            {
                HideAxes(m_robotRightEeAxes);
                return;
            }

            // Keep the visual comparison in Unity space. The URDF/ZMQ axis conversion happens only after this point.
            m_robotRightEeAxes ??= CreatePoseAxes("RobotRightEE");
            SetPoseAxes(m_robotRightEeAxes, new PoseValue(rightEe.position, rightEe.rotation));
        }

        private void SetPoseAxes(LineRenderer[] axes, PoseValue pose)
        {
            if (axes == null || axes.Length < 3)
            {
                return;
            }

            SetAxis(axes[0], pose.position, pose.position + pose.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(axes[1], pose.position, pose.position + pose.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(axes[2], pose.position, pose.position + pose.rotation * Vector3.forward * m_axisLengthMeters);
        }

        private LineRenderer[] CreatePoseAxes(string name)
        {
            return new[]
            {
                CreateAxis($"{name} +X", Color.red),
                CreateAxis($"{name} +Y", Color.green),
                CreateAxis($"{name} +Z", Color.blue)
            };
        }

        private static void HideAxes(LineRenderer[] axes)
        {
            if (axes == null)
            {
                return;
            }

            foreach (var axis in axes)
            {
                if (axis != null)
                {
                    axis.positionCount = 0;
                }
            }
        }

        private bool LogPlacementPose(string source, PoseValue vrTableMarker, PoseValue vrRobotMarker, PoseValue vrRobotBase, bool force)
        {
            if (!force && Time.unscaledTime < m_nextPoseDebugLogTime)
            {
                return false;
            }

            m_nextPoseDebugLogTime = Time.unscaledTime + Mathf.Max(0.1f, m_poseDebugLogIntervalSeconds);
            var entry = new PoseDebugLogEntry
            {
                source = source,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                T_VR_TableMarker = PoseDebugTransform.From(vrTableMarker),
                T_VR_RobotMarker = PoseDebugTransform.From(vrRobotMarker),
                T_VR_RobotBase = PoseDebugTransform.From(vrRobotBase)
            };
            m_poseDebugLogFile.entries.Add(entry);
            WritePoseDebugLogFile();
            Debug.Log(
                $"RobotPlacement pose debug ({source}) " +
                $"T_VR_TableMarker={FormatSe3(vrTableMarker)} 6D={Format6D(vrTableMarker)}; " +
                $"T_VR_RobotMarker={FormatSe3(vrRobotMarker)} 6D={Format6D(vrRobotMarker)}; " +
                $"T_VR_RobotBase={FormatSe3(vrRobotBase)} 6D={Format6D(vrRobotBase)}; " +
                $"json={m_poseDebugLogPath}");
            return true;
        }

        private string BuildUsageStatus()
        {
            return BuildRealtimeZmqStatus();
        }

        private string BuildRealtimeZmqStatus()
        {
            var ready = m_zmqPublisher != null && m_zmqPublisher.IsReady ? "sending" : "not sending";
            var placement = m_hasCurrentPlacementPose ? "ok" : "missing placement";
            var cameraReady = IsCameraReady(m_cameraAccess);
            var camera = cameraReady ? "ok" : "waiting";
            var error = string.IsNullOrEmpty(m_zmqLastError) ? "none" : m_zmqLastError;
            var image = m_zmqSendImage ? $"on, camera {camera}" : "off";
            var eeRotationDifference = m_hasZmqEeRotationDifference
                ? $"{m_zmqEeRotationDifferenceDeg:F1} deg"
                : "--";
            var status =
                $"zmq/seq: {ready} ({m_zmqSequence})\n" +
                $"image/ee/payload: {m_zmqFreshCameraHz:F1}/{m_zmqEePoseHz:F1}/{m_zmqPayloadHz:F1} Hz " +
                $"(target {m_zmqPublishRateHz:F1})\n" +
                $"ee rotation diff: {eeRotationDifference} (0 = parallel)\n" +
                BuildRobotPoseDistanceStatus();
            var hasIssue = !m_hasCurrentPlacementPose ||
                           (m_zmqSendImage && !cameraReady) ||
                           !string.IsNullOrEmpty(m_zmqLastError);
            if (hasIssue)
            {
                status +=
                    $"\nee frame: {ZmqEePoseFrameName()}\n" +
                    $"placement/image: {placement}/{image}\n" +
                    $"{m_placementLoadStatus}\n" +
                    $"error: {error}";
            }

            return status;
        }

        private string BuildRobotPoseDistanceStatus()
        {
            var leftTcp = FindChildByName(m_robotInstanceRoot, "left_tcp");
            var rightTcp = FindChildByName(m_robotInstanceRoot, "right_tcp");
            var robotHead = FindChildByName(m_robotInstanceRoot, "head_link2");
            var leftDistance = m_hasLatestLeftTcpVr && rightTcp != null
                ? Vector3.Distance(m_latestLeftTcpVr.position, rightTcp.position).ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var rightDistance = m_hasLatestRightTcpVr && leftTcp != null
                ? Vector3.Distance(m_latestRightTcpVr.position, leftTcp.position).ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var headDistance = m_hasLatestHeadVr && robotHead != null
                ? Vector3.Distance(m_latestHeadVr.position, robotHead.position).ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var headHeightDifferenceCm = m_hasLatestHeadVr && robotHead != null
                ? (Mathf.Abs(m_latestHeadVr.position.y - robotHead.position.y) * 100f).ToString("F1", CultureInfo.InvariantCulture)
                : "--";
            return
                $"distance l_ee/r_ee/head: {leftDistance}/{rightDistance}/{headDistance} m " +
                $"head_h: {headHeightDifferenceCm} cm";
        }

        private string BuildRotationAxisDifferenceStatus(PoseValue vrTableMarker, PoseValue vrRobotBase)
        {
            return
                $"RobotBase +X <-> TableMarker +Y: {AxisAngleDeg(vrRobotBase.rotation * Vector3.right, vrTableMarker.rotation * Vector3.up):F2} deg\n" +
                $"RobotBase +Y <-> TableMarker +Z: {AxisAngleDeg(vrRobotBase.rotation * Vector3.up, vrTableMarker.rotation * Vector3.forward):F2} deg\n" +
                $"RobotBase +Z <-> TableMarker +X: {AxisAngleDeg(vrRobotBase.rotation * Vector3.forward, vrTableMarker.rotation * Vector3.right):F2} deg\n" +
                $"RobotBase +X <-> VR +X: {AxisAngleDeg(vrRobotBase.rotation * Vector3.right, Vector3.right):F2} deg\n" +
                $"RobotBase +Y <-> VR +Y: {AxisAngleDeg(vrRobotBase.rotation * Vector3.up, Vector3.up):F2} deg\n" +
                $"RobotBase +Z <-> VR +Z: {AxisAngleDeg(vrRobotBase.rotation * Vector3.forward, Vector3.forward):F2} deg";
        }

        private static float AxisAngleDeg(Vector3 a, Vector3 b)
        {
            var denominator = Mathf.Max(1e-6f, a.magnitude * b.magnitude);
            var dot = Mathf.Clamp(Vector3.Dot(a, b) / denominator, -1f, 1f);
            return Mathf.Acos(dot) * Mathf.Rad2Deg;
        }

        private void WritePoseDebugLogFile()
        {
            if (string.IsNullOrEmpty(m_poseDebugLogPath))
            {
                var directory = Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
                Directory.CreateDirectory(directory);
                m_poseDebugLogPath = Path.Combine(directory, m_poseDebugLogFileName);
            }

            File.WriteAllText(m_poseDebugLogPath, JsonUtility.ToJson(m_poseDebugLogFile, true));
        }

        private void StartRealtimeZmqPublisher()
        {
            StopRealtimeZmqPublisher();
            m_zmqHasPendingCameraBundle = false;
            m_zmqLastObservedCameraTimestampNsMonotonic = 0;
            m_hasZmqEeRotationDifference = false;
            m_zmqPublisher = new RealtimeZmqPublisher();
            if (m_zmqPublisher.TryBind(m_zmqBindAddress, out var status))
            {
                m_zmqStatus = status;
                Debug.Log($"RealTrajectorySend ZMQ publisher ready: {status}");
                return;
            }

            m_zmqStatus = status;
            Debug.LogWarning($"RealTrajectorySend ZMQ publisher unavailable: {status}");
        }

        private void StopRealtimeZmqPublisher()
        {
            m_zmqPublisher?.Dispose();
            m_zmqPublisher = null;
        }

        private void UpdateRealtimeZmqPublishing()
        {
            m_zmqWindowUpdateCount++;
            UpdateZmqCameraCache();
            var now = Time.unscaledTime;
            if (m_zmqPublishRateHz <= 0f)
            {
                PublishRealtimeZmqFrame();
                UpdateRealtimeZmqStats();
                SetStatus(BuildRealtimeZmqStatus(), false);
                return;
            }

            if (now < m_nextZmqPublishTime)
            {
                return;
            }

            var interval = 1f / m_zmqPublishRateHz;
            m_nextZmqPublishTime = NextScheduledTime(m_nextZmqPublishTime, now, interval);
            PublishRealtimeZmqFrame();
            UpdateRealtimeZmqStats();
            SetStatus(BuildRealtimeZmqStatus(), false);
        }

        private void UpdateZmqCameraCache()
        {
            if (!m_zmqSendImage || !IsCameraReady(m_cameraAccess))
            {
                return;
            }

            if (!m_cameraAccess.IsUpdatedThisFrame)
            {
                return;
            }

            if (!TryGetCameraTimestampNsMonotonic(m_cameraAccess, out var cameraTimestampNsMonotonic) ||
                cameraTimestampNsMonotonic <= 0)
            {
                m_zmqLastError = "camera monotonic timestamp unavailable";
                return;
            }

            if (cameraTimestampNsMonotonic == m_zmqLastObservedCameraTimestampNsMonotonic)
            {
                return;
            }

            m_zmqLastObservedCameraTimestampNsMonotonic = cameraTimestampNsMonotonic;
            m_zmqWindowFreshCameraFrameCount++;
            var cameraTimestampUtc = m_cameraAccess.Timestamp.ToUniversalTime();
            if (!TryReadCameraBytesForZmq(
                    out var imageBytes,
                    out var width,
                    out var height,
                    out var channels))
            {
                return;
            }

            var cameraTimestampSeconds = cameraTimestampNsMonotonic * 1e-9;
            if (!TryReadArmTcpForZmq(true, cameraTimestampSeconds, out var leftTcp, out var rightTcp, out var head))
            {
                m_zmqLastError = "missing timestamp-aligned left/right TCP or head pose";
                return;
            }

            m_zmqCachedImageBytes = imageBytes;
            m_zmqCachedImageWidth = width;
            m_zmqCachedImageHeight = height;
            m_zmqCachedImageChannels = channels;
            m_zmqCachedCameraTimestampUtc = cameraTimestampUtc;
            m_zmqCachedLeftTcp = leftTcp;
            m_zmqCachedRightTcp = rightTcp;
            m_zmqCachedHead = head;
            m_zmqHasPendingCameraBundle = true;
            m_zmqWindowEePoseCount++;
        }

        private static float NextScheduledTime(float previousNextTime, float now, float interval)
        {
            if (previousNextTime <= 0f || now - previousNextTime > interval * 4f)
            {
                return now + interval;
            }

            var nextTime = previousNextTime + interval;
            return nextTime <= now ? now + interval : nextTime;
        }

        private void PublishRealtimeZmqFrame()
        {
            if (m_zmqPublisher == null || !m_zmqPublisher.IsReady)
            {
                m_zmqLastError = m_zmqStatus;
                return;
            }

            var unixSeconds = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
            var hasCameraTimestamp = false;
            byte[] imageBytes = null;
            string json;
            PoseValue leftTcp;
            PoseValue rightTcp;
            PoseValue head;
            if (m_zmqSendImage)
            {
                if (!m_zmqHasPendingCameraBundle)
                {
                    return;
                }

                imageBytes = m_zmqCachedImageBytes;
                hasCameraTimestamp = true;
                unixSeconds = (m_zmqCachedCameraTimestampUtc.ToUniversalTime() - DateTime.UnixEpoch).TotalSeconds;
                leftTcp = m_zmqCachedLeftTcp;
                rightTcp = m_zmqCachedRightTcp;
                head = m_zmqCachedHead;
            }
            else if (!TryReadArmTcpForZmq(false, 0.0, out leftTcp, out rightTcp, out head))
            {
                m_zmqLastError = "missing left/right TCP or head pose";
                return;
            }

            var seq = m_zmqSequence + 1;
            if (m_zmqSendImage)
            {
                json = BuildZmqJson(
                    seq,
                    unixSeconds,
                    m_zmqCachedImageWidth,
                    m_zmqCachedImageHeight,
                    m_zmqCachedImageChannels,
                    leftTcp,
                    rightTcp,
                    head);
            }
            else
            {
                json = BuildZmqPoseOnlyJson(seq, unixSeconds, leftTcp, rightTcp, head);
            }

            var jsonBytes = Encoding.UTF8.GetBytes(json);
            if (!m_zmqSendImage)
            {
                m_zmqWindowEePoseCount++;
            }

            if (m_zmqPublisher.TrySend(jsonBytes, imageBytes, out var status))
            {
                m_zmqSequence = seq;
                m_zmqStatus = status;
                m_zmqLastError = "";
                m_zmqWindowPayloadCount++;
                m_zmqEeRotationDifferenceDeg = Quaternion.Angle(
                    NormalizeQuaternion(leftTcp.rotation),
                    NormalizeQuaternion(rightTcp.rotation));
                m_hasZmqEeRotationDifference = true;
                if (hasCameraTimestamp)
                {
                    m_zmqHasPendingCameraBundle = false;
                }
                LogTransmittedRobotFrameEePose(seq, leftTcp, rightTcp);
            }
            else
            {
                m_zmqStatus = status;
                m_zmqLastError = status;
            }
        }

        private void LogTransmittedRobotFrameEePose(long seq, PoseValue leftTcpUrdf, PoseValue rightTcpUrdf)
        {
            if (Time.unscaledTime < m_nextZmqPoseLogTime)
            {
                return;
            }

            m_nextZmqPoseLogTime = Time.unscaledTime + Mathf.Max(0.1f, m_poseDebugLogIntervalSeconds);
            Debug.Log(
                $"RealTrajectorySend transmitted EE pose seq={seq} frame={ZmqEePoseFrameName()}: " +
                $"left={FormatSe3(leftTcpUrdf)} 6D={Format6D(leftTcpUrdf)}; " +
                $"right={FormatSe3(rightTcpUrdf)} 6D={Format6D(rightTcpUrdf)}");
        }

        private void UpdateRealtimeZmqStats()
        {
            if (m_zmqStatsWindowStartRealtime <= 0f)
            {
                m_zmqStatsWindowStartRealtime = Time.realtimeSinceStartup;
                return;
            }

            var now = Time.realtimeSinceStartup;
            var duration = now - m_zmqStatsWindowStartRealtime;
            if (duration < 1f)
            {
                return;
            }

            m_zmqEePoseHz = m_zmqWindowEePoseCount / duration;
            m_zmqPayloadHz = m_zmqWindowPayloadCount / duration;
            m_zmqFreshCameraHz = m_zmqWindowFreshCameraFrameCount / duration;
            m_zmqUpdateHz = m_zmqWindowUpdateCount / duration;
            m_zmqWindowEePoseCount = 0;
            m_zmqWindowPayloadCount = 0;
            m_zmqWindowFreshCameraFrameCount = 0;
            m_zmqWindowUpdateCount = 0;
            m_zmqStatsWindowStartRealtime = now;
        }

        private bool TryReadArmTcpForZmq(
            bool useControllerTimestamp,
            double controllerTimestampSeconds,
            out PoseValue leftTcpUrdf,
            out PoseValue rightTcpUrdf,
            out PoseValue headUrdf)
        {
            leftTcpUrdf = PoseValue.Identity;
            rightTcpUrdf = PoseValue.Identity;
            headUrdf = PoseValue.Identity;
            if (!m_hasCurrentPlacementPose)
            {
                return false;
            }

            var leftController = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.ControllerLeft, controllerTimestampSeconds)
                : ReadTransformPose(m_leftController);
            var rightController = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.ControllerRight, controllerTimestampSeconds)
                : ReadTransformPose(m_rightController);
            var head = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.Head, controllerTimestampSeconds)
                : ReadTransformPose(m_head);
            UpdateControllerRawAxes(leftController, rightController);
            var leftTcpVr = ControllerTcpPose(leftController, m_hasLeftControllerToTcp, m_leftControllerToTcp);
            var rightTcpVr = ControllerTcpPose(rightController, m_hasRightControllerToTcp, m_rightControllerToTcp);
            m_hasLatestLeftTcpVr = leftTcpVr.valid;
            m_hasLatestRightTcpVr = rightTcpVr.valid;
            m_hasLatestHeadVr = head.valid;
            if (m_hasLatestLeftTcpVr)
            {
                m_latestLeftTcpVr = leftTcpVr.ToPoseValue();
            }
            if (m_hasLatestRightTcpVr)
            {
                m_latestRightTcpVr = rightTcpVr.ToPoseValue();
            }
            if (m_hasLatestHeadVr)
            {
                m_latestHeadVr = head.ToPoseValue();
            }
            UpdateControllerTcpAxes(leftTcpVr, rightTcpVr);
            var leftTcpTable = TableMarkerPoseFromVrPose(leftTcpVr);
            var rightTcpTable = TableMarkerPoseFromVrPose(rightTcpVr);
            var headTable = TableMarkerPoseFromVrPose(head);
            var tableMarkerToRobotBase = CurrentTableMarkerToRobotBase();
            var leftReference = tableMarkerToRobotBase;
            var rightReference = tableMarkerToRobotBase;
            var hasLeftReference = true;
            var hasRightReference = true;
            if (m_zmqEePoseReferenceFrame == ZmqEePoseReferenceFrame.ArmBase)
            {
                leftReference = Compose(tableMarkerToRobotBase, m_robotBaseToLeftRobotBase);
                rightReference = Compose(tableMarkerToRobotBase, m_robotBaseToRightRobotBase);
                hasLeftReference = m_hasRobotBaseToLeftRobotBase;
                hasRightReference = m_hasRobotBaseToRightRobotBase;
            }

            // ZMQ output is intentionally crossed: physical right drives robot left, and physical left drives robot right.
            var leftTcpUnity = PoseInReferenceFrame(rightTcpTable, leftReference, hasLeftReference);
            var rightTcpUnity = PoseInReferenceFrame(leftTcpTable, rightReference, hasRightReference);
            var headUnity = PoseInReferenceFrame(headTable, leftReference, hasLeftReference);
            var leftTcpMetadata = RobotBasePoseToUrdfPose(leftTcpUnity);
            var rightTcpMetadata = RobotBasePoseToUrdfPose(rightTcpUnity);
            var headMetadata = RobotBasePoseToUrdfPose(headUnity);
            if (!leftTcpMetadata.valid || !rightTcpMetadata.valid || !headMetadata.valid)
            {
                return false;
            }

            leftTcpUrdf = leftTcpMetadata.ToPoseValue();
            rightTcpUrdf = rightTcpMetadata.ToPoseValue();
            headUrdf = headMetadata.ToPoseValue();
            return true;
        }

        private bool TryReadCameraBytesForZmq(
            out byte[] image,
            out int width,
            out int height,
            out int channels)
        {
            image = null;
            width = 0;
            height = 0;
            channels = 0;
            if (!IsCameraReady(m_cameraAccess))
            {
                return false;
            }

            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = m_cameraAccess.GetColors();
            width = resolution.x;
            height = resolution.y;
            channels = m_zmqSendRgb ? 3 : 4;
            image = m_zmqSendRgb
                ? CopyRgbBytes(pixels, pixelCount)
                : CopyRgbaBytes(pixels, pixelCount);
            return true;
        }

        private string BuildZmqJson(long seq, double unixSeconds, int width, int height, int channels, PoseValue leftTcpUrdf, PoseValue rightTcpUrdf, PoseValue head)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"ee_frame\":\"{ZmqEePoseFrameName()}\"," +
                $"\"buttons\":{BuildControllerButtonsJson()}," +
                $"\"image\":{{\"h\":{height},\"w\":{width},\"c\":{channels},\"order\":\"{(channels == 3 ? "RGB" : "RGBA")}\",\"flip_v\":{(m_zmqImageFlipV ? "true" : "false")}}}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}," +
                $"\"head\":{PoseToZmqJson(head)}" +
                "}";
        }

        private string BuildZmqPoseOnlyJson(long seq, double unixSeconds, PoseValue leftTcpUrdf, PoseValue rightTcpUrdf, PoseValue head)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"ee_frame\":\"{ZmqEePoseFrameName()}\"," +
                $"\"buttons\":{BuildControllerButtonsJson()}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}," +
                $"\"head\":{PoseToZmqJson(head)}" +
                "}";
        }

        private string ZmqEePoseFrameName()
        {
            return m_zmqEePoseReferenceFrame == ZmqEePoseReferenceFrame.ArmBase
                ? "arm_base"
                : "robot_base";
        }

        private static string BuildControllerButtonsJson()
        {
            var leftThumbstick = OVRInput.Get(OVRInput.RawAxis2D.LThumbstick);
            var rightThumbstick = OVRInput.Get(OVRInput.RawAxis2D.RThumbstick);
            return
                "{" +
                "\"left\":{" +
                $"\"a\":{BoolJson(OVRInput.Get(OVRInput.RawButton.A))}," +
                $"\"b\":{BoolJson(OVRInput.Get(OVRInput.RawButton.B))}," +
                $"\"index_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RIndexTrigger))}," +
                $"\"hand_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RHandTrigger))}," +
                $"\"thumbstick_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RThumbstick))}," +
                $"\"index_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.RIndexTrigger))}," +
                $"\"hand_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.RHandTrigger))}," +
                $"\"thumbstick\":[{FloatJson(rightThumbstick.x)},{FloatJson(rightThumbstick.y)}]" +
                "}," +
                "\"right\":{" +
                $"\"x\":{BoolJson(OVRInput.Get(OVRInput.RawButton.X))}," +
                $"\"y\":{BoolJson(OVRInput.Get(OVRInput.RawButton.Y))}," +
                $"\"menu\":{BoolJson(OVRInput.Get(OVRInput.RawButton.Start))}," +
                $"\"index_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LIndexTrigger))}," +
                $"\"hand_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LHandTrigger))}," +
                $"\"thumbstick_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LThumbstick))}," +
                $"\"index_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.LIndexTrigger))}," +
                $"\"hand_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.LHandTrigger))}," +
                $"\"thumbstick\":[{FloatJson(leftThumbstick.x)},{FloatJson(leftThumbstick.y)}]" +
                "}" +
                "}";
        }

        private static string BoolJson(bool value)
        {
            return value ? "true" : "false";
        }

        private static string FloatJson(float value)
        {
            return value.ToString("F4", CultureInfo.InvariantCulture);
        }

        private static string PoseToZmqJson(PoseValue pose)
        {
            var rotation = NormalizeQuaternion(pose.rotation);
            return
                "{" +
                $"\"pos\":[{pose.position.x.ToString("F6", CultureInfo.InvariantCulture)},{pose.position.y.ToString("F6", CultureInfo.InvariantCulture)},{pose.position.z.ToString("F6", CultureInfo.InvariantCulture)}]," +
                $"\"quat\":[{rotation.x.ToString("F7", CultureInfo.InvariantCulture)},{rotation.y.ToString("F7", CultureInfo.InvariantCulture)},{rotation.z.ToString("F7", CultureInfo.InvariantCulture)},{rotation.w.ToString("F7", CultureInfo.InvariantCulture)}]" +
                "}";
        }

        private PoseValue CurrentTableMarkerToRobotBase()
        {
            return Compose(Inverse(m_currentVrTableMarker), m_currentVrRobotBase);
        }

        private PlacementPoseMetadata ReadControllerPoseAtTime(OVRPlugin.Node node, double timestampSeconds)
        {
            if (timestampSeconds <= 0)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var state = OVRPlugin.GetNodePoseStateAtTime(timestampSeconds, node);
            if (state.Time <= 0)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var trackingPose = state.Pose.ToOVRPose();
            if (m_trackingSpace != null)
            {
                return PlacementPoseMetadata.From(new PoseValue(
                    m_trackingSpace.TransformPoint(trackingPose.position),
                    m_trackingSpace.rotation * trackingPose.orientation));
            }

            var mainCamera = Camera.main;
            if (mainCamera == null)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var worldPose = trackingPose.ToWorldSpacePose(mainCamera);
            return PlacementPoseMetadata.From(new PoseValue(worldPose.position, worldPose.orientation));
        }

        private static bool TryGetCameraTimestampNsMonotonic(PassthroughCameraAccess cameraAccess, out long timestampNs)
        {
            timestampNs = 0;
            if (!IsCameraReady(cameraAccess) || s_cameraTimestampNsMonotonicField == null)
            {
                return false;
            }

            var value = s_cameraTimestampNsMonotonicField.GetValue(cameraAccess);
            if (value is not long fieldValue || fieldValue <= 0)
            {
                return false;
            }

            timestampNs = fieldValue;
            return true;
        }

        private static PlacementPoseMetadata ReadTransformPose(Transform transform)
        {
            if (transform == null)
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(new PoseValue(transform.position, transform.rotation));
        }

        private static PlacementPoseMetadata ControllerTcpPose(
            PlacementPoseMetadata controller,
            bool hasControllerToTcp,
            PoseValue controllerToTcp)
        {
            if (!controller.valid || !hasControllerToTcp)
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(Compose(controller.ToPoseValue(), controllerToTcp));
        }

        private PlacementPoseMetadata TableMarkerPoseFromVrPose(PlacementPoseMetadata vrPose)
        {
            if (!vrPose.valid || !m_hasCurrentPlacementPose)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var tableMarkerPose = Compose(Inverse(m_currentVrTableMarker), vrPose.ToPoseValue());
            return PlacementPoseMetadata.From(tableMarkerPose);
        }

        private static PlacementPoseMetadata PoseInReferenceFrame(
            PlacementPoseMetadata tableMarkerPose,
            PoseValue tableMarkerToReference,
            bool hasReference)
        {
            if (!tableMarkerPose.valid || !hasReference)
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(Compose(Inverse(tableMarkerToReference), tableMarkerPose.ToPoseValue()));
        }

        private static PlacementPoseMetadata RobotBasePoseToUrdfPose(PlacementPoseMetadata unityRobotBasePose)
        {
            return unityRobotBasePose.valid
                ? PlacementPoseMetadata.From(UnityRobotBasePoseToUrdfPose(unityRobotBasePose.ToPoseValue()))
                : PlacementPoseMetadata.Invalid();
        }

        private static PoseValue UnityRobotBasePoseToUrdfPose(PoseValue unityPose)
        {
            return new PoseValue(
                UnityDirectionToUrdfDirection(unityPose.position),
                UnityRobotBaseRotationToUrdfRotation(unityPose.rotation));
        }

        private static Vector3 UnityDirectionToUrdfDirection(Vector3 unity)
        {
            return new Vector3(unity.z, -unity.x, unity.y);
        }

        private static Vector3 UrdfDirectionToUnityDirection(Vector3 urdf)
        {
            return new Vector3(-urdf.y, urdf.z, urdf.x);
        }

        private static Quaternion UnityRobotBaseRotationToUrdfRotation(Quaternion unityRotation)
        {
            var urdfXInUnity = UrdfDirectionToUnityDirection(Vector3.right);
            var urdfYInUnity = UrdfDirectionToUnityDirection(Vector3.up);
            var urdfZInUnity = UrdfDirectionToUnityDirection(Vector3.forward);
            var urdfX = UnityDirectionToUrdfDirection(unityRotation * urdfXInUnity);
            var urdfY = UnityDirectionToUrdfDirection(unityRotation * urdfYInUnity);
            var urdfZ = UnityDirectionToUrdfDirection(unityRotation * urdfZInUnity);
            return NormalizeQuaternion(QuaternionFromBasis(urdfX, urdfY, urdfZ));
        }

        private static Quaternion QuaternionFromBasis(Vector3 xAxis, Vector3 yAxis, Vector3 zAxis)
        {
            var matrix = Matrix4x4.identity;
            matrix.SetColumn(0, new Vector4(xAxis.x, xAxis.y, xAxis.z, 0f));
            matrix.SetColumn(1, new Vector4(yAxis.x, yAxis.y, yAxis.z, 0f));
            matrix.SetColumn(2, new Vector4(zAxis.x, zAxis.y, zAxis.z, 0f));
            return matrix.rotation;
        }

        private static string FormatSe3(PoseValue pose)
        {
            var matrix = Matrix4x4.TRS(pose.position, pose.rotation, Vector3.one);
            return
                $"[[{matrix.m00:F4}, {matrix.m01:F4}, {matrix.m02:F4}, {matrix.m03:F4}], " +
                $"[{matrix.m10:F4}, {matrix.m11:F4}, {matrix.m12:F4}, {matrix.m13:F4}], " +
                $"[{matrix.m20:F4}, {matrix.m21:F4}, {matrix.m22:F4}, {matrix.m23:F4}], " +
                "[0.0000, 0.0000, 0.0000, 1.0000]]";
        }

        private static float[] Se3RowMajor(PoseValue pose)
        {
            var matrix = Matrix4x4.TRS(pose.position, pose.rotation, Vector3.one);
            return new[]
            {
                matrix.m00, matrix.m01, matrix.m02, matrix.m03,
                matrix.m10, matrix.m11, matrix.m12, matrix.m13,
                matrix.m20, matrix.m21, matrix.m22, matrix.m23,
                0f, 0f, 0f, 1f
            };
        }

        private static string Format6D(PoseValue pose)
        {
            var euler = pose.rotation.eulerAngles;
            return
                $"[x={pose.position.x:F4}, y={pose.position.y:F4}, z={pose.position.z:F4}, " +
                $"rx={euler.x:F2}, ry={euler.y:F2}, rz={euler.z:F2}]";
        }

        private LineRenderer CreateAxis(string name, Color color)
        {
            var lineGo = new GameObject(name);
            var line = lineGo.AddComponent<LineRenderer>();
            line.material = CreateMaterial(color);
            line.widthMultiplier = 0.01f;
            line.useWorldSpace = true;
            line.positionCount = 2;
            return line;
        }

        private static void SetAxis(LineRenderer line, Vector3 start, Vector3 end)
        {
            if (line == null)
            {
                return;
            }

            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private void CreateStatusText()
        {
            var root = new GameObject("RobotPlacementStatus");
            if (m_head != null)
            {
                root.transform.SetParent(m_head, false);
                root.transform.localPosition = m_statusLocalPosition;
                root.transform.localRotation = Quaternion.identity;
            }
            else
            {
                root.transform.position = new Vector3(0f, 1.4f, 1.2f);
            }

            m_statusText = root.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.006f;
            m_statusText.color = Color.green;
        }

        private void SetStatus(string message, bool log = true)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }

            if (log)
            {
                Debug.Log($"RobotPlacement status: {message}");
            }
        }

        private IEnumerator LoadStreamingText(string path, Action<string> onLoaded)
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
                        m_warnings.Add($"failed to read: {path}");
                        Debug.LogWarning($"Failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }
            else
            {
                m_warnings.Add($"file not found: {path}");
            }

            onLoaded(text);
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }

        private static Material CreateMaterial(Color color)
        {
            var material = new Material(FindDefaultShader());
            material.color = color;
            return material;
        }

        private static Shader FindDefaultShader()
        {
            return Shader.Find("Standard") ??
                   Shader.Find("Universal Render Pipeline/Lit") ??
                   Shader.Find("Sprites/Default");
        }

        private static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return new PoseValue(a.position + a.rotation * b.position, a.rotation * b.rotation);
        }

        private static PoseValue Inverse(PoseValue pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new PoseValue(inverseRotation * -pose.position, inverseRotation);
        }

        private PoseValue RightTcpToDetectedMarkerPose()
        {
            return new PoseValue(
                m_robotProfile.right_tcp_to_detected_marker_position_meters,
                m_robotProfile.RightTcpToDetectedMarkerRotation());
        }

        private PoseValue DetectedMarkerToRightTcpPose()
        {
            var tcpLocalYFlip = new PoseValue(Vector3.zero, Quaternion.Euler(0f, 180f, 0f));
            return Compose(Inverse(RightTcpToDetectedMarkerPose()), tcpLocalYFlip);
        }

        private PoseValue DetectedMarkerToLeftTcpPose()
        {
            var leftTcpLocalYFlip = new PoseValue(Vector3.zero, Quaternion.Euler(0f, 180f, 0f));
            return Compose(DetectedMarkerToRightTcpPose(), leftTcpLocalYFlip);
        }

        private static PoseValue AveragePoses(List<PoseValue> poses)
        {
            if (poses == null || poses.Count == 0)
            {
                return new PoseValue(Vector3.zero, Quaternion.identity);
            }

            var position = Vector3.zero;
            var quaternionSum = Vector4.zero;
            var reference = poses[0].rotation;
            foreach (var pose in poses)
            {
                position += pose.position;
                var rotation = pose.rotation;
                if (Quaternion.Dot(reference, rotation) < 0f)
                {
                    rotation = new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w);
                }
                quaternionSum += new Vector4(rotation.x, rotation.y, rotation.z, rotation.w);
            }

            position /= poses.Count;
            quaternionSum /= poses.Count;
            return new PoseValue(position, NormalizeQuaternion(new Quaternion(quaternionSum.x, quaternionSum.y, quaternionSum.z, quaternionSum.w)));
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(rotation.x * rotation.x + rotation.y * rotation.y + rotation.z * rotation.z + rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(rotation.x / length, rotation.y / length, rotation.z / length, rotation.w / length);
        }

        private readonly struct PoseValue
        {
            public static readonly PoseValue Identity = new(Vector3.zero, Quaternion.identity);

            public readonly Vector3 position;
            public readonly Quaternion rotation;

            public PoseValue(Vector3 position, Quaternion rotation)
            {
                this.position = position;
                this.rotation = NormalizeQuaternion(rotation);
            }
        }

        private enum ZmqEePoseReferenceFrame
        {
            RobotBase,
            ArmBase
        }

        [Serializable]
        private class PoseDebugLogFile
        {
            public List<PoseDebugLogEntry> entries = new();
        }

        [Serializable]
        private class PoseDebugLogEntry
        {
            public string source;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public PoseDebugTransform T_VR_TableMarker;
            public PoseDebugTransform T_VR_RobotMarker;
            public PoseDebugTransform T_VR_RobotBase;
        }

        private sealed class RealtimeZmqPublisher : IDisposable
        {
            private PublisherSocket m_socket;

            public bool IsReady { get; private set; }

            public bool TryBind(string bindAddress, out string status)
            {
                try
                {
                    m_socket = new PublisherSocket();
                    m_socket.Options.SendHighWatermark = 4;
                    m_socket.Options.Linger = TimeSpan.Zero;
                    m_socket.Bind(bindAddress);
                    IsReady = true;
                    status = $"PUB {bindAddress}";
                    return true;
                }
                catch (Exception e)
                {
                    Dispose();
                    status = $"NetMQ bind failed: {e.Message}";
                    return false;
                }
            }

            public bool TrySend(byte[] jsonBytes, byte[] imageBytes, out string status)
            {
                if (!IsReady || m_socket == null)
                {
                    status = "NetMQ not ready";
                    return false;
                }

                try
                {
                    var sent = imageBytes == null || imageBytes.Length == 0
                        ? m_socket.TrySendFrame(TimeSpan.Zero, jsonBytes)
                        : m_socket.TrySendMultipartBytes(TimeSpan.Zero, new[] { jsonBytes, imageBytes });
                    if (!sent)
                    {
                        status = "NetMQ send skipped: would block";
                        return false;
                    }

                    status = "ok";
                    return true;
                }
                catch (Exception e)
                {
                    status = $"NetMQ send failed: {e.Message}";
                    return false;
                }
            }

            public void Dispose()
            {
                IsReady = false;
                m_socket?.Close();
                m_socket?.Dispose();
                m_socket = null;
                NetMQConfig.Cleanup(false);
            }
        }

        [Serializable]
        private struct PlacementPoseMetadata
        {
            public bool valid;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PlacementPoseMetadata From(PoseValue value) => new()
            {
                valid = true,
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

            public static PlacementPoseMetadata Invalid() => new()
            {
                valid = false
            };

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private class UmiControllerMarkerCalibrationFile
        {
            public string target_controller;
            public UmiControllerMarkerCalibrationSummary summary;
        }

        [Serializable]
        private class UmiControllerMarkerCalibrationSummary
        {
            public PoseMetadata mean_controller_marker;
        }

        [Serializable]
        private struct PoseDebugTransform
        {
            public float[] se3_row_major;
            public Pose6D six_d_xyz_m_euler_deg;
            public PoseMetadata pose;

            public static PoseDebugTransform From(PoseValue value)
            {
                return new PoseDebugTransform
                {
                    se3_row_major = Se3RowMajor(value),
                    six_d_xyz_m_euler_deg = Pose6D.From(value),
                    pose = PoseMetadata.From(value)
                };
            }
        }

        [Serializable]
        private struct Pose6D
        {
            public float x_m;
            public float y_m;
            public float z_m;
            public float rx_deg;
            public float ry_deg;
            public float rz_deg;

            public static Pose6D From(PoseValue value)
            {
                var euler = value.rotation.eulerAngles;
                return new Pose6D
                {
                    x_m = value.position.x,
                    y_m = value.position.y,
                    z_m = value.position.z,
                    rx_deg = euler.x,
                    ry_deg = euler.y,
                    rz_deg = euler.z
                };
            }
        }

        [Serializable]
        private struct PoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(PoseValue value) => new()
            {
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

            public bool HasRotation()
            {
                return rotation_xyzw.x * rotation_xyzw.x +
                       rotation_xyzw.y * rotation_xyzw.y +
                       rotation_xyzw.z * rotation_xyzw.z +
                       rotation_xyzw.w * rotation_xyzw.w > 1e-8f;
            }

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new() { x = value.x, y = value.y, z = value.z };

            public Vector3 ToVector3() => new(x, y, z);
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };

            public Quaternion ToQuaternion() => new(x, y, z, w);
        }
    }
}
