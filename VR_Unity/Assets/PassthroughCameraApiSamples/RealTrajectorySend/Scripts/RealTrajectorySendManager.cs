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
using System.Threading;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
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
        [SerializeField] private string m_baseCalibrationCaptureDirectoryName = "BaseCalibrationCaptures";
        [SerializeField] private string m_tableMarkerToRobotMarkerSessionFileName = "T_TableMarker_RobotMarker.json";
        [SerializeField] private string m_meanVrTableMarkerSessionFileName = "T_VR_TableMarker.json";
        [SerializeField] private string m_robotQposStreamingRelativePath = "RobotMarkerCalibrationInputs/robot_qpos.json";
        [SerializeField] private string m_robotBaseToRobotMarkerOutputRelativePath = "RobotMarkerCalibrationInputs/robot_base_to_robot_marker.json";
        [SerializeField] private GameObject m_robotPrefab;
        [SerializeField] private Transform m_robotRoot;
        [SerializeField] private string m_robotRootName = "rcv_yor";
        [SerializeField] private string m_robotBaseTransformName = "root";
        [SerializeField] private string m_robotMarkerTransformName = "right_tcp";
        [SerializeField] private string m_leftRobotBaseTransformName = "left_base_link";
        [SerializeField] private string m_rightRobotBaseTransformName = "right_base_link";
        [SerializeField] private bool m_exportRobotBaseToRobotMarker = true;
        [SerializeField] private Vector3 m_robotRootEulerCorrectionDegrees = Vector3.zero;
        [SerializeField] private float m_robotScale = 1f;
        [SerializeField] private bool m_useTeleportRoot = true;
        [SerializeField] private bool m_freezeRobotPhysics = true;
        [SerializeField] private bool m_holdQposWithJointDrives = true;
        [SerializeField] private bool m_disableArticulationSimulationAfterQpos = true;
        [SerializeField] private int m_qposSettleFixedUpdateCount = 8;
        [SerializeField] private float m_qposSettleTimeoutSeconds = 2f;
        [SerializeField] private float m_qposRevoluteToleranceDegrees = 1f;
        [SerializeField] private float m_qposPrismaticToleranceMeters = 0.001f;
        [SerializeField] private float m_holdJointStiffness = 400f;
        [SerializeField] private float m_holdJointDamping = 40f;
        [SerializeField] private float m_holdJointForceLimit = 870f;
        [SerializeField] private bool m_useLiveTableMarkerPlacement;
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(320, 240);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_tableMarkerId = 1;
        [SerializeField] private float m_tableMarkerSizeMeters = 0.08f;
        [SerializeField] private float m_liveDetectionIntervalSeconds = 0.1f;
        [SerializeField] private float m_axisLengthMeters = 0.18f;
        [SerializeField] private float m_poseDebugLogIntervalSeconds = 1f;
        [SerializeField] private string m_poseDebugLogDirectoryName = "RobotPlacementLogs";
        [SerializeField] private string m_poseDebugLogFileName = "robot_placement_pose_debug.json";
        [SerializeField] private string m_tableMarkerToRobotBaseOutputFileName = "T_TableMarker_RobotBase.json";
        [SerializeField] private bool m_enableControllerPlacementAdjustment = true;
        [SerializeField] private float m_rotationAdjustDegreesPerSecond = 2f;
        [SerializeField] private float m_translationAdjustMetersPerSecond = 0.005f;
        [SerializeField] private Vector3 m_statusLocalPosition = new(0f, -0.35f, 1.2f);
        [SerializeField] private string m_umiCalibrationDirectoryName = "UMICalibrationCaptures";
        [SerializeField] private string m_trajectoryDirectoryName = "RobotPlacementTrajectories";
        [SerializeField] private float m_trajectorySampleRateHz = 60f;
        [SerializeField] private float m_recordingStartDelaySeconds = 3f;
        [SerializeField] private float m_recordingTrimTailSeconds = 3f;
        [SerializeField] private bool m_realtimeZmqMode = true;
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private bool m_zmqSendImage = true;
        [SerializeField] private bool m_zmqSendRgb = true;
        [SerializeField] private bool m_zmqImageFlipV = true;
        [SerializeField] private Vector3 m_buttonPanelLocalPosition = new(0f, -0.12f, 1.05f);
        [SerializeField] private float m_buttonHoverActivationSeconds = 2f;
        [SerializeField] private float m_buttonRayMaxDistance = 3f;

        private readonly List<string> m_warnings = new();
        private TextMesh m_statusText;
        private TextMesh m_modeButtonText;
        private TextMesh m_recordButtonText;
        private Transform m_leftController;
        private Transform m_rightController;
        private LineRenderer m_leftHoverRay;
        private LineRenderer m_rightHoverRay;
        private Transform m_robotInstanceRoot;
        private Transform m_head;
        private PoseValue m_tableMarkerToRobotMarker;
        private PoseValue m_robotBaseToRobotMarker;
        private bool m_hasTableMarkerToRobotMarker;
        private bool m_hasRobotBaseToRobotMarker;
        private bool m_robotReady;
        private bool m_hasPlacedRobot;
        private float m_nextLiveDetectionTime;
        private float[] m_tableMarkerCorners;
        private float[] m_tableAxisPoints;
        private float[] m_tableMarkerPose;
        private Color32[] m_fullResolutionPixels;
        private LineRenderer[] m_tableMarkerAxes;
        private LineRenderer[] m_robotMarkerAxes;
        private LineRenderer[] m_robotBaseAxes;
        private LineRenderer[] m_leftRobotBaseAxes;
        private LineRenderer[] m_rightRobotBaseAxes;
        private float m_nextPoseDebugLogTime;
        private string m_poseDebugLogPath;
        private string m_tableMarkerToRobotBaseOutputPath;
        private readonly PoseDebugLogFile m_poseDebugLogFile = new();
        private PoseValue m_currentVrTableMarker;
        private PoseValue m_currentVrRobotMarker;
        private PoseValue m_currentVrRobotBase;
        private bool m_hasCurrentPlacementPose;
        private bool m_savedTableMarkerToRobotBaseOnSessionEnd;
        private Quaternion m_robotBaseRotationAdjustment = Quaternion.identity;
        private Vector3 m_robotBaseTranslationAdjustment;
        private AdjustmentMode m_adjustmentMode = AdjustmentMode.Rotation;
        private AdjustmentAxis m_adjustmentAxis = AdjustmentAxis.X;
        private string m_loadedQposText;
        private string m_loadedQposSource = "none";
        private readonly Dictionary<ArticulationBody, string> m_appliedQposBodies = new();
        private PlacementInteractionMode m_interactionMode = PlacementInteractionMode.RobotBaseAdjustment;
        private readonly Dictionary<Collider, PlacementHoverAction> m_hoverActions = new();
        private PlacementHoverAction m_hoverAction = PlacementHoverAction.None;
        private float m_hoverStartedAt;
        private readonly object m_pngWriteLock = new();
        private readonly Queue<PngWriteJob> m_pngWriteQueue = new();
        private readonly HashSet<string> m_cancelledPngWritePaths = new();
        private Thread m_pngWriterThread;
        private bool m_pngWriterRunning;
        private int m_pendingPngWriteCount;
        private bool m_isRecordingTrajectory;
        private bool m_recordingStartDelayActive;
        private float m_recordingStartDelayUntil;
        private float m_nextTrajectorySampleTime;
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
        private byte[] m_zmqCachedImageBytes;
        private int m_zmqCachedImageWidth;
        private int m_zmqCachedImageHeight;
        private int m_zmqCachedImageChannels;
        private bool m_zmqHasCachedImage;
        private string m_zmqLastError = "";
        private int m_nextRecordingIndex = 1;
        private int m_currentRecordingIndex;
        private int m_currentRecordingStartSampleIndex;
        private int m_lastCompletedRecordingIndex;
        private int m_lastCompletedRecordingSampleCount;
        private float m_lastCompletedRecordingEeHz;
        private float m_lastCompletedRecordingCameraHz;
        private string m_currentRecordingDirectory;
        private string m_trajectorySessionDirectory;
        private string m_trajectoryImageDirectory;
        private string m_trajectorySessionPath;
        private string m_robotBaseTrajectorySessionPath;
        private Transform m_lastLeftTrajectoryRoot;
        private Transform m_lastRightTrajectoryRoot;
        private readonly List<LineRenderer> m_lastTrajectoryLines = new();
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
        private readonly PlacementTrajectoryFile m_trajectoryFile = new();

        private IEnumerator Start()
        {
            if (m_realtimeZmqMode)
            {
                StartRealtimeZmqPublisher();
            }
            else
            {
                StartPngWriter();
            }
            DisableRuntimeRecenter();
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            CreateStatusText();
            if (!m_realtimeZmqMode)
            {
                CreateHoverButtons();
            }
            LoadUmiControllerTcpCalibrations();
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            SetStatus("Loading robot placement inputs...");

            yield return LoadQposText();
            var qpos = ParseQpos(m_loadedQposText);
            if (!TryPrepareRobotRoot(out var rootStatus))
            {
                SetStatus(
                    "Robot placement failed\n" +
                    rootStatus + "\n" +
                    "Import URDF with Unity Robotics URDF Importer and set robot root");
                yield break;
            }

            ConfigureRobotPhysicsForPlacement();
            var appliedJointCount = ApplyQpos(qpos);
            var qposSettled = appliedJointCount == 0;
            if (appliedJointCount > 0)
            {
                yield return WaitForQposSettle(qpos);
                qposSettled = IsQposSettled(qpos, out var settleSummary);
                Debug.Log($"RobotPlacement qpos settle result: settled={qposSettled}, {settleSummary}");
                yield return null;
            }
            if (qposSettled)
            {
                DisableRobotArticulationSimulationAfterQpos();
            }
            ComputeRobotBaseToArmBaseTransforms();
            if (appliedJointCount > 0 && !qposSettled)
            {
                m_warnings.Add("qpos did not settle before timeout; articulation simulation left enabled");
                Debug.LogWarning("RobotPlacement qpos did not settle before timeout; leaving ArticulationBody simulation enabled so joint drives can continue toward qpos.");
            }

            if (qposSettled)
            {
                ExportRobotBaseToRobotMarker();
            }
            m_hasTableMarkerToRobotMarker = TryLoadTableMarkerToRobotMarker(out m_tableMarkerToRobotMarker, out _);
            m_robotReady = true;

            if (TryLoadPlacementPose(out var vrTableMarker, out var vrRobotMarker, out var vrRobotBase, out _))
            {
                m_hasPlacedRobot = true;
                LogRobotRenderers();
                SetCurrentPlacementPose(vrTableMarker, vrRobotMarker, vrRobotBase, "saved", true, true);
                yield break;
            }

            if (m_useLiveTableMarkerPlacement && m_hasTableMarkerToRobotMarker && m_hasRobotBaseToRobotMarker)
            {
                InitializeLiveTableMarkerPlacement();
                SetRobotVisible(false);
                SetStatus("Waiting for live table marker\n" + BuildUsageStatus());
                yield break;
            }

            SetStatus("Placement unavailable\n" + BuildUsageStatus());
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

                controllerToTcp = calibration.summary.mean_controller_marker.ToPoseValue();
                path = bestPath;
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
            UpdateLiveTableMarkerPlacement();
            if (m_realtimeZmqMode)
            {
                UpdateRealtimeZmqPublishing();
                return;
            }

            UpdateHoverButtons();
            UpdateControllerPlacementAdjustment();
            UpdateTrajectoryRecording();
        }

        private void OnApplicationQuit()
        {
            if (!m_realtimeZmqMode)
            {
                StopTrajectoryRecording(true);
                SaveTableMarkerToRobotBaseOnSessionEnd();
            }

            StopPngWriter();
            StopRealtimeZmqPublisher();
        }

        private void OnDestroy()
        {
            if (!m_realtimeZmqMode)
            {
                StopTrajectoryRecording(true);
                SaveTableMarkerToRobotBaseOnSessionEnd();
            }

            StopPngWriter();
            StopRealtimeZmqPublisher();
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
                var existing = GameObject.Find(m_robotRootName);
                if (existing != null)
                {
                    m_robotInstanceRoot = existing.transform;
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

        private int ApplyQpos(Dictionary<string, float> qpos)
        {
            if (m_robotInstanceRoot == null || qpos.Count == 0)
            {
                return 0;
            }

            m_appliedQposBodies.Clear();
            var qposNames = new HashSet<string>(qpos.Keys);
            var appliedNames = new HashSet<string>();
            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);

            foreach (var body in articulationBodies)
            {
                if (!TryResolveJointName(body, qposNames, out var jointName))
                {
                    continue;
                }

                var drive = body.xDrive;
                if (body.jointType == ArticulationJointType.RevoluteJoint)
                {
                    var radians = qpos[jointName];
                    SetJointState(body, radians);
                    drive.target = radians * Mathf.Rad2Deg;
                }
                else if (body.jointType == ArticulationJointType.PrismaticJoint)
                {
                    var meters = qpos[jointName];
                    SetJointState(body, meters);
                    drive.target = meters;
                }
                else
                {
                    continue;
                }

                if (m_holdQposWithJointDrives)
                {
                    drive.stiffness = m_holdJointStiffness;
                    drive.damping = m_holdJointDamping;
                    drive.forceLimit = m_holdJointForceLimit;
                }

                body.xDrive = drive;
                m_appliedQposBodies[body] = jointName;
                appliedNames.Add(jointName);
                Debug.Log(
                    $"RobotPlacement applied qpos joint={jointName}, body={GetHierarchyPath(body.transform)}, " +
                    $"value={qpos[jointName].ToString(CultureInfo.InvariantCulture)}, target={drive.target.ToString(CultureInfo.InvariantCulture)}");
            }

            foreach (var missingName in qposNames.Where(name => !appliedNames.Contains(name)).OrderBy(name => name))
            {
                m_warnings.Add($"qpos joint not found in imported robot: {missingName}");
                Debug.LogWarning($"RobotPlacement qpos joint not found in imported robot: {missingName}");
            }

            Physics.SyncTransforms();
            Debug.Log($"RobotPlacement applied qpos to {appliedNames.Count}/{qpos.Count} joints");
            return appliedNames.Count;
        }

        private IEnumerator WaitForQposSettle(Dictionary<string, float> qpos)
        {
            var settleCount = Mathf.Max(1, m_qposSettleFixedUpdateCount);
            for (var i = 0; i < settleCount; i++)
            {
                yield return new WaitForFixedUpdate();
            }

            var deadline = Time.realtimeSinceStartup + Mathf.Max(0f, m_qposSettleTimeoutSeconds);
            while (!IsQposSettled(qpos, out _) && Time.realtimeSinceStartup < deadline)
            {
                yield return new WaitForFixedUpdate();
            }
        }

        private bool IsQposSettled(Dictionary<string, float> qpos, out string summary)
        {
            var maxError = 0f;
            string maxErrorJoint = null;
            var checkedCount = 0;

            foreach (var pair in m_appliedQposBodies)
            {
                var body = pair.Key;
                var jointName = pair.Value;
                if (body == null || !qpos.TryGetValue(jointName, out var target))
                {
                    continue;
                }

                var actual = GetJointPosition(body);
                var error = Mathf.Abs(actual - target);
                var tolerance = body.jointType == ArticulationJointType.RevoluteJoint
                    ? Mathf.Max(0.01f, m_qposRevoluteToleranceDegrees) * Mathf.Deg2Rad
                    : Mathf.Max(0.00001f, m_qposPrismaticToleranceMeters);

                checkedCount++;
                if (error > maxError)
                {
                    maxError = error;
                    maxErrorJoint = jointName;
                }

                if (error > tolerance)
                {
                    summary =
                        $"checked={checkedCount}, maxErrorJoint={jointName}, " +
                        $"target={target.ToString(CultureInfo.InvariantCulture)}, " +
                        $"actual={actual.ToString(CultureInfo.InvariantCulture)}, " +
                        $"error={error.ToString(CultureInfo.InvariantCulture)}, " +
                        $"tolerance={tolerance.ToString(CultureInfo.InvariantCulture)}";
                    return false;
                }
            }

            summary =
                $"checked={checkedCount}, maxErrorJoint={maxErrorJoint ?? "<none>"}, " +
                $"maxError={maxError.ToString(CultureInfo.InvariantCulture)}";
            return checkedCount == m_appliedQposBodies.Count;
        }

        private static float GetJointPosition(ArticulationBody body)
        {
            var jointPosition = body.jointPosition;
            return jointPosition.dofCount > 0 ? jointPosition[0] : 0f;
        }

        private static void SetJointState(ArticulationBody body, float value)
        {
            body.jointPosition = new ArticulationReducedSpace(value, 0f, 0f);
            body.jointVelocity = new ArticulationReducedSpace(0f, 0f, 0f);
        }

        private string ExportRobotBaseToRobotMarker()
        {
            if (m_robotInstanceRoot == null)
            {
                return "robot marker export: no root";
            }

            var robotBase = ResolveRobotBaseTransform();
            var robotMarker = FindChildByName(m_robotInstanceRoot, m_robotMarkerTransformName);
            if (robotMarker == null)
            {
                var warning = $"robot marker transform not found: {m_robotMarkerTransformName}";
                m_warnings.Add(warning);
                Debug.LogWarning($"RobotPlacement {warning}");
                return "robot marker export: missing";
            }

            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var rightTcpPose = new PoseValue(robotMarker.position, robotMarker.rotation);
            var robotBaseToRightTcp = Compose(Inverse(basePose), rightTcpPose);
            var robotBaseToRobotMarker = Compose(robotBaseToRightTcp, RightTcpToDetectedMarkerPose());
            m_robotBaseToRobotMarker = robotBaseToRobotMarker;
            m_hasRobotBaseToRobotMarker = true;
            if (!m_exportRobotBaseToRobotMarker)
            {
                return $"robot marker: {m_robotMarkerTransformName} (export disabled)";
            }

            var path = Path.Combine(Application.persistentDataPath, m_robotBaseToRobotMarkerOutputRelativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllText(path, JsonUtility.ToJson(PoseMetadata.From(robotBaseToRightTcp), true));

            Debug.Log(
                $"RobotPlacement exported RobotBase_to_RightTCP from '{m_robotMarkerTransformName}' to {path}; " +
                $"using RobotBase_to_RobotMarker = RobotBase_to_RightTCP * RightTCP_to_DetectedMarker RotY(-90deg). " +
                $"robotBase='{robotBase.name}', position={robotBaseToRobotMarker.position}, " +
                $"rotation={robotBaseToRobotMarker.rotation.eulerAngles}");
            return $"robot marker: {m_robotMarkerTransformName}";
        }

        private void InitializeLiveTableMarkerPlacement()
        {
            m_tableMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_tableAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_tableMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            Debug.Log("RobotPlacement live table marker placement enabled.");
        }

        private void UpdateLiveTableMarkerPlacement()
        {
            if (!m_useLiveTableMarkerPlacement ||
                !m_robotReady ||
                !m_hasTableMarkerToRobotMarker ||
                !m_hasRobotBaseToRobotMarker ||
                m_cameraAccess == null ||
                Time.unscaledTime < m_nextLiveDetectionTime)
            {
                return;
            }

            m_nextLiveDetectionTime = Time.unscaledTime + Mathf.Max(0.02f, m_liveDetectionIntervalSeconds);
            if (!IsCameraReady(m_cameraAccess))
            {
                return;
            }

            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = CopyPixels(m_cameraAccess.GetColors(), pixelCount, ref m_fullResolutionPixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(m_cameraAccess, resolution);
            if (!ArucoNative.TryDetectMarkerPose(
                    pixels,
                    resolution.x,
                    resolution.y,
                    m_arucoDictionary,
                    m_tableMarkerId,
                    m_tableMarkerSizeMeters,
                    cameraMatrix.fx,
                    cameraMatrix.fy,
                    cameraMatrix.cx,
                    cameraMatrix.cy,
                    m_axisLengthMeters,
                    m_tableMarkerCorners,
                    m_tableAxisPoints,
                    m_tableMarkerPose))
            {
                return;
            }

            var cameraPose = m_cameraAccess.GetCameraPose();
            var vrTableMarker = Compose(
                new PoseValue(cameraPose.position, cameraPose.rotation),
                new PoseValue(
                    new Vector3(m_tableMarkerPose[3], m_tableMarkerPose[4], m_tableMarkerPose[5]),
                    RotationFromRvec(m_tableMarkerPose[0], m_tableMarkerPose[1], m_tableMarkerPose[2])));
            var vrRobotMarker = Compose(vrTableMarker, m_tableMarkerToRobotMarker);
            var vrRobotBase = Compose(vrRobotMarker, Inverse(m_robotBaseToRobotMarker));

            SetCurrentPlacementPose(vrTableMarker, vrRobotMarker, vrRobotBase, "live", false, false);
            if (!m_hasPlacedRobot)
            {
                m_hasPlacedRobot = true;
            }
        }

        private void UpdateControllerPlacementAdjustment()
        {
            if (!m_enableControllerPlacementAdjustment ||
                !m_hasCurrentPlacementPose ||
                m_interactionMode != PlacementInteractionMode.RobotBaseAdjustment)
            {
                return;
            }

            if (OVRInput.Get(OVRInput.RawButton.A) && OVRInput.Get(OVRInput.RawButton.B))
            {
                m_robotBaseRotationAdjustment = Quaternion.identity;
                m_robotBaseTranslationAdjustment = Vector3.zero;
                ApplyCurrentPlacementPose("controller_reset", false, true);
                return;
            }

            if (OVRInput.GetDown(OVRInput.RawButton.Y))
            {
                m_adjustmentMode = m_adjustmentMode == AdjustmentMode.Rotation
                    ? AdjustmentMode.Translation
                    : AdjustmentMode.Rotation;
                ApplyCurrentPlacementPose("controller_mode", false, true);
                return;
            }

            if (OVRInput.GetDown(OVRInput.RawButton.X))
            {
                m_adjustmentAxis = NextAxis(m_adjustmentAxis);
                ApplyCurrentPlacementPose("controller_axis", false, true);
                return;
            }

            var direction = 0f;
            if (OVRInput.Get(OVRInput.RawButton.A))
            {
                direction += 1f;
            }
            if (OVRInput.Get(OVRInput.RawButton.B))
            {
                direction -= 1f;
            }
            if (Mathf.Approximately(direction, 0f))
            {
                return;
            }

            ApplyButtonAdjustment(direction);
            ApplyCurrentPlacementPose("controller", false, false);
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
            var adjustedVrRobotBase = ApplyRuntimeRotationAdjustment(m_currentVrRobotBase);
            PlaceRobotRoot(adjustedVrRobotBase, logPlacement);
            CreateTableMarkerAxes(m_currentVrTableMarker);
            CreateRobotMarkerAxes(m_currentVrRobotMarker);
            CreateRobotBaseAxes(adjustedVrRobotBase);
            CreateArmRobotBaseAxes(adjustedVrRobotBase);
            UpdateLastTrajectoryVisualizationPose(adjustedVrRobotBase);
            LogPlacementPose(logSource, m_currentVrTableMarker, m_currentVrRobotMarker, adjustedVrRobotBase, forcePoseLog);
            SetStatus(BuildUsageStatus(), false);
        }

        private void SaveTableMarkerToRobotBaseOnSessionEnd()
        {
            if (m_savedTableMarkerToRobotBaseOnSessionEnd || !m_hasCurrentPlacementPose)
            {
                return;
            }

            m_savedTableMarkerToRobotBaseOnSessionEnd = true;
            var adjustedVrRobotBase = ApplyRuntimeRotationAdjustment(m_currentVrRobotBase);
            WriteTableMarkerToRobotBaseOutput(m_currentVrTableMarker, adjustedVrRobotBase);
            Debug.Log($"RobotPlacement saved session-end T_TableMarker_RobotBase to {m_tableMarkerToRobotBaseOutputPath}");
        }

        private PoseValue ApplyRuntimeRotationAdjustment(PoseValue vrRobotBase)
        {
            var rotation = vrRobotBase.rotation * m_robotBaseRotationAdjustment;
            return new PoseValue(vrRobotBase.position + m_robotBaseTranslationAdjustment, rotation);
        }

        private void ApplyButtonAdjustment(float direction)
        {
            if (m_adjustmentMode == AdjustmentMode.Rotation)
            {
                var degrees = direction * m_rotationAdjustDegreesPerSecond * Time.unscaledDeltaTime;
                m_robotBaseRotationAdjustment = NormalizeQuaternion(m_robotBaseRotationAdjustment * Quaternion.AngleAxis(degrees, AxisVector(m_adjustmentAxis)));
                return;
            }

            var meters = direction * m_translationAdjustMetersPerSecond * Time.unscaledDeltaTime;
            var adjustedRotation = m_currentVrRobotBase.rotation * m_robotBaseRotationAdjustment;
            m_robotBaseTranslationAdjustment += adjustedRotation * AxisVector(m_adjustmentAxis) * meters;
        }

        private static AdjustmentAxis NextAxis(AdjustmentAxis axis)
        {
            return axis switch
            {
                AdjustmentAxis.X => AdjustmentAxis.Y,
                AdjustmentAxis.Y => AdjustmentAxis.Z,
                _ => AdjustmentAxis.X
            };
        }

        private static Vector3 AxisVector(AdjustmentAxis axis)
        {
            return axis switch
            {
                AdjustmentAxis.X => Vector3.right,
                AdjustmentAxis.Y => Vector3.up,
                _ => Vector3.forward
            };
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

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount, ref Color32[] destination)
        {
            if (destination == null || destination.Length != pixelCount)
            {
                destination = new Color32[pixelCount];
            }

            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var i = 0; i < copyCount; i++)
            {
                destination[i] = source[i];
            }

            return destination;
        }

        private void StartPngWriter()
        {
            if (m_pngWriterThread != null)
            {
                return;
            }

            m_pngWriterRunning = true;
            m_pngWriterThread = new Thread(PngWriterLoop)
            {
                IsBackground = true,
                Name = "RobotPlacementPngWriter"
            };
            m_pngWriterThread.Start();
        }

        private void StopPngWriter()
        {
            Thread writerThread;
            lock (m_pngWriteLock)
            {
                m_pngWriterRunning = false;
                Monitor.PulseAll(m_pngWriteLock);
                writerThread = m_pngWriterThread;
                m_pngWriterThread = null;
            }

            if (writerThread != null && writerThread.IsAlive)
            {
                writerThread.Join();
            }
        }

        private void QueuePngWrite(string path, NativeArray<Color32> pixels, int pixelCount, int width, int height)
        {
            var rgba = CopyRgbaBytes(pixels, pixelCount);
            lock (m_pngWriteLock)
            {
                m_cancelledPngWritePaths.Remove(path);
                m_pngWriteQueue.Enqueue(new PngWriteJob(path, rgba, width, height));
                m_pendingPngWriteCount = m_pngWriteQueue.Count;
                Monitor.PulseAll(m_pngWriteLock);
            }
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

        private void PngWriterLoop()
        {
            while (true)
            {
                PngWriteJob job;
                lock (m_pngWriteLock)
                {
                    while (m_pngWriterRunning && m_pngWriteQueue.Count == 0)
                    {
                        Monitor.Wait(m_pngWriteLock);
                    }

                    if (!m_pngWriterRunning && m_pngWriteQueue.Count == 0)
                    {
                        m_pendingPngWriteCount = 0;
                        return;
                    }

                    job = m_pngWriteQueue.Dequeue();
                    m_pendingPngWriteCount = m_pngWriteQueue.Count;
                    if (m_cancelledPngWritePaths.Remove(job.path))
                    {
                        continue;
                    }
                }

                try
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(job.path));
                    File.WriteAllBytes(job.path, EncodePngRgba(job.rgba, job.width, job.height));
                    lock (m_pngWriteLock)
                    {
                        if (!m_cancelledPngWritePaths.Remove(job.path))
                        {
                            continue;
                        }
                    }

                    if (File.Exists(job.path))
                    {
                        File.Delete(job.path);
                    }
                }
                catch (Exception e)
                {
                    Debug.LogError($"Failed to write RobotPlacement trajectory PNG {job.path}: {e}");
                }
            }
        }

        private static byte[] EncodePngRgba(byte[] rgba, int width, int height)
        {
            using var output = new MemoryStream();
            WritePngSignature(output);
            WritePngChunk(output, "IHDR", BuildIhdr(width, height));

            using (var raw = new MemoryStream())
            {
                var stride = width * 4;
                for (var y = 0; y < height; y++)
                {
                    raw.WriteByte(0);
                    raw.Write(rgba, y * stride, stride);
                }

                WritePngChunk(output, "IDAT", BuildStoredZlibData(raw.ToArray()));
            }

            WritePngChunk(output, "IEND", Array.Empty<byte>());
            return output.ToArray();
        }

        private static byte[] BuildStoredZlibData(byte[] data)
        {
            using var output = new MemoryStream();
            output.WriteByte(0x78);
            output.WriteByte(0x01);

            var offset = 0;
            while (offset < data.Length)
            {
                var blockLength = Math.Min(65535, data.Length - offset);
                var finalBlock = offset + blockLength >= data.Length;
                output.WriteByte(finalBlock ? (byte)0x01 : (byte)0x00);
                output.WriteByte((byte)(blockLength & 0xff));
                output.WriteByte((byte)((blockLength >> 8) & 0xff));
                var nlen = (ushort)~blockLength;
                output.WriteByte((byte)(nlen & 0xff));
                output.WriteByte((byte)((nlen >> 8) & 0xff));
                output.Write(data, offset, blockLength);
                offset += blockLength;
            }

            WriteBigEndian(output, unchecked((int)Adler32(data)));
            return output.ToArray();
        }

        private static byte[] BuildIhdr(int width, int height)
        {
            var data = new byte[13];
            WriteBigEndian(data, 0, width);
            WriteBigEndian(data, 4, height);
            data[8] = 8;
            data[9] = 6;
            data[10] = 0;
            data[11] = 0;
            data[12] = 0;
            return data;
        }

        private static void WritePngSignature(Stream stream)
        {
            stream.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }, 0, 8);
        }

        private static void WritePngChunk(Stream stream, string type, byte[] data)
        {
            var typeBytes = new[] { (byte)type[0], (byte)type[1], (byte)type[2], (byte)type[3] };
            WriteBigEndian(stream, data.Length);
            stream.Write(typeBytes, 0, typeBytes.Length);
            stream.Write(data, 0, data.Length);
            WriteBigEndian(stream, unchecked((int)Crc32(typeBytes, data)));
        }

        private static void WriteBigEndian(Stream stream, int value)
        {
            stream.WriteByte((byte)((value >> 24) & 0xff));
            stream.WriteByte((byte)((value >> 16) & 0xff));
            stream.WriteByte((byte)((value >> 8) & 0xff));
            stream.WriteByte((byte)(value & 0xff));
        }

        private static void WriteBigEndian(byte[] data, int offset, int value)
        {
            data[offset] = (byte)((value >> 24) & 0xff);
            data[offset + 1] = (byte)((value >> 16) & 0xff);
            data[offset + 2] = (byte)((value >> 8) & 0xff);
            data[offset + 3] = (byte)(value & 0xff);
        }

        private static uint Crc32(byte[] typeBytes, byte[] data)
        {
            var crc = 0xffffffffu;
            for (var i = 0; i < typeBytes.Length; i++)
            {
                crc = UpdateCrc32(crc, typeBytes[i]);
            }

            for (var i = 0; i < data.Length; i++)
            {
                crc = UpdateCrc32(crc, data[i]);
            }

            return crc ^ 0xffffffffu;
        }

        private static uint Adler32(byte[] data)
        {
            const uint mod = 65521;
            var a = 1u;
            var b = 0u;
            for (var i = 0; i < data.Length; i++)
            {
                a = (a + data[i]) % mod;
                b = (b + a) % mod;
            }

            return (b << 16) | a;
        }

        private static uint UpdateCrc32(uint crc, byte value)
        {
            crc ^= value;
            for (var i = 0; i < 8; i++)
            {
                crc = (crc & 1) != 0 ? 0xedb88320u ^ (crc >> 1) : crc >> 1;
            }

            return crc;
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

        private CameraMatrix CameraMatrixFromIntrinsics(PassthroughCameraAccess cameraAccess, Vector2Int resolution)
        {
            var intrinsics = cameraAccess.Intrinsics;
            var width = Mathf.Max(1f, resolution.x);
            var height = Mathf.Max(1f, resolution.y);
            var sensorWidth = Mathf.Max(1f, intrinsics.SensorResolution.x);
            var sensorHeight = Mathf.Max(1f, intrinsics.SensorResolution.y);
            var scaleX = width / sensorWidth;
            var scaleY = height / sensorHeight;
            var cropScale = Mathf.Max(scaleX, scaleY);
            var scaledSensorWidth = sensorWidth * cropScale;
            var scaledSensorHeight = sensorHeight * cropScale;
            var cropX = (scaledSensorWidth - width) * 0.5f;
            var cropY = (scaledSensorHeight - height) * 0.5f;
            return new CameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                intrinsics.PrincipalPoint.y * cropScale - cropY);
        }

        private static Quaternion RotationFromRvec(float rx, float ry, float rz)
        {
            var rotationVector = new Vector3(rx, ry, rz);
            var angle = rotationVector.magnitude;
            if (angle < 1e-6f)
            {
                return Quaternion.identity;
            }

            return Quaternion.AngleAxis(angle * Mathf.Rad2Deg, rotationVector / angle);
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

            if (!TryLoadLatestBaseCalibrationMeanTable(out vrTableMarker, out var basePath))
            {
                return false;
            }

            if (TryLoadSavedTableMarkerToRobotBase(out var savedTableMarkerToRobotBase, out var savedRobotBasePath))
            {
                vrRobotBase = Compose(vrTableMarker, savedTableMarkerToRobotBase);
                if (TryLoadTableMarkerToRobotMarker(out var savedTableMarkerToRobotMarker, out _))
                {
                    vrRobotMarker = Compose(vrTableMarker, savedTableMarkerToRobotMarker);
                }
                else if (m_hasRobotBaseToRobotMarker)
                {
                    vrRobotMarker = Compose(vrRobotBase, m_robotBaseToRobotMarker);
                }
                else
                {
                    vrRobotMarker = vrRobotBase;
                }

                source =
                    $"base: {Path.GetFileName(Path.GetDirectoryName(basePath))}\n" +
                    $"robot-base override: {Path.GetFileName(savedRobotBasePath)}";
                Debug.Log(
                    $"RobotPlacement loaded saved T_TableMarker_RobotBase override. " +
                    $"baseSession={basePath}, savedRobotBase={savedRobotBasePath}");
                return true;
            }

            if (!TryLoadTableMarkerToRobotMarker(out var tableMarkerToRobotMarker, out var tableMarkerToRobotMarkerPath))
            {
                return false;
            }

            if (!m_hasRobotBaseToRobotMarker)
            {
                return false;
            }

            vrRobotMarker = Compose(vrTableMarker, tableMarkerToRobotMarker);
            vrRobotBase = Compose(vrRobotMarker, Inverse(m_robotBaseToRobotMarker));
            source =
                $"base: {Path.GetFileName(Path.GetDirectoryName(basePath))}\n" +
                $"table-marker: {Path.GetFileName(tableMarkerToRobotMarkerPath)}";
            Debug.Log(
                $"RobotPlacement computed T_VR_RobotBase = T_VR_TableMarker * T_TableMarker_RobotMarker * inverse(T_RobotBase_RobotMarker). " +
                $"baseSession={basePath}, tableMarkerToRobotMarker={tableMarkerToRobotMarkerPath}");
            return true;
        }

        private bool TryLoadSavedTableMarkerToRobotBase(out PoseValue tableMarkerToRobotBase, out string path)
        {
            var directory = Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
            path = Path.Combine(directory, m_tableMarkerToRobotBaseOutputFileName);
            return TryLoadPoseFile(path, out tableMarkerToRobotBase);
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

        private bool TryLoadLatestBaseCalibrationMeanTable(out PoseValue vrTable, out string path)
        {
            vrTable = new PoseValue(Vector3.zero, Quaternion.identity);
            var sessionDir = FindLatestSessionDirectory(m_baseCalibrationCaptureDirectoryName);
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

        private void CreateRobotMarkerAxes(PoseValue vrRobotMarker)
        {
            m_robotMarkerAxes ??= new[]
            {
                CreateAxis("RobotMarker +X", Color.red),
                CreateAxis("RobotMarker +Y", Color.green),
                CreateAxis("RobotMarker +Z", Color.blue)
            };

            SetAxis(m_robotMarkerAxes[0], vrRobotMarker.position, vrRobotMarker.position + vrRobotMarker.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(m_robotMarkerAxes[1], vrRobotMarker.position, vrRobotMarker.position + vrRobotMarker.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(m_robotMarkerAxes[2], vrRobotMarker.position, vrRobotMarker.position + vrRobotMarker.rotation * Vector3.forward * m_axisLengthMeters);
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
            if (m_realtimeZmqMode)
            {
                return BuildRealtimeZmqStatus();
            }

            var mode = m_interactionMode == PlacementInteractionMode.RobotBaseAdjustment ? "RobotBase Adjust" : "Trajectory";
            var recording = m_recordingStartDelayActive
                ? $"STARTING {Mathf.Max(0f, m_recordingStartDelayUntil - Time.unscaledTime):F1}s"
                : m_isRecordingTrajectory ? "REC" : "idle";
            var sampleCount = m_trajectoryFile.samples?.Count ?? 0;
            var recordingCount = m_trajectoryFile.recordings?.Count ?? 0;
            var currentRecording = m_currentRecordingIndex > 0 ? $"#{m_currentRecordingIndex:D3}" : "none";
            var pendingPngWrites = m_pendingPngWriteCount;
            var lastRecordingStats = m_lastCompletedRecordingIndex > 0
                ? $"\nlast #{m_lastCompletedRecordingIndex:D3}: ee {m_lastCompletedRecordingEeHz:F1} Hz, camera {m_lastCompletedRecordingCameraHz:F1} Hz, samples {m_lastCompletedRecordingSampleCount}"
                : "";
            var outputStatus = m_realtimeZmqMode
                ? $"ZMQ: {m_zmqStatus}, seq {m_zmqSequence}"
                : $"png queue: {pendingPngWrites}";
            return
                $"Mode: {mode}   Record: {recording}\n" +
                $"Hover {m_buttonHoverActivationSeconds:F1}s: left button = mode, right button = record/stop\n" +
                $"Adjust mode: Y rot/trans, X axis, A/B +/- ({m_adjustmentMode} {m_adjustmentAxis})\n" +
                $"TCP calibration L/R: {(m_hasLeftControllerToTcp ? "ok" : "missing")}/{(m_hasRightControllerToTcp ? "ok" : "missing")}\n" +
                $"Record delay/trim: {m_recordingStartDelaySeconds:F1}s/{m_recordingTrimTailSeconds:F1}s\n" +
                "RobotBase override: save on scene exit, load on next start\n" +
                $"trajectory records: {recordingCount}, current: {currentRecording}, samples: {sampleCount}, {outputStatus}" +
                lastRecordingStats;
        }

        private string BuildRealtimeZmqStatus()
        {
            var ready = m_zmqPublisher != null && m_zmqPublisher.IsReady ? "sending" : "not sending";
            var placement = m_hasCurrentPlacementPose ? "ok" : "missing placement";
            var camera = IsCameraReady(m_cameraAccess) ? "ok" : "waiting";
            var error = string.IsNullOrEmpty(m_zmqLastError) ? "none" : m_zmqLastError;
            var image = m_zmqSendImage ? $"on, camera {camera}" : "off";
            return
                "RealTrajectorySend\n" +
                $"ZMQ: {ready} ({m_zmqStatus})\n" +
                $"seq: {m_zmqSequence}\n" +
                $"image fresh: {m_zmqFreshCameraHz:F1} Hz\n" +
                $"ee pose: {m_zmqEePoseHz:F1} Hz\n" +
                $"payload: {m_zmqPayloadHz:F1} Hz (target {m_zmqPublishRateHz:F1})\n" +
                $"placement/image: {placement}/{image}\n" +
                $"error: {error}";
        }

        private string BuildRotationAxisDifferenceStatus(PoseValue vrTableMarker, PoseValue vrRobotBase)
        {
            return
                $"RobotBase +X <-> TableMarker +Y: {AxisAngleDeg(vrRobotBase.rotation * Vector3.right, vrTableMarker.rotation * Vector3.up):F2} deg\n" +
                $"RobotBase +Y <-> TableMarker +Z: {AxisAngleDeg(vrRobotBase.rotation * Vector3.up, vrTableMarker.rotation * Vector3.forward):F2} deg\n" +
                $"RobotBase +Z <-> TableMarker +X: {AxisAngleDeg(vrRobotBase.rotation * Vector3.forward, vrTableMarker.rotation * Vector3.right):F2} deg\n" +
                $"RobotBase +X <-> VR +X: {AxisAngleDeg(vrRobotBase.rotation * Vector3.right, Vector3.right):F2} deg\n" +
                $"RobotBase +Y <-> VR +Y: {AxisAngleDeg(vrRobotBase.rotation * Vector3.up, Vector3.up):F2} deg\n" +
                $"RobotBase +Z <-> VR +Z: {AxisAngleDeg(vrRobotBase.rotation * Vector3.forward, Vector3.forward):F2} deg\n" +
                $"Adjust: {m_adjustmentMode} {m_adjustmentAxis}";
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

        private void WriteTableMarkerToRobotBaseOutput(PoseValue vrTableMarker, PoseValue vrRobotBase)
        {
            if (string.IsNullOrEmpty(m_tableMarkerToRobotBaseOutputPath))
            {
                var directory = Path.Combine(Application.persistentDataPath, m_poseDebugLogDirectoryName);
                Directory.CreateDirectory(directory);
                m_tableMarkerToRobotBaseOutputPath = Path.Combine(directory, m_tableMarkerToRobotBaseOutputFileName);
            }

            var tableMarkerToRobotBase = Compose(Inverse(vrTableMarker), vrRobotBase);
            File.WriteAllText(m_tableMarkerToRobotBaseOutputPath, JsonUtility.ToJson(PoseMetadata.From(tableMarkerToRobotBase), true));
        }

        private void ToggleTrajectoryRecording()
        {
            if (m_isRecordingTrajectory)
            {
                StopTrajectoryRecording(false);
                return;
            }

            StartTrajectoryRecording();
        }

        private void StartTrajectoryRecording()
        {
            if (!m_realtimeZmqMode)
            {
                EnsureTrajectorySession();
            }
            ClearLastTrajectoryVisualization();
            m_interactionMode = PlacementInteractionMode.TrajectoryRecording;
            m_isRecordingTrajectory = true;
            m_recordingStartDelayActive = true;
            m_recordingStartDelayUntil = Time.unscaledTime + Mathf.Max(0f, m_recordingStartDelaySeconds);
            m_nextTrajectorySampleTime = float.PositiveInfinity;

            m_currentRecordingIndex = m_nextRecordingIndex++;
            m_currentRecordingStartSampleIndex = m_trajectoryFile.samples?.Count ?? 0;
            if (m_realtimeZmqMode)
            {
                UpdateHoverButtonText();
                SetStatus(BuildUsageStatus());
                Debug.Log($"RealTrajectorySend ZMQ publish {m_currentRecordingIndex:D3} armed: {m_zmqBindAddress}");
                return;
            }

            m_currentRecordingDirectory = Path.Combine(m_trajectorySessionDirectory, $"recording_{m_currentRecordingIndex:D3}");
            Directory.CreateDirectory(m_currentRecordingDirectory);
            m_trajectoryImageDirectory = Path.Combine(m_currentRecordingDirectory, "left_camera");
            Directory.CreateDirectory(m_trajectoryImageDirectory);

            m_trajectoryFile.armed_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            m_trajectoryFile.started_utc = "";
            m_trajectoryFile.stopped_utc = "";
            m_trajectoryFile.recording_started_realtime_since_startup = 0f;
            m_trajectoryFile.recording_stopped_realtime_since_startup = 0f;
            m_trajectoryFile.saved_camera_image_folder = RelativeTrajectoryPath(m_trajectoryImageDirectory);
            UpdateHoverButtonText();
            SetStatus(BuildUsageStatus());
            Debug.Log($"RobotPlacement trajectory recording {m_currentRecordingIndex:D3} armed: {m_currentRecordingDirectory}");
        }

        private void EnsureTrajectorySession()
        {
            if (!string.IsNullOrEmpty(m_trajectorySessionDirectory))
            {
                return;
            }

            var sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            var directory = Path.Combine(Application.persistentDataPath, m_trajectoryDirectoryName, sessionId);
            Directory.CreateDirectory(directory);
            m_trajectorySessionDirectory = directory;
            m_trajectorySessionPath = Path.Combine(directory, "trajectory.json");
            m_robotBaseTrajectorySessionPath = Path.Combine(directory, "trajectory_robot_base.json");

            m_trajectoryFile.session_id = sessionId;
            m_trajectoryFile.armed_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            m_trajectoryFile.started_utc = "";
            m_trajectoryFile.stopped_utc = "";
            m_trajectoryFile.recording_start_delay_seconds = Mathf.Max(0f, m_recordingStartDelaySeconds);
            m_trajectoryFile.trim_tail_seconds = Mathf.Max(0f, m_recordingTrimTailSeconds);
            m_trajectoryFile.recording_started_realtime_since_startup = 0f;
            m_trajectoryFile.recording_stopped_realtime_since_startup = 0f;
            m_trajectoryFile.saved_camera = "left";
            m_trajectoryFile.saved_camera_image_folder = "left_camera";
            m_trajectoryFile.sample_rate_hz = m_trajectorySampleRateHz;
            m_trajectoryFile.pose_meaning = "left_tcp/right_tcp are T_TableMarker_TCP. left_tcp_vr/right_tcp_vr are T_VR_TCP. left_camera_image has a separate camera timestamp. ee_timestamp is the controller/TCP sample timestamp.";
            m_trajectoryFile.left_controller_tcp_calibration_json = m_leftControllerToTcpPath;
            m_trajectoryFile.right_controller_tcp_calibration_json = m_rightControllerToTcpPath;
            m_trajectoryFile.left_controller_tcp_calibration_loaded = m_hasLeftControllerToTcp;
            m_trajectoryFile.right_controller_tcp_calibration_loaded = m_hasRightControllerToTcp;
            m_trajectoryFile.robot_base_to_left_robot_base_source = m_robotBaseToLeftRobotBaseSource;
            m_trajectoryFile.robot_base_to_right_robot_base_source = m_robotBaseToRightRobotBaseSource;
            m_trajectoryFile.trimmed_sample_count = 0;
            m_trajectoryFile.sample_count = 0;
            m_trajectoryFile.recordings = new List<TrajectoryRecordingMetadata>();
            m_trajectoryFile.samples = new List<PlacementTrajectorySample>();
            Debug.Log($"RobotPlacement trajectory session created: {m_trajectorySessionPath}");
        }

        private void StopTrajectoryRecording(bool silent)
        {
            if (!m_isRecordingTrajectory)
            {
                return;
            }

            m_isRecordingTrajectory = false;
            m_recordingStartDelayActive = false;
            if (m_realtimeZmqMode)
            {
                Debug.Log($"RealTrajectorySend ZMQ publish {m_currentRecordingIndex:D3} stopped: seq={m_zmqSequence}");
                m_currentRecordingIndex = 0;
                m_currentRecordingStartSampleIndex = 0;
                UpdateHoverButtonText();
                if (!silent)
                {
                    SetStatus(BuildUsageStatus());
                }
                return;
            }

            if (m_trajectoryFile.samples != null)
            {
                m_trajectoryFile.stopped_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
                m_trajectoryFile.recording_stopped_realtime_since_startup = Time.realtimeSinceStartup;
                var trimmedCount = TrimTrajectoryTail(m_currentRecordingIndex, m_trajectoryFile.recording_stopped_realtime_since_startup);
                m_trajectoryFile.trimmed_sample_count += trimmedCount;
                m_trajectoryFile.sample_count = m_trajectoryFile.samples.Count;
                var recordingStats = ComputeRecordingStats(m_currentRecordingIndex);
                m_lastCompletedRecordingIndex = m_currentRecordingIndex;
                m_lastCompletedRecordingSampleCount = recordingStats.sampleCount;
                m_lastCompletedRecordingEeHz = recordingStats.eeHz;
                m_lastCompletedRecordingCameraHz = recordingStats.cameraHz;
                m_trajectoryFile.recordings ??= new List<TrajectoryRecordingMetadata>();
                m_trajectoryFile.recordings.Add(new TrajectoryRecordingMetadata
                {
                    recording_index = m_currentRecordingIndex,
                    armed_utc = m_trajectoryFile.armed_utc,
                    started_utc = m_trajectoryFile.started_utc,
                    stopped_utc = m_trajectoryFile.stopped_utc,
                    recording_start_delay_seconds = m_trajectoryFile.recording_start_delay_seconds,
                    trim_tail_seconds = m_trajectoryFile.trim_tail_seconds,
                    recording_started_realtime_since_startup = m_trajectoryFile.recording_started_realtime_since_startup,
                    recording_stopped_realtime_since_startup = m_trajectoryFile.recording_stopped_realtime_since_startup,
                    recording_folder = RelativeTrajectoryPath(m_currentRecordingDirectory),
                    saved_camera_image_folder = RelativeTrajectoryPath(m_trajectoryImageDirectory),
                    start_sample_index = m_currentRecordingStartSampleIndex,
                    saved_sample_count = recordingStats.sampleCount,
                    trimmed_sample_count = trimmedCount,
                    effective_ee_hz = recordingStats.eeHz,
                    effective_camera_image_hz = recordingStats.cameraHz
                });
                var savedPath = m_trajectorySessionPath;
                File.WriteAllText(savedPath, JsonUtility.ToJson(m_trajectoryFile, true));
                WriteRobotBaseTrajectoryFile(savedPath);
                VisualizeLastRecordingTrajectory(m_currentRecordingIndex);
                Debug.Log($"RobotPlacement trajectory recording {m_currentRecordingIndex:D3} saved: {savedPath}");
                m_currentRecordingDirectory = "";
                m_trajectoryImageDirectory = "";
            }

            m_currentRecordingIndex = 0;
            m_currentRecordingStartSampleIndex = 0;
            UpdateHoverButtonText();
            if (!silent)
            {
                SetStatus(BuildUsageStatus());
            }
        }

        private void UpdateTrajectoryRecording()
        {
            if (!m_isRecordingTrajectory)
            {
                return;
            }

            if (m_recordingStartDelayActive)
            {
                if (Time.unscaledTime < m_recordingStartDelayUntil)
                {
                    SetStatus(BuildUsageStatus(), false);
                    return;
                }

                m_recordingStartDelayActive = false;
                m_nextTrajectorySampleTime = 0f;
                m_trajectoryFile.started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
                m_trajectoryFile.recording_started_realtime_since_startup = Time.realtimeSinceStartup;
                Debug.Log(m_realtimeZmqMode
                    ? $"RealTrajectorySend ZMQ publish {m_currentRecordingIndex:D3} active after delay: {m_zmqBindAddress}"
                    : $"RobotPlacement trajectory recording {m_currentRecordingIndex:D3} active after delay: {m_trajectorySessionPath}");
            }

            if (Time.unscaledTime < m_nextTrajectorySampleTime)
            {
                return;
            }

            var interval = 1f / Mathf.Max(1f, m_realtimeZmqMode ? m_zmqPublishRateHz : m_trajectorySampleRateHz);
            m_nextTrajectorySampleTime = Time.unscaledTime + interval;
            if (m_realtimeZmqMode)
            {
                PublishRealtimeZmqFrame();
            }
            else
            {
                AppendTrajectorySample();
            }
            SetStatus(BuildUsageStatus(), false);
        }

        private void AppendTrajectorySample()
        {
            if (m_trajectoryFile.samples == null)
            {
                return;
            }

            var realtime = Time.realtimeSinceStartup;
            var savedUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            var sample = new PlacementTrajectorySample
            {
                sample_index = m_trajectoryFile.samples.Count,
                recording_index = m_currentRecordingIndex,
                unity_time = Time.time,
                realtime_since_startup = realtime,
                saved_utc = savedUtc,
                ee_timestamp = SampleTimestampMetadata.From(Time.time, realtime, savedUtc),
                left_controller = ReadTransformPose(m_leftController),
                right_controller = ReadTransformPose(m_rightController),
                table_marker_robot_base = m_hasCurrentPlacementPose
                    ? PlacementPoseMetadata.From(CurrentTableMarkerToRobotBase())
                    : PlacementPoseMetadata.Invalid()
            };
            sample.left_tcp_vr = ControllerTcpPose(sample.left_controller, m_hasLeftControllerToTcp, m_leftControllerToTcp);
            sample.right_tcp_vr = ControllerTcpPose(sample.right_controller, m_hasRightControllerToTcp, m_rightControllerToTcp);
            sample.left_tcp = TableMarkerPoseFromVrPose(sample.left_tcp_vr);
            sample.right_tcp = TableMarkerPoseFromVrPose(sample.right_tcp_vr);
            sample.left_camera_image = SaveTrajectoryLeftCameraImage(sample.sample_index, sample.unity_time, sample.realtime_since_startup, sample.saved_utc);
            m_trajectoryFile.samples.Add(sample);
        }

        private int TrimTrajectoryTail(int recordingIndex, float stoppedRealtime)
        {
            var cutoffRealtime = stoppedRealtime - Mathf.Max(0f, m_recordingTrimTailSeconds);
            var trimmedCount = 0;
            if (m_trajectoryFile.samples == null)
            {
                return trimmedCount;
            }

            for (var i = m_trajectoryFile.samples.Count - 1; i >= 0; i--)
            {
                var sample = m_trajectoryFile.samples[i];
                if (sample.recording_index != recordingIndex)
                {
                    continue;
                }

                if (sample.realtime_since_startup <= cutoffRealtime)
                {
                    continue;
                }

                DeleteTrajectoryLeftCameraImage(sample.left_camera_image);
                m_trajectoryFile.samples.RemoveAt(i);
                trimmedCount++;
            }

            return trimmedCount;
        }

        private RecordingStats ComputeRecordingStats(int recordingIndex)
        {
            if (m_trajectoryFile.samples == null)
            {
                return RecordingStats.Empty;
            }

            var samples = m_trajectoryFile.samples
                .Where(sample => sample.recording_index == recordingIndex)
                .ToList();
            var sampleCount = samples.Count;
            var eeHz = EffectiveHz(
                sampleCount,
                sampleCount > 0 ? samples[0].realtime_since_startup : 0f,
                sampleCount > 0 ? samples[^1].realtime_since_startup : 0f);

            var cameraSamples = samples
                .Where(sample => sample.left_camera_image != null && sample.left_camera_image.valid)
                .ToList();
            var cameraHz = 0f;
            if (cameraSamples.Count > 1)
            {
                var firstImage = cameraSamples[0].left_camera_image;
                var lastImage = cameraSamples[^1].left_camera_image;
                if (firstImage.has_timestamp_ns_monotonic &&
                    lastImage.has_timestamp_ns_monotonic &&
                    lastImage.timestamp_ns_monotonic > firstImage.timestamp_ns_monotonic)
                {
                    var durationSeconds = (lastImage.timestamp_ns_monotonic - firstImage.timestamp_ns_monotonic) * 1e-9;
                    cameraHz = durationSeconds > 1e-6
                        ? (float)((cameraSamples.Count - 1) / durationSeconds)
                        : 0f;
                }
                else
                {
                    cameraHz = EffectiveHz(
                        cameraSamples.Count,
                        firstImage.realtime_since_startup,
                        lastImage.realtime_since_startup);
                }
            }

            return new RecordingStats(sampleCount, eeHz, cameraHz);
        }

        private static float EffectiveHz(int count, float firstRealtime, float lastRealtime)
        {
            if (count < 2)
            {
                return 0f;
            }

            var durationSeconds = lastRealtime - firstRealtime;
            return durationSeconds > 1e-6f ? (count - 1) / durationSeconds : 0f;
        }

        private CameraImageMetadata SaveTrajectoryLeftCameraImage(int sampleIndex, float sampleUnityTime, float sampleRealtime, string sampleUtc)
        {
            if (!IsCameraReady(m_cameraAccess) || string.IsNullOrEmpty(m_trajectoryImageDirectory))
            {
                return CameraImageMetadata.Invalid(sampleUnityTime, sampleRealtime, sampleUtc);
            }

            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = m_cameraAccess.GetColors();
            var fileName = $"{sampleIndex:D6}.png";
            var imagePath = Path.Combine(m_trajectoryImageDirectory, fileName);
            QueuePngWrite(imagePath, pixels, pixelCount, resolution.x, resolution.y);
            var hasMonotonicTimestamp = TryGetCameraTimestampNsMonotonic(m_cameraAccess, out var timestampNsMonotonic);
            return new CameraImageMetadata
            {
                valid = true,
                camera = "left",
                image_png = RelativeTrajectoryPath(imagePath),
                width = resolution.x,
                height = resolution.y,
                format = "png",
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                saved_utc = sampleUtc,
                camera_timestamp = m_cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                has_timestamp_ns_monotonic = hasMonotonicTimestamp,
                timestamp_ns_monotonic = timestampNsMonotonic,
                timestamp_seconds_monotonic = hasMonotonicTimestamp ? timestampNsMonotonic * 1e-9 : 0.0,
                is_updated_this_frame = m_cameraAccess.IsUpdatedThisFrame
            };
        }

        private void DeleteTrajectoryLeftCameraImage(CameraImageMetadata image)
        {
            if (image == null || string.IsNullOrEmpty(image.image_png) || string.IsNullOrEmpty(m_trajectorySessionDirectory))
            {
                return;
            }

            var path = Path.Combine(m_trajectorySessionDirectory, image.image_png.Replace('/', Path.DirectorySeparatorChar));
            lock (m_pngWriteLock)
            {
                m_cancelledPngWritePaths.Add(path);
                Monitor.PulseAll(m_pngWriteLock);
            }

            if (File.Exists(path))
            {
                File.Delete(path);
            }
        }

        private void StartRealtimeZmqPublisher()
        {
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

            if (m_zmqHasCachedImage && !m_cameraAccess.IsUpdatedThisFrame)
            {
                return;
            }

            if (!TryReadCameraBytesForZmq(out var imageBytes, out var width, out var height, out var channels, out var updatedThisFrame))
            {
                return;
            }

            m_zmqCachedImageBytes = imageBytes;
            m_zmqCachedImageWidth = width;
            m_zmqCachedImageHeight = height;
            m_zmqCachedImageChannels = channels;
            m_zmqHasCachedImage = true;
            if (updatedThisFrame)
            {
                m_zmqWindowFreshCameraFrameCount++;
            }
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

            if (!TryReadArmTcpForZmq(out var leftTcp, out var rightTcp))
            {
                m_zmqLastError = "missing left/right TCP pose";
                return;
            }

            var seq = ++m_zmqSequence;
            var unixSeconds = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
            byte[] imageBytes = null;
            string json;
            if (m_zmqSendImage)
            {
                if (!m_zmqHasCachedImage)
                {
                    m_zmqLastError = "camera not ready";
                    return;
                }

                imageBytes = m_zmqCachedImageBytes;
                json = BuildZmqJson(
                    seq,
                    unixSeconds,
                    m_zmqCachedImageWidth,
                    m_zmqCachedImageHeight,
                    m_zmqCachedImageChannels,
                    leftTcp,
                    rightTcp);
            }
            else
            {
                json = BuildZmqPoseOnlyJson(seq, unixSeconds, leftTcp, rightTcp);
            }

            var jsonBytes = Encoding.UTF8.GetBytes(json);
            m_zmqWindowEePoseCount++;
            if (m_zmqPublisher.TrySend(jsonBytes, imageBytes, out var status))
            {
                m_zmqStatus = status;
                m_zmqLastError = "";
                m_zmqWindowPayloadCount++;
            }
            else
            {
                m_zmqStatus = status;
                m_zmqLastError = status;
            }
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

        private bool TryReadArmTcpForZmq(out PoseValue leftTcpUrdf, out PoseValue rightTcpUrdf)
        {
            leftTcpUrdf = PoseValue.Identity;
            rightTcpUrdf = PoseValue.Identity;
            if (!m_hasCurrentPlacementPose || !m_hasRobotBaseToLeftRobotBase || !m_hasRobotBaseToRightRobotBase)
            {
                return false;
            }

            var leftController = ReadTransformPose(m_leftController);
            var rightController = ReadTransformPose(m_rightController);
            var leftTcpVr = ControllerTcpPose(leftController, m_hasLeftControllerToTcp, m_leftControllerToTcp);
            var rightTcpVr = ControllerTcpPose(rightController, m_hasRightControllerToTcp, m_rightControllerToTcp);
            var leftTcpTable = TableMarkerPoseFromVrPose(leftTcpVr);
            var rightTcpTable = TableMarkerPoseFromVrPose(rightTcpVr);
            var tableMarkerToRobotBase = CurrentTableMarkerToRobotBase();
            var tableMarkerToLeftRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToLeftRobotBase);
            var tableMarkerToRightRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToRightRobotBase);
            var leftTcpUnity = PoseInReferenceFrame(leftTcpTable, tableMarkerToLeftRobotBase, m_hasRobotBaseToLeftRobotBase);
            var rightTcpUnity = PoseInReferenceFrame(rightTcpTable, tableMarkerToRightRobotBase, m_hasRobotBaseToRightRobotBase);
            var leftTcpMetadata = RobotBasePoseToUrdfPose(leftTcpUnity);
            var rightTcpMetadata = RobotBasePoseToUrdfPose(rightTcpUnity);
            if (!leftTcpMetadata.valid || !rightTcpMetadata.valid)
            {
                return false;
            }

            leftTcpUrdf = leftTcpMetadata.ToPoseValue();
            rightTcpUrdf = rightTcpMetadata.ToPoseValue();
            return true;
        }

        private bool TryReadCameraBytesForZmq(out byte[] image, out int width, out int height, out int channels, out bool updatedThisFrame)
        {
            image = null;
            width = 0;
            height = 0;
            channels = 0;
            updatedThisFrame = false;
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
            updatedThisFrame = m_cameraAccess.IsUpdatedThisFrame;
            image = m_zmqSendRgb
                ? CopyRgbBytes(pixels, pixelCount)
                : CopyRgbaBytes(pixels, pixelCount);
            return true;
        }

        private string BuildZmqJson(long seq, double unixSeconds, int width, int height, int channels, PoseValue leftTcpUrdf, PoseValue rightTcpUrdf)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"image\":{{\"h\":{height},\"w\":{width},\"c\":{channels},\"order\":\"{(channels == 3 ? "RGB" : "RGBA")}\",\"flip_v\":{(m_zmqImageFlipV ? "true" : "false")}}}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}" +
                "}";
        }

        private string BuildZmqPoseOnlyJson(long seq, double unixSeconds, PoseValue leftTcpUrdf, PoseValue rightTcpUrdf)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}" +
                "}";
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

        private string RelativeTrajectoryPath(string path)
        {
            if (string.IsNullOrEmpty(m_trajectorySessionDirectory))
            {
                return path;
            }

            var normalizedPath = Path.GetFullPath(path);
            var normalizedRoot = Path.GetFullPath(m_trajectorySessionDirectory).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            return normalizedPath.StartsWith(normalizedRoot, StringComparison.Ordinal)
                ? normalizedPath[(normalizedRoot.Length + 1)..].Replace(Path.DirectorySeparatorChar, '/')
                : normalizedPath;
        }

        private void WriteRobotBaseTrajectoryFile(string markerTrajectoryPath)
        {
            if (string.IsNullOrEmpty(m_robotBaseTrajectorySessionPath) || m_trajectoryFile.samples == null)
            {
                return;
            }

            var robotBaseTrajectory = new RobotBaseTrajectoryFile
            {
                session_id = m_trajectoryFile.session_id,
                armed_utc = m_trajectoryFile.armed_utc,
                started_utc = m_trajectoryFile.started_utc,
                stopped_utc = m_trajectoryFile.stopped_utc,
                recording_start_delay_seconds = m_trajectoryFile.recording_start_delay_seconds,
                trim_tail_seconds = m_trajectoryFile.trim_tail_seconds,
                recording_started_realtime_since_startup = m_trajectoryFile.recording_started_realtime_since_startup,
                recording_stopped_realtime_since_startup = m_trajectoryFile.recording_stopped_realtime_since_startup,
                sample_rate_hz = m_trajectoryFile.sample_rate_hz,
                saved_camera = m_trajectoryFile.saved_camera,
                saved_camera_image_folder = m_trajectoryFile.saved_camera_image_folder,
                marker_trajectory_json = markerTrajectoryPath,
                pose_meaning = "left_tcp is T_LeftRobotBase_LeftTCP in URDF/ROS axes. right_tcp is T_RightRobotBase_RightTCP in URDF/ROS axes. *_table_marker remains Unity/TableMarker axes.",
                left_controller_tcp_calibration_json = m_leftControllerToTcpPath,
                right_controller_tcp_calibration_json = m_rightControllerToTcpPath,
                robot_base_to_left_robot_base_source = m_robotBaseToLeftRobotBaseSource,
                robot_base_to_right_robot_base_source = m_robotBaseToRightRobotBaseSource,
                left_controller_tcp_calibration_loaded = m_hasLeftControllerToTcp,
                right_controller_tcp_calibration_loaded = m_hasRightControllerToTcp,
                robot_base_to_left_robot_base_loaded = m_hasRobotBaseToLeftRobotBase,
                robot_base_to_right_robot_base_loaded = m_hasRobotBaseToRightRobotBase,
                trimmed_sample_count = m_trajectoryFile.trimmed_sample_count,
                sample_count = m_trajectoryFile.samples.Count,
                recordings = m_trajectoryFile.recordings,
                samples = new List<RobotBaseTrajectorySample>()
            };

            foreach (var markerSample in m_trajectoryFile.samples)
            {
                var tableMarkerToRobotBase = markerSample.table_marker_robot_base.valid
                    ? markerSample.table_marker_robot_base.ToPoseValue()
                    : CurrentTableMarkerToRobotBase();
                var tableMarkerToLeftRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToLeftRobotBase);
                var tableMarkerToRightRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToRightRobotBase);
                robotBaseTrajectory.samples.Add(new RobotBaseTrajectorySample
                {
                    sample_index = markerSample.sample_index,
                    recording_index = markerSample.recording_index,
                    unity_time = markerSample.unity_time,
                    realtime_since_startup = markerSample.realtime_since_startup,
                    saved_utc = markerSample.saved_utc,
                    ee_timestamp = markerSample.ee_timestamp,
                    left_camera_image = markerSample.left_camera_image,
                    left_tcp = RobotBasePoseToUrdfPose(PoseInReferenceFrame(markerSample.left_tcp, tableMarkerToLeftRobotBase, m_hasRobotBaseToLeftRobotBase)),
                    right_tcp = RobotBasePoseToUrdfPose(PoseInReferenceFrame(markerSample.right_tcp, tableMarkerToRightRobotBase, m_hasRobotBaseToRightRobotBase)),
                    table_marker_robot_base = markerSample.table_marker_robot_base,
                    left_tcp_table_marker = markerSample.left_tcp,
                    right_tcp_table_marker = markerSample.right_tcp
                });
            }

            File.WriteAllText(m_robotBaseTrajectorySessionPath, JsonUtility.ToJson(robotBaseTrajectory, true));
            Debug.Log($"RobotPlacement robot-base trajectory recording saved: {m_robotBaseTrajectorySessionPath}");
        }

        private void ClearLastTrajectoryVisualization()
        {
            foreach (var line in m_lastTrajectoryLines)
            {
                if (line != null)
                {
                    Destroy(line.gameObject);
                }
            }

            m_lastTrajectoryLines.Clear();
            m_lastLeftTrajectoryRoot = null;
            m_lastRightTrajectoryRoot = null;
        }

        private void VisualizeLastRecordingTrajectory(int recordingIndex)
        {
            ClearLastTrajectoryVisualization();
            if (!m_hasCurrentPlacementPose || m_trajectoryFile.samples == null)
            {
                return;
            }

            var vrRobotBase = ApplyRuntimeRotationAdjustment(m_currentVrRobotBase);
            var vrLeftRobotBase = Compose(vrRobotBase, m_robotBaseToLeftRobotBase);
            var vrRightRobotBase = Compose(vrRobotBase, m_robotBaseToRightRobotBase);
            var leftPointsInLeftBase = new List<Vector3>();
            var rightPointsInRightBase = new List<Vector3>();

            foreach (var sample in m_trajectoryFile.samples)
            {
                if (sample.recording_index != recordingIndex)
                {
                    continue;
                }

                var tableMarkerToRobotBase = sample.table_marker_robot_base.valid
                    ? sample.table_marker_robot_base.ToPoseValue()
                    : CurrentTableMarkerToRobotBase();
                var tableMarkerToLeftRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToLeftRobotBase);
                var tableMarkerToRightRobotBase = Compose(tableMarkerToRobotBase, m_robotBaseToRightRobotBase);
                var leftTcpInLeftBase = PoseInReferenceFrame(sample.left_tcp, tableMarkerToLeftRobotBase, m_hasRobotBaseToLeftRobotBase);
                var rightTcpInRightBase = PoseInReferenceFrame(sample.right_tcp, tableMarkerToRightRobotBase, m_hasRobotBaseToRightRobotBase);

                if (leftTcpInLeftBase.valid)
                {
                    leftPointsInLeftBase.Add(leftTcpInLeftBase.ToPoseValue().position);
                }

                if (rightTcpInRightBase.valid)
                {
                    rightPointsInRightBase.Add(rightTcpInRightBase.ToPoseValue().position);
                }
            }

            m_lastLeftTrajectoryRoot = AddTrajectoryLine(
                $"LastLeftTcpTrajectory_{recordingIndex:D3}",
                leftPointsInLeftBase,
                new Color(0.15f, 0.95f, 1f, 1f),
                vrLeftRobotBase);
            m_lastRightTrajectoryRoot = AddTrajectoryLine(
                $"LastRightTcpTrajectory_{recordingIndex:D3}",
                rightPointsInRightBase,
                new Color(1f, 0.55f, 0.05f, 1f),
                vrRightRobotBase);
        }

        private Transform AddTrajectoryLine(string name, List<Vector3> points, Color color, PoseValue referencePose)
        {
            if (points == null || points.Count < 2)
            {
                return null;
            }

            var root = new GameObject(name).transform;
            root.position = referencePose.position;
            root.rotation = referencePose.rotation;
            var line = root.gameObject.AddComponent<LineRenderer>();
            line.material = CreateMaterial(color);
            line.widthMultiplier = 0.008f;
            line.useWorldSpace = false;
            line.positionCount = points.Count;
            line.SetPositions(points.ToArray());
            m_lastTrajectoryLines.Add(line);
            return root;
        }

        private void UpdateLastTrajectoryVisualizationPose(PoseValue vrRobotBase)
        {
            if (m_lastLeftTrajectoryRoot != null && m_hasRobotBaseToLeftRobotBase)
            {
                var vrLeftRobotBase = Compose(vrRobotBase, m_robotBaseToLeftRobotBase);
                m_lastLeftTrajectoryRoot.SetPositionAndRotation(vrLeftRobotBase.position, vrLeftRobotBase.rotation);
            }

            if (m_lastRightTrajectoryRoot != null && m_hasRobotBaseToRightRobotBase)
            {
                var vrRightRobotBase = Compose(vrRobotBase, m_robotBaseToRightRobotBase);
                m_lastRightTrajectoryRoot.SetPositionAndRotation(vrRightRobotBase.position, vrRightRobotBase.rotation);
            }
        }

        private PoseValue CurrentTableMarkerToRobotBase()
        {
            return Compose(Inverse(m_currentVrTableMarker), ApplyRuntimeRotationAdjustment(m_currentVrRobotBase));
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
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.012f;
            m_statusText.color = Color.green;
        }

        private void CreateHoverButtons()
        {
            if (m_head == null)
            {
                return;
            }

            var root = new GameObject("RobotPlacementHoverButtons");
            root.transform.SetParent(m_head, false);
            root.transform.localPosition = m_buttonPanelLocalPosition;
            root.transform.localRotation = Quaternion.identity;

            CreateHoverButton(root.transform, new Vector3(-0.28f, 0f, 0f), PlacementHoverAction.ToggleMode, out m_modeButtonText);
            CreateHoverButton(root.transform, new Vector3(0.28f, 0f, 0f), PlacementHoverAction.ToggleRecording, out m_recordButtonText);
            m_leftHoverRay = CreateHoverRay("RobotPlacementLeftHoverRay", new Color(1f, 0.2f, 1f, 0.95f));
            m_rightHoverRay = CreateHoverRay("RobotPlacementRightHoverRay", new Color(0.1f, 0.85f, 1f, 0.95f));
            UpdateHoverButtonText();
        }

        private LineRenderer CreateHoverRay(string name, Color color)
        {
            var line = new GameObject(name).AddComponent<LineRenderer>();
            line.material = CreateMaterial(color);
            line.widthMultiplier = 0.004f;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private void CreateHoverButton(Transform parent, Vector3 localPosition, PlacementHoverAction action, out TextMesh textMesh)
        {
            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = $"RobotPlacement{action}Button";
            button.transform.SetParent(parent, false);
            button.transform.localPosition = localPosition;
            button.transform.localRotation = Quaternion.identity;
            button.transform.localScale = new Vector3(0.5f, 0.14f, 0.025f);
            button.GetComponent<Renderer>().material = CreateMaterial(new Color(0.08f, 0.08f, 0.08f, 0.92f));
            m_hoverActions[button.GetComponent<Collider>()] = action;

            var text = new GameObject($"{button.name}Text");
            text.transform.SetParent(parent, false);
            text.transform.localPosition = localPosition + new Vector3(0f, 0f, -0.02f);
            text.transform.localRotation = Quaternion.identity;
            text.transform.localScale = Vector3.one * 0.011f;

            textMesh = text.AddComponent<TextMesh>();
            textMesh.anchor = TextAnchor.MiddleCenter;
            textMesh.alignment = TextAlignment.Center;
            textMesh.fontSize = 40;
            textMesh.color = Color.white;
        }

        private void UpdateHoverButtons()
        {
            UpdateHoverRay(m_leftController, m_leftHoverRay);
            UpdateHoverRay(m_rightController, m_rightHoverRay);

            var action = RaycastHoverAction(m_leftController);
            if (action == PlacementHoverAction.None)
            {
                action = RaycastHoverAction(m_rightController);
            }

            if (action == PlacementHoverAction.None)
            {
                m_hoverAction = PlacementHoverAction.None;
                return;
            }

            if (m_hoverAction != action)
            {
                m_hoverAction = action;
                m_hoverStartedAt = Time.unscaledTime;
                return;
            }

            if (Time.unscaledTime - m_hoverStartedAt < Mathf.Max(0.1f, m_buttonHoverActivationSeconds))
            {
                return;
            }

            InvokeHoverAction(action);
            m_hoverAction = PlacementHoverAction.None;
            m_hoverStartedAt = Time.unscaledTime;
        }

        private void UpdateHoverRay(Transform rayTransform, LineRenderer line)
        {
            if (line == null)
            {
                return;
            }

            if (rayTransform == null)
            {
                line.positionCount = 0;
                return;
            }

            var start = rayTransform.position;
            var end = Physics.Raycast(start, rayTransform.forward, out var hit, m_buttonRayMaxDistance)
                ? hit.point
                : start + rayTransform.forward * m_buttonRayMaxDistance;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private PlacementHoverAction RaycastHoverAction(Transform rayTransform)
        {
            if (rayTransform == null)
            {
                return PlacementHoverAction.None;
            }

            if (!Physics.Raycast(rayTransform.position, rayTransform.forward, out var hit, m_buttonRayMaxDistance))
            {
                return PlacementHoverAction.None;
            }

            return hit.collider != null && m_hoverActions.TryGetValue(hit.collider, out var action)
                ? action
                : PlacementHoverAction.None;
        }

        private void InvokeHoverAction(PlacementHoverAction action)
        {
            switch (action)
            {
                case PlacementHoverAction.ToggleMode:
                    ToggleInteractionMode();
                    break;
                case PlacementHoverAction.ToggleRecording:
                    ToggleTrajectoryRecording();
                    break;
            }
        }

        private void ToggleInteractionMode()
        {
            m_interactionMode = m_interactionMode == PlacementInteractionMode.RobotBaseAdjustment
                ? PlacementInteractionMode.TrajectoryRecording
                : PlacementInteractionMode.RobotBaseAdjustment;
            UpdateHoverButtonText();
            SetStatus(BuildUsageStatus());
        }

        private void UpdateHoverButtonText()
        {
            if (m_modeButtonText != null)
            {
                m_modeButtonText.text = m_interactionMode == PlacementInteractionMode.RobotBaseAdjustment
                    ? "Mode\nAdjust"
                    : "Mode\nTrajectory";
            }

            if (m_recordButtonText != null)
            {
                m_recordButtonText.text = m_isRecordingTrajectory
                    ? (m_recordingStartDelayActive ? "Starting\nStop" : "Stop\nRecord")
                    : "Start\nRecord";
            }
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

        private static PoseValue RightTcpToDetectedMarkerPose()
        {
            return new PoseValue(Vector3.zero, Quaternion.AngleAxis(-90f, Vector3.up));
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

        private readonly struct CameraMatrix
        {
            public readonly float fx;
            public readonly float fy;
            public readonly float cx;
            public readonly float cy;

            public CameraMatrix(float fx, float fy, float cx, float cy)
            {
                this.fx = fx;
                this.fy = fy;
                this.cx = cx;
                this.cy = cy;
            }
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

        private enum PlacementInteractionMode
        {
            RobotBaseAdjustment,
            TrajectoryRecording
        }

        private enum PlacementHoverAction
        {
            None,
            ToggleMode,
            ToggleRecording
        }

        private enum AdjustmentMode
        {
            Rotation,
            Translation
        }

        private enum AdjustmentAxis
        {
            X,
            Y,
            Z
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

        [Serializable]
        private class PlacementTrajectoryFile
        {
            public string session_id;
            public string armed_utc;
            public string started_utc;
            public string stopped_utc;
            public float recording_start_delay_seconds;
            public float trim_tail_seconds;
            public float recording_started_realtime_since_startup;
            public float recording_stopped_realtime_since_startup;
            public float sample_rate_hz;
            public string saved_camera;
            public string saved_camera_image_folder;
            public string pose_meaning;
            public string left_controller_tcp_calibration_json;
            public string right_controller_tcp_calibration_json;
            public string robot_base_to_left_robot_base_source;
            public string robot_base_to_right_robot_base_source;
            public bool left_controller_tcp_calibration_loaded;
            public bool right_controller_tcp_calibration_loaded;
            public int trimmed_sample_count;
            public int sample_count;
            public List<TrajectoryRecordingMetadata> recordings = new();
            public List<PlacementTrajectorySample> samples = new();
        }

        [Serializable]
        private class PlacementTrajectorySample
        {
            public int sample_index;
            public int recording_index;
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;
            public SampleTimestampMetadata ee_timestamp;
            public CameraImageMetadata left_camera_image;
            public PlacementPoseMetadata left_controller;
            public PlacementPoseMetadata right_controller;
            public PlacementPoseMetadata table_marker_robot_base;
            public PlacementPoseMetadata left_tcp;
            public PlacementPoseMetadata right_tcp;
            public PlacementPoseMetadata left_tcp_vr;
            public PlacementPoseMetadata right_tcp_vr;
        }

        [Serializable]
        private class RobotBaseTrajectoryFile
        {
            public string session_id;
            public string armed_utc;
            public string started_utc;
            public string stopped_utc;
            public float recording_start_delay_seconds;
            public float trim_tail_seconds;
            public float recording_started_realtime_since_startup;
            public float recording_stopped_realtime_since_startup;
            public float sample_rate_hz;
            public string saved_camera;
            public string saved_camera_image_folder;
            public string marker_trajectory_json;
            public string pose_meaning;
            public string left_controller_tcp_calibration_json;
            public string right_controller_tcp_calibration_json;
            public string robot_base_to_left_robot_base_source;
            public string robot_base_to_right_robot_base_source;
            public bool left_controller_tcp_calibration_loaded;
            public bool right_controller_tcp_calibration_loaded;
            public bool robot_base_to_left_robot_base_loaded;
            public bool robot_base_to_right_robot_base_loaded;
            public int trimmed_sample_count;
            public int sample_count;
            public List<TrajectoryRecordingMetadata> recordings = new();
            public List<RobotBaseTrajectorySample> samples = new();
        }

        [Serializable]
        private class RobotBaseTrajectorySample
        {
            public int sample_index;
            public int recording_index;
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;
            public SampleTimestampMetadata ee_timestamp;
            public CameraImageMetadata left_camera_image;
            public PlacementPoseMetadata table_marker_robot_base;
            public PlacementPoseMetadata left_tcp;
            public PlacementPoseMetadata right_tcp;
            public PlacementPoseMetadata left_tcp_table_marker;
            public PlacementPoseMetadata right_tcp_table_marker;
        }

        [Serializable]
        private class TrajectoryRecordingMetadata
        {
            public int recording_index;
            public string armed_utc;
            public string started_utc;
            public string stopped_utc;
            public float recording_start_delay_seconds;
            public float trim_tail_seconds;
            public float recording_started_realtime_since_startup;
            public float recording_stopped_realtime_since_startup;
            public string recording_folder;
            public string saved_camera_image_folder;
            public int start_sample_index;
            public int saved_sample_count;
            public int trimmed_sample_count;
            public float effective_ee_hz;
            public float effective_camera_image_hz;
        }

        private readonly struct RecordingStats
        {
            public static readonly RecordingStats Empty = new(0, 0f, 0f);

            public readonly int sampleCount;
            public readonly float eeHz;
            public readonly float cameraHz;

            public RecordingStats(int sampleCount, float eeHz, float cameraHz)
            {
                this.sampleCount = sampleCount;
                this.eeHz = eeHz;
                this.cameraHz = cameraHz;
            }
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

        private readonly struct PngWriteJob
        {
            public readonly string path;
            public readonly byte[] rgba;
            public readonly int width;
            public readonly int height;

            public PngWriteJob(string path, byte[] rgba, int width, int height)
            {
                this.path = path;
                this.rgba = rgba;
                this.width = width;
                this.height = height;
            }
        }

        [Serializable]
        private class SampleTimestampMetadata
        {
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;

            public static SampleTimestampMetadata From(float unityTime, float realtimeSinceStartup, string savedUtc) => new()
            {
                unity_time = unityTime,
                realtime_since_startup = realtimeSinceStartup,
                saved_utc = savedUtc
            };
        }

        [Serializable]
        private class CameraImageMetadata
        {
            public bool valid;
            public string camera;
            public string image_png;
            public int width;
            public int height;
            public string format;
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;
            public string camera_timestamp;
            public bool has_timestamp_ns_monotonic;
            public long timestamp_ns_monotonic;
            public double timestamp_seconds_monotonic;
            public bool is_updated_this_frame;

            public static CameraImageMetadata Invalid(float unityTime, float realtimeSinceStartup, string savedUtc) => new()
            {
                valid = false,
                unity_time = unityTime,
                realtime_since_startup = realtimeSinceStartup,
                saved_utc = savedUtc
            };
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
