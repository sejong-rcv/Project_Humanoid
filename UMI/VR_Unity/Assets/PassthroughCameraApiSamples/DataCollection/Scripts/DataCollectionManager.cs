using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.RealTrajectorySend;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;
using RobotPlacementAdjustmentService = PassthroughCameraSamples.RobotPlacement.RobotPlacementAdjustmentService;

namespace PassthroughCameraSamples.DataCollection
{
    [MetaCodeSample("PassthroughCameraApiSamples-DataCollection")]
    public sealed class DataCollectionManager : MonoBehaviour
    {
        private const string RobotId = "igris_c";
        private const float HoverSeconds = 3f;
        private const float RayDistanceMeters = 5f;
        private const int RobotPreviewLayer = 29;
        private const int RobotPreviewOverlayLayer = 28;
        private const float EeAxisLengthMeters = 0.14f;
        private const float PublisherStallSeconds = 1f;

        [SerializeField] private TextAsset m_jointTrajectoryAsset;
        [SerializeField] private float m_pelvisWorldHeightMeters = 0.86f;
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private string m_ikQposBindAddress = "tcp://*:5558";
        [SerializeField] private string m_viveTrackerEndpoint = "tcp://223.195.39.191:5555";
        [SerializeField, Min(0.1f)] private float m_viveTrackerTimeoutSeconds = 1f;
        [SerializeField] private float m_robotRotationAdjustDegreesPerSecond = 2f;
        [SerializeField] private float m_robotTranslationAdjustMetersPerSecond = 0.005f;

        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private Transform m_leftRaySource;
        private Transform m_rightRaySource;
        private MarkerBoardCalibrationHandInput m_hands;
        private bool m_leftSelectPressed;
        private bool m_rightSelectPressed;
        private Transform m_robotRoot;
        private Transform m_robotBase;
        private Transform m_robotPelvis;
        private Transform m_robotHead;
        private Transform m_robotLeftWrist;
        private Transform m_robotRightWrist;
        private PoseValue m_rootToPelvis;
        private PoseValue m_rootToRobotBase;
        private PoseValue m_zmqRobotBasePose;
        private bool m_ready;
        private PoseOnlyZmqPublisher m_publisher;
        private IgrisRealtimeIkReceiver m_ikReceiver;
        private ViveTrackerStatusReceiver m_viveTrackerReceiver;
        private ViveTrackerVisualization m_viveTrackerVisualization;
        private ViveTrackerVisualization m_robotMountedTrackerVisualization;
        private UmiMarkerCalibrationRecord m_leftUmiCalibration;
        private UmiMarkerCalibrationRecord m_rightUmiCalibration;
        private Pose? m_leftUmiEeWorld;
        private Pose? m_rightUmiEeWorld;
        private Pose? m_leftViveTrackerWorld;
        private Pose? m_rightViveTrackerWorld;
        private Pose? m_fixedWorldAnkerWorld;
        private Pose? m_lastWorldAnkerSteamVr;
        private string m_fixedWorldAnkerSerial;
        private bool m_worldAnkerLive;
        private string m_worldAnkerLockStatus = "WorldAnker lock: waiting for first valid pose";
        private string m_umiCalibrationSource = "not loaded";
        private string m_umiEeStatus = "UMI EE: calibration JSON not loaded";
        private bool m_robotPlaced;
        private IgrisJointTrajectoryPlayer m_trajectoryPlayer;
        private Collider m_playButtonCollider;
        private Renderer m_playButtonRenderer;
        private TextMesh m_playButtonText;
        private Collider m_rawCameraButtonCollider;
        private Renderer m_rawCameraButtonRenderer;
        private TextMesh m_rawCameraButtonText;
        private float m_rawCameraHoverStartedAt = -1f;
        private bool m_rawCameraHoverConsumed;
        private bool m_rawCameraVisible;
        private PassthroughCameraAccess m_rawCameraAccess;
        private RectTransform m_rawCameraPreviewRect;
        private RawImage m_rawCameraImage;
        private RawImage m_rawCameraTrackerOverlayImage;
        private TextMesh m_rawCameraWaiting;
        private ViveTrackerCameraOverlay m_rawCameraTrackerOverlay;
        private Collider m_updatePelvisButtonCollider;
        private Renderer m_updatePelvisButtonRenderer;
        private TextMesh m_updatePelvisButtonText;
        private TextMesh m_healthText;
        private TextMesh m_statusText;
        private Camera m_robotPreviewCamera;
        private RenderTexture m_robotPreviewTexture;
        private LineRenderer[] m_targetLeftEeAxes;
        private LineRenderer[] m_targetRightEeAxes;
        private LineRenderer[] m_worldOriginAxes;
        private LineRenderer[] m_robotLeftWristAxes;
        private LineRenderer[] m_robotRightWristAxes;
        private LineRenderer[] m_robotCurrentLeftEeAxes;
        private LineRenderer[] m_robotCurrentRightEeAxes;
        private PoseValue m_robotHomeLeftEePose;
        private PoseValue m_robotHomeRightEePose;
        private bool m_hasRobotHomeEePoses;
        private LineRenderer[] m_hmdAxes;
        private LineRenderer[] m_pelvisAxes;
        private TextMesh m_targetLeftEeLabel;
        private TextMesh m_targetRightEeLabel;
        private TextMesh m_hmdLabel;
        private TextMesh m_pelvisLabel;
        private float m_hoverStartedAt = -1f;
        private bool m_hoverConsumed;
        private float m_updatePelvisHoverStartedAt = -1f;
        private bool m_updatePelvisHoverConsumed;
        private RobotPlacementAdjustmentService m_robotPlacementAdjustment;
        private PoseValue m_defaultWorldPelvis;
        private Pose m_currentWorldMarker;
        private string m_robotPlacementStatus = "robot placement: waiting for Coordinate Calibration marker";
        private float m_nextStatusUpdate;
        private long m_lastPublisherSequence = -1;
        private float m_lastPublisherSequenceChangeAt;

        private string RobotPlacementRoot => Path.Combine(Application.persistentDataPath, "DataCollection");
        private SceneArtifactBrowser m_artifacts;
        private Transform m_headUiRoot;
        private string UmiCalibrationTrimRoot => Path.Combine(Application.persistentDataPath,
            UmiCalibrationTrimStore.DirectoryName);

        private IEnumerator Start()
        {
            if (OVRManager.instance != null)
            {
                OVRManager.instance.AllowRecenter = false;
            }

            HideSceneRobotModels();
            ResolveRigTransforms();
            if (m_head == null)
            {
                Debug.LogError("DataCollection: CenterEyeAnchor is missing.");
                yield break;
            }

            m_hands = new MarkerBoardCalibrationHandInput(m_head);
            CreateHeadLockedUi();
            ConfigureSavedArtifacts();
            m_rawCameraAccess = FindFirstObjectByType<PassthroughCameraAccess>();
            m_rawCameraTrackerOverlay = new ViveTrackerCameraOverlay(transform);
            SetStatus("");

            RobotProfile profile = null;
            yield return RobotProfileService.LoadById(RobotId, loaded => profile = loaded);
            if (profile == null)
            {
                SetStatus("IGRIS-C profile not found");
                yield break;
            }

            string homeQposText = null;
            string urdfText = null;
            yield return LoadStreamingText(profile.qpos_streaming_relative_path, text => homeQposText = text);
            yield return LoadStreamingText(profile.urdf_streaming_relative_path, text => urdfText = text);
            var homeQpos = ParseQpos(homeQposText);
            if (homeQpos.Count == 0 || string.IsNullOrWhiteSpace(urdfText))
            {
                SetStatus("IGRIS-C home qpos or URDF is missing");
                yield break;
            }

            var robotPrefab = Resources.Load<GameObject>($"Robots/{RobotId}");
            if (robotPrefab == null)
            {
                SetStatus("Resources/Robots/igris_c prefab not found");
                yield break;
            }

            m_robotRoot = Instantiate(robotPrefab).transform;
            m_robotRoot.name = RobotId;
            m_robotRoot.gameObject.SetActive(false);
            DisableArticulationSimulation(m_robotRoot);
            m_robotLeftWrist = EnsureEndEffectorLink(m_robotRoot, "end_effector_left",
                "l_hand_dc15_a01_horn_dummy_2");
            m_robotRightWrist = EnsureEndEffectorLink(m_robotRoot, "end_effector_right",
                "r_hand_dc15_a01_horn_dummy_2");
            if (!RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                    m_robotRoot,
                    urdfText,
                    homeQpos,
                    out _,
                    out var fkStatus))
            {
                SetStatus($"Home FK failed: {fkStatus}");
                yield break;
            }

            m_robotPelvis = FindChild(m_robotRoot, "pelvis");
            m_robotHead = FindChild(m_robotRoot, "head");
            m_robotBase = FindChild(m_robotRoot, profile.robot_base_transform_name) ?? m_robotRoot;
            if (m_robotPelvis == null ||
                m_robotHead == null ||
                m_robotLeftWrist == null ||
                m_robotRightWrist == null)
            {
                SetStatus("IGRIS-C pelvis, head, or end effector link not found");
                yield break;
            }

            m_rootToPelvis = RelativePose(m_robotRoot, m_robotPelvis);
            m_rootToRobotBase = RelativePose(m_robotRoot, m_robotBase);
            if (!InitializeGroundPlacement())
            {
                SetStatus(m_robotPlacementStatus);
                yield break;
            }
            m_robotPlacementAdjustment = new RobotPlacementAdjustmentService(true,
                m_robotRotationAdjustDegreesPerSecond, m_robotTranslationAdjustMetersPerSecond, groundPlaneOnly: true);
            PlaceRobotFromCalibration();
            CreateRobotPreview();
            UpdateRobotPreviewCamera();

            m_trajectoryPlayer = new IgrisJointTrajectoryPlayer(m_robotRoot, urdfText, homeQpos);
            var trajectoryAsset = m_jointTrajectoryAsset != null
                ? m_jointTrajectoryAsset
                : Resources.Load<TextAsset>("Trajectories/teleop_0005");
            m_trajectoryPlayer.Load(trajectoryAsset);
            m_publisher = new PoseOnlyZmqPublisher(
                homeQpos,
                m_zmqBindAddress,
                m_zmqPublishRateHz);
            m_publisher.Start(out var publisherStatus);
            m_ikReceiver = new IgrisRealtimeIkReceiver(m_robotRoot, urdfText, m_ikQposBindAddress);
            m_ikReceiver.Start(out var ikStatus);
            LoadUmiCalibrationTrimBase();
            StartViveTracking();
            m_ready = true;
            Debug.Log(
                $"DataCollection ready: {fkStatus}, " +
                $"pelvis world Y={m_pelvisWorldHeightMeters:F3} m, " +
                $"marker-relative robot placement, {publisherStatus}, {ikStatus}");
            UpdateStatusText();
        }

        private void Update()
        {
            UpdateRayInput();
            var browsing = m_artifacts?.Poll(m_leftRaySource, m_rightRaySource, m_leftSelectPressed, m_rightSelectPressed) == true;
            if (!browsing)
            {
                UpdateHover();
                UpdatePelvisPlacementHover();
                UpdateRawCameraHover();
                UpdateRobotPlacementAdjustment();
            }
            RefreshRawCameraPreview();
            var trajectoryWasPlaying = m_trajectoryPlayer?.IsPlaying == true;
            m_trajectoryPlayer?.Update();
            var trajectoryIsPlaying = m_trajectoryPlayer?.IsPlaying == true;
            m_ikReceiver?.Update(!trajectoryWasPlaying && !trajectoryIsPlaying);
        }

        private void LateUpdate()
        {
            UpdateViveTracking();
            if (!m_ready || !m_robotPlaced)
            {
                return;
            }

            UpdateRobotPreviewCamera();
            var hmdPose = new PoseValue(m_head.position, m_head.rotation);
            m_publisher?.Update(m_zmqRobotBasePose, hmdPose,
                m_leftUmiEeWorld, m_rightUmiEeWorld);
            if (m_publisher != null)
            {
                ObservePublisherSequence(m_publisher.Sequence, Time.unscaledTime);
            }
            UpdateRobotPreviewAxes();
            if (Time.unscaledTime >= m_nextStatusUpdate)
            {
                m_nextStatusUpdate = Time.unscaledTime + 0.25f;
                UpdateStatusText();
            }
        }

        private void OnDisable()
        {
            m_rawCameraTrackerOverlay?.Hide();
            m_viveTrackerReceiver?.Dispose();
            m_viveTrackerVisualization?.Hide();
            m_robotMountedTrackerVisualization?.Hide();
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
        }
        private void OnDestroy()
        {
            m_artifacts?.Dispose();
            m_hands?.Dispose();
            m_rawCameraTrackerOverlay?.Dispose();
            m_viveTrackerReceiver?.Dispose();
            m_viveTrackerVisualization?.Dispose();
            m_robotMountedTrackerVisualization?.Dispose();
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
            if (m_robotPreviewTexture != null)
            {
                m_robotPreviewTexture.Release();
                Destroy(m_robotPreviewTexture);
                m_robotPreviewTexture = null;
            }
        }
        private void OnApplicationQuit()
        {
            m_viveTrackerReceiver?.Dispose();
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
        }

        private void StartViveTracking()
        {
            m_viveTrackerReceiver = new ViveTrackerStatusReceiver(m_viveTrackerEndpoint, m_viveTrackerTimeoutSeconds);
            m_viveTrackerVisualization = new ViveTrackerVisualization(transform, m_head);
            m_viveTrackerReceiver.Start();
        }

        private void ConfigureSavedArtifacts()
        {
            m_artifacts = new SceneArtifactBrowser(m_head, "Data Collection",
                SceneArtifactCatalog.Trim(UmiCalibrationTrimRoot, LoadUmiCalibrationTrimBase),
                SceneArtifactCatalog.Placement(RobotPlacementRoot, PlaceRobotFromCalibration));
            m_artifacts.VisibilityChanged += open => m_headUiRoot.gameObject.SetActive(!open);
        }

        private void LoadUmiCalibrationTrimBase()
        {
            if (UmiCalibrationTrimBaseLoader.TryLoad(
                Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath),
                out var right, out var left, out var status))
            {
                var trimLoaded = UmiCalibrationTrimStore.TryLoad(UmiCalibrationTrimRoot,
                    out var trims, out var trimStatus);
                if (!trimLoaded && !SceneArtifactSelection.AllowsDefault(UmiCalibrationTrimRoot, UmiCalibrationTrimStore.FileName))
                {
                    m_rightUmiCalibration = m_leftUmiCalibration = null;
                    m_leftUmiEeWorld = m_rightUmiEeWorld = null;
                    m_umiEeStatus = "Saved trim unavailable. Open Saved results and choose another result.";
                    return;
                }
                m_rightUmiCalibration = UmiCalibrationTrimStore.Apply(right, trims.Right);
                m_leftUmiCalibration = UmiCalibrationTrimStore.Apply(left, trims.Left);
                m_leftUmiEeWorld = null;
                m_rightUmiEeWorld = null;
                m_umiCalibrationSource = trimLoaded ? "UMI Calibration Trim+saved trim" : "UMI Calibration Trim/no trim";
                m_umiEeStatus = $"UMI EE [{m_umiCalibrationSource}]: waiting for LeftUMI/RightUMI";
                if (!trimLoaded) m_umiEeStatus += "; " + trimStatus;
            }
            else
            {
                m_rightUmiCalibration = null;
                m_leftUmiCalibration = null;
                m_umiCalibrationSource = "not loaded";
                m_umiEeStatus = status;
            }
        }

        private void UpdateViveTracking()
        {
            if (m_viveTrackerReceiver == null || m_viveTrackerVisualization == null)
            {
                return;
            }
            m_viveTrackerReceiver.TryGetLatestFrame(out var frame);
            var headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            ApplyCalibrationFrame(frame, headTracked);
            if (m_ready && !m_robotPlaced && Time.unscaledTime >= m_nextStatusUpdate)
            {
                m_nextStatusUpdate = Time.unscaledTime + 0.25f;
                UpdateStatusText();
            }
        }

        private void ApplyCalibrationFrame(ViveTrackerStatusFrame frame, bool headTracked)
        {
            CoordinateCalibrationRuntimeAlignment.ObserveStream(frame);
            var applied = CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment);
            m_viveTrackerVisualization?.SetLabelsVisible(!m_rawCameraVisible);
            m_leftUmiEeWorld = null;
            m_rightUmiEeWorld = null;
            m_leftViveTrackerWorld = null;
            m_rightViveTrackerWorld = null;
            if (!applied || !headTracked)
            {
                m_viveTrackerVisualization?.Update(null, null, true);
                UpdateRawCameraTrackerOverlay(frame,
                    applied ? alignment.WorldFromSteamVr : (Pose?)null, headTracked);
                m_umiEeStatus = applied ? $"UMI EE [{m_umiCalibrationSource}]: Quest tracking unavailable" :
                    $"UMI EE [{m_umiCalibrationSource}]: Coordinate Calibration session not applied";
                m_robotPlaced = false;
                if (m_robotRoot != null) m_robotRoot.gameObject.SetActive(false);
                m_robotMountedTrackerVisualization?.Hide();
                UpdatePoseAxes(m_robotLeftWristAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_robotRightWristAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_robotCurrentLeftEeAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_robotCurrentRightEeAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_pelvisAxes, false, PoseValue.Identity);
                UpdatePoseLabel(m_pelvisLabel, false, PoseValue.Identity);
                return;
            }

            if (!TryResolveLockedWorldFromSteamVr(frame, alignment, out var lockedWorldFromSteamVr))
            {
                m_viveTrackerVisualization?.Update(null, null, true);
                UpdateRawCameraTrackerOverlay(frame, null, headTracked);
                m_umiEeStatus = $"UMI EE [{m_umiCalibrationSource}]: waiting for WorldAnker lock";
                return;
            }

            m_viveTrackerVisualization?.Update(frame, lockedWorldFromSteamVr, true);
            m_viveTrackerVisualization?.SetLabelsVisible(!m_rawCameraVisible);
            TryResolveWorldViveTracker(frame, alignment, lockedWorldFromSteamVr, m_leftUmiCalibration,
                out m_leftViveTrackerWorld);
            TryResolveWorldViveTracker(frame, alignment, lockedWorldFromSteamVr, m_rightUmiCalibration,
                out m_rightViveTrackerWorld);
            var leftResolved = TryResolveWorldUmiEe(m_leftViveTrackerWorld, m_leftUmiCalibration,
                out m_leftUmiEeWorld);
            var rightResolved = TryResolveWorldUmiEe(m_rightViveTrackerWorld, m_rightUmiCalibration,
                out m_rightUmiEeWorld);
            UpdateRawCameraTrackerOverlay(frame, lockedWorldFromSteamVr, headTracked);
            m_umiEeStatus = $"UMI EE [{m_umiCalibrationSource}]: " +
                            (leftResolved ? "LeftUMI applied" : "LeftUMI waiting") + ", " +
                            (rightResolved ? "RightUMI applied" : "RightUMI waiting");
            if (!m_robotPlaced) PlaceRobotFromCalibration();
        }

        private bool TryResolveLockedWorldFromSteamVr(
            ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment,
            out Pose lockedWorldFromSteamVr)
        {
            lockedWorldFromSteamVr = default;
            m_worldAnkerLive = false;
            var receivedWorldAnker = TryGetWorldAnker(frame, m_fixedWorldAnkerSerial,
                out var serial, out var steamVrWorldAnker);
            if (receivedWorldAnker)
            {
                m_lastWorldAnkerSteamVr = steamVrWorldAnker;
                m_worldAnkerLive = true;
            }
            else if (m_lastWorldAnkerSteamVr.HasValue && !string.IsNullOrEmpty(m_fixedWorldAnkerSerial))
            {
                serial = m_fixedWorldAnkerSerial;
                steamVrWorldAnker = m_lastWorldAnkerSteamVr.Value;
            }
            else
            {
                m_worldAnkerLockStatus = string.IsNullOrEmpty(m_fixedWorldAnkerSerial)
                    ? "WorldAnker lock: waiting for one valid WorldAnker"
                    : $"WorldAnker lock: waiting for {m_fixedWorldAnkerSerial}";
                return false;
            }

            if (!m_fixedWorldAnkerWorld.HasValue)
            {
                m_fixedWorldAnkerSerial = serial;
                m_fixedWorldAnkerWorld = HmdViveHandEyeSolver.Compose(
                    alignment.WorldFromSteamVr, steamVrWorldAnker);
            }

            lockedWorldFromSteamVr = HmdViveHandEyeSolver.Compose(
                m_fixedWorldAnkerWorld.Value,
                HmdViveHandEyeSolver.Inverse(steamVrWorldAnker));
            if (!MarkerBoardCalibrationPoseUtility.Finite(lockedWorldFromSteamVr))
            {
                m_worldAnkerLockStatus = "WorldAnker lock: invalid correction";
                return false;
            }

            var correction = HmdViveHandEyeSolver.Compose(
                lockedWorldFromSteamVr,
                HmdViveHandEyeSolver.Inverse(alignment.WorldFromSteamVr));
            var source = receivedWorldAnker ? "live" : "last received";
            m_worldAnkerLockStatus = $"WorldAnker lock: FIXED ({source}) | correction " +
                                      $"{correction.position.magnitude:F3}m / " +
                                      $"{Quaternion.Angle(Quaternion.identity, correction.rotation):F1} deg";
            return true;
        }

        private static bool TryGetWorldAnker(
            ViveTrackerStatusFrame frame,
            string requiredSerial,
            out string serial,
            out Pose steamVrWorldAnker)
        {
            serial = null;
            steamVrWorldAnker = default;
            if (frame == null) return false;

            foreach (var entry in frame.Roles)
            {
                if (entry.Value != MarkerBoardCalibrationStore.TrackerRole ||
                    (!string.IsNullOrEmpty(requiredSerial) && entry.Key != requiredSerial) ||
                    !frame.SteamVrPoses.TryGetValue(entry.Key, out var raw))
                {
                    continue;
                }

                if (string.IsNullOrEmpty(requiredSerial) && serial != null) return false;
                serial = entry.Key;
                steamVrWorldAnker = ViveTrackerStatusFrame.ToUnityPose(raw);
            }

            return serial != null && MarkerBoardCalibrationPoseUtility.Finite(steamVrWorldAnker);
        }

        private static bool TryResolveWorldViveTracker(
            ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment,
            Pose worldFromSteamVr,
            UmiMarkerCalibrationRecord calibration,
            out Pose? worldTracker)
        {
            worldTracker = null;
            if (frame == null || alignment == null || calibration == null ||
                !UmiMarkerCalibrationStore.IsSupportedRole(calibration.TrackerRole) ||
                string.IsNullOrWhiteSpace(calibration.TrackerSerial) ||
                frame.StreamId != alignment.StreamId || frame.Origin != alignment.Origin ||
                !frame.Roles.TryGetValue(calibration.TrackerSerial, out var role) ||
                role != calibration.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(calibration.TrackerSerial, out var rawTracker))
            {
                return false;
            }

            var steamVrTracker = ViveTrackerStatusFrame.ToUnityPose(rawTracker);
            var resolved = HmdViveHandEyeSolver.Compose(worldFromSteamVr, steamVrTracker);
            if (!MarkerBoardCalibrationPoseUtility.Finite(resolved)) return false;
            worldTracker = resolved;
            return true;
        }

        private static bool TryResolveWorldUmiEe(
            Pose? worldTracker,
            UmiMarkerCalibrationRecord calibration,
            out Pose? worldEe)
        {
            worldEe = null;
            if (!worldTracker.HasValue || calibration == null ||
                !MarkerBoardCalibrationPoseUtility.Finite(calibration.TrackerFromMarker))
            {
                return false;
            }

            var resolved = HmdViveHandEyeSolver.Compose(worldTracker.Value, calibration.TrackerFromMarker);
            if (!MarkerBoardCalibrationPoseUtility.Finite(resolved)) return false;
            worldEe = resolved;
            return true;
        }

        private void ResolveRigTransforms()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
        }

        private void HideSceneRobotModels()
        {
            foreach (var root in gameObject.scene.GetRootGameObjects())
                if (root.CompareTag("robot")) root.SetActive(false);
        }

        private void PlaceRobotFromCalibration()
        {
            m_robotPlaced = false;
            if (m_robotRoot == null) return;
            if (!CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment) ||
                !TryGetMarkerPelvisPose(alignment.WorldMarker, m_pelvisWorldHeightMeters, out var pelvis))
            {
                m_robotPlacementStatus = "robot placement: waiting for Coordinate Calibration marker";
                m_robotRoot.gameObject.SetActive(false);
                return;
            }
            m_currentWorldMarker = alignment.WorldMarker;
            m_defaultWorldPelvis = new PoseValue(pelvis.position, pelvis.rotation);
            var worldPelvis = m_defaultWorldPelvis;
            if (DataCollectionRobotPlacementStore.TryLoad(RobotPlacementRoot, out var markerFromPelvis,
                    out m_robotPlacementStatus))
            {
                var saved = HmdViveHandEyeSolver.Compose(m_currentWorldMarker, markerFromPelvis);
                worldPelvis = new PoseValue(saved.position, saved.rotation);
            }
            else if (!SceneArtifactSelection.AllowsDefault(RobotPlacementRoot, DataCollectionRobotPlacementStore.FileName))
            {
                m_robotPlacementStatus = "Saved placement unavailable. Open Saved results and choose another result.";
                m_robotRoot.gameObject.SetActive(false);
                return;
            }
            else if (DataCollectionRobotPlacementOverlay.TryLoad(
                         Resources.Load<TextAsset>(DataCollectionRobotPlacementOverlay.ResourcePath),
                         out var originalBaseFromAdjustedBase, out m_robotPlacementStatus))
            {
                worldPelvis = ApplyRobotBaseAdjustmentToPelvis(worldPelvis, originalBaseFromAdjustedBase);
            }
            worldPelvis = ApplyPelvisPose(worldPelvis);
            m_robotPlacementAdjustment?.Initialize(PlacementPose(m_defaultWorldPelvis), PlacementPose(worldPelvis));
        }

        private bool InitializeGroundPlacement()
        {
            if (!DataCollectionRobotGroundPlacement.TryGetHomePelvisHeight(m_robotRoot, m_robotPelvis, out var height))
            {
                m_robotPlacementStatus = "robot placement: HOME foot geometry unavailable";
                return false;
            }
            var rig = FindFirstObjectByType<OVRCameraRig>();
            m_pelvisWorldHeightMeters = height + (rig != null && rig.trackingSpace != null ? rig.trackingSpace.position.y : 0f);
            return true;
        }

        private PoseValue ApplyPelvisPose(PoseValue worldPelvis)
        {
            var grounded = DataCollectionRobotGroundPlacement.Constrain(
                new Pose(worldPelvis.position, worldPelvis.rotation), m_pelvisWorldHeightMeters);
            worldPelvis = new PoseValue(grounded.position, grounded.rotation);
            var worldRoot = PoseValue.Compose(worldPelvis, PoseValue.Inverse(m_rootToPelvis));
            m_robotRoot.SetPositionAndRotation(worldRoot.position, worldRoot.rotation);
            m_robotRoot.gameObject.SetActive(true);
            m_zmqRobotBasePose = new PoseValue(m_robotBase.position, m_robotBase.rotation);
            m_robotPlaced = true;
            CaptureRobotHomeEePoses();
            return worldPelvis;
        }

        private void UpdateRobotPlacementAdjustment()
        {
            if (!m_ready || !m_robotPlaced || m_robotPlacementAdjustment == null) return;
            var update = m_robotPlacementAdjustment.Poll(PlacementPose(m_defaultWorldPelvis));
            if (update.resetRequested)
            {
                try
                {
                    DataCollectionRobotPlacementStore.Delete(RobotPlacementRoot);
                    ApplyPelvisPose(m_defaultWorldPelvis);
                    m_robotPlacementAdjustment.Initialize(PlacementPose(m_defaultWorldPelvis),
                        PlacementPose(m_defaultWorldPelvis));
                    m_robotPlacementStatus = "robot placement: RESET to default marker offset";
                }
                catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
                {
                    m_robotPlacementStatus = "robot placement: reset failed (" + error.GetType().Name + ")";
                }
                return;
            }
            var adjustedPose = new PoseValue(update.pose.position, update.pose.rotation);
            if (update.poseChanged) ApplyPelvisPose(adjustedPose);
            if (!update.saveRequested) return;
            try
            {
                var markerFromPelvis = HmdViveHandEyeSolver.Compose(
                    HmdViveHandEyeSolver.Inverse(m_currentWorldMarker),
                    new Pose(m_robotPelvis.position, m_robotPelvis.rotation));
                DataCollectionRobotPlacementStore.Save(RobotPlacementRoot, markerFromPelvis);
                m_robotPlacementStatus = "robot placement: adjusted marker offset SAVED";
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is ArgumentException)
            {
                m_robotPlacementStatus = "robot placement: save failed (" + error.GetType().Name + ")";
            }
        }

        private static bool TryGetMarkerPelvisPose(Pose marker, float height, out Pose pelvis)
        {
            pelvis = default;
            if (!MarkerBoardCalibrationPoseUtility.Finite(marker) || float.IsNaN(height) || float.IsInfinity(height)) return false;
            var forward = Vector3.ProjectOnPlane(marker.rotation * Vector3.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f)
            {
                var right = Vector3.ProjectOnPlane(marker.rotation * Vector3.right, Vector3.up);
                forward = Vector3.Cross(right, Vector3.up);
            }
            var rotation = Quaternion.LookRotation(forward.normalized, Vector3.up);
            var position = marker.position + rotation * new Vector3(-0.5f, 0f, 0.5f);
            position.y = height;
            pelvis = new Pose(position, rotation);
            return true;
        }

        private PoseValue ApplyRobotBaseAdjustmentToPelvis(PoseValue worldPelvis, Pose adjustment)
        {
            var worldRoot = PoseValue.Compose(worldPelvis, PoseValue.Inverse(m_rootToPelvis));
            var worldBase = PoseValue.Compose(worldRoot, m_rootToRobotBase);
            var adjustedWorldBase = PoseValue.Compose(worldBase,
                new PoseValue(adjustment.position, adjustment.rotation));
            var baseToPelvis = PoseValue.Compose(PoseValue.Inverse(m_rootToRobotBase), m_rootToPelvis);
            return PoseValue.Compose(adjustedWorldBase, baseToPelvis);
        }

        internal static Transform EnsureEndEffectorLink(Transform robotRoot, string linkName, string parentName)
        {
            var existing = FindChild(robotRoot, linkName);
            if (existing != null) return existing;
            var parent = FindChild(robotRoot, parentName);
            if (parent == null) return null;
            var link = new GameObject(linkName).transform;
            link.SetParent(parent, false);
            link.localPosition = new Vector3(0f, -0.0082f, 0f);
            link.localRotation = Quaternion.identity;
            return link;
        }

        private static PassthroughCameraSamples.RobotPlacement.PoseValue PlacementPose(PoseValue pose)
        {
            return new PassthroughCameraSamples.RobotPlacement.PoseValue(pose.position, pose.rotation);
        }

        private void CreateHeadLockedUi()
        {
            m_headUiRoot = new GameObject("DataCollectionUI").transform;
            m_headUiRoot.SetParent(m_head, false);
            CreateHeadButton("RawCameraButton", "Raw camera: OFF",
                new Vector3(0.55f, 0.04f, 0.80f), out m_rawCameraButtonCollider,
                out m_rawCameraButtonRenderer, out m_rawCameraButtonText);
            CreateRawCameraPreview();

            var health = new GameObject("DataCollectionHealth");
            health.transform.SetParent(m_headUiRoot, false);
            health.transform.localPosition = new Vector3(-0.36f, 0.15f, 0.80f);
            health.transform.localScale = Vector3.one * 0.0065f;
            m_healthText = health.AddComponent<TextMesh>();
            m_healthText.anchor = TextAnchor.UpperLeft;
            m_healthText.alignment = TextAlignment.Left;
            m_healthText.fontSize = 42;
            m_healthText.richText = true;
            m_healthText.color = Color.white;

            var status = new GameObject("DataCollectionStatus");
            status.transform.SetParent(m_headUiRoot, false);
            status.transform.localPosition = new Vector3(-0.41f, 0.015f, 0.80f);
            status.transform.localScale = Vector3.one * 0.0036f;
            m_statusText = status.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 32;
            m_statusText.richText = true;
            m_statusText.color = Color.white;
            SetRawCameraButtonVisual(false, 0f);
        }

        private void CreateRawCameraPreview()
        {
            var canvasObject = new GameObject("DataCollectionRawCameraPreview");
            canvasObject.layer = 5;
            canvasObject.transform.SetParent(m_headUiRoot, false);
            canvasObject.transform.localPosition = new Vector3(0.40f, -0.18f, 0.78f);
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one * 0.0008f;
            var canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.overrideSorting = true;
            canvas.sortingOrder = 20;
            canvasObject.AddComponent<CanvasScaler>();
            m_rawCameraPreviewRect = canvasObject.GetComponent<RectTransform>();
            m_rawCameraPreviewRect.sizeDelta = new Vector2(600f, 450f);

            var imageObject = new GameObject("DataCollectionRawCameraImage");
            imageObject.layer = 5;
            imageObject.transform.SetParent(canvasObject.transform, false);
            var imageRect = imageObject.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_rawCameraImage = imageObject.AddComponent<RawImage>();
            m_rawCameraImage.raycastTarget = false;
            m_rawCameraImage.enabled = false;

            var overlayObject = new GameObject("DataCollectionRawCameraTrackerOverlay");
            overlayObject.layer = 5;
            overlayObject.transform.SetParent(canvasObject.transform, false);
            var overlayRect = overlayObject.AddComponent<RectTransform>();
            overlayRect.anchorMin = Vector2.zero;
            overlayRect.anchorMax = Vector2.one;
            overlayRect.offsetMin = Vector2.zero;
            overlayRect.offsetMax = Vector2.zero;
            m_rawCameraTrackerOverlayImage = overlayObject.AddComponent<RawImage>();
            m_rawCameraTrackerOverlayImage.raycastTarget = false;
            m_rawCameraTrackerOverlayImage.enabled = false;

            var waitingObject = new GameObject("DataCollectionRawCameraWaiting");
            waitingObject.transform.SetParent(m_headUiRoot, false);
            waitingObject.transform.localPosition = new Vector3(0.40f, -0.18f, 0.77f);
            waitingObject.transform.localScale = Vector3.one * 0.0038f;
            m_rawCameraWaiting = waitingObject.AddComponent<TextMesh>();
            m_rawCameraWaiting.anchor = TextAnchor.MiddleCenter;
            m_rawCameraWaiting.alignment = TextAlignment.Center;
            m_rawCameraWaiting.fontSize = 34;
            m_rawCameraWaiting.color = Color.white;
            m_rawCameraWaiting.text = "Waiting for raw camera";
            m_rawCameraWaiting.GetComponent<MeshRenderer>().sortingOrder = 21;
            m_rawCameraWaiting.gameObject.SetActive(false);

        }

        private void CreateHeadButton(string name, string text, Vector3 position, out Collider buttonCollider,
            out Renderer buttonRenderer, out TextMesh buttonText)
        {
            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = name;
            button.transform.SetParent(m_headUiRoot, false);
            button.transform.localPosition = position;
            button.transform.localScale = new Vector3(0.26f, 0.065f, 0.012f);
            buttonCollider = button.GetComponent<Collider>();
            buttonRenderer = button.GetComponent<Renderer>();
            var label = new GameObject(name + "Label");
            label.transform.SetParent(m_headUiRoot, false);
            label.transform.localPosition = position + new Vector3(0f, 0f, -0.014f);
            label.transform.localScale = Vector3.one * 0.0032f;
            buttonText = label.AddComponent<TextMesh>();
            buttonText.anchor = TextAnchor.MiddleCenter;
            buttonText.alignment = TextAlignment.Center;
            buttonText.fontSize = 34;
            buttonText.color = Color.white;
            buttonText.text = text;
        }

        private void CreateRobotPreview()
        {
            SetLayerRecursively(m_robotRoot.gameObject, RobotPreviewLayer);
            if (Camera.main != null)
            {
                Camera.main.cullingMask |= 1 << RobotPreviewLayer;
                Camera.main.cullingMask &= ~(1 << RobotPreviewOverlayLayer);
            }

            m_robotPreviewTexture = new RenderTexture(600, 400, 24, RenderTextureFormat.ARGB32)
            {
                name = "IgrisRobotPreviewTexture"
            };
            m_robotPreviewTexture.Create();

            var cameraObject = new GameObject("IgrisRobotPreviewCamera");
            m_robotPreviewCamera = cameraObject.AddComponent<Camera>();
            m_robotPreviewCamera.stereoTargetEye = StereoTargetEyeMask.None;
            m_robotPreviewCamera.targetTexture = m_robotPreviewTexture;
            m_robotPreviewCamera.clearFlags = CameraClearFlags.SolidColor;
            m_robotPreviewCamera.backgroundColor = new Color(0.68f, 0.74f, 0.80f, 1f);
            m_robotPreviewCamera.fieldOfView = 55f;
            m_robotPreviewCamera.nearClipPlane = 0.05f;
            m_robotPreviewCamera.farClipPlane = 20f;
            m_robotPreviewCamera.allowHDR = false;
            m_robotPreviewCamera.allowMSAA = false;
            m_robotPreviewCamera.cullingMask =
                (1 << RobotPreviewLayer) |
                (1 << RobotPreviewOverlayLayer);

            var lightObject = new GameObject("IgrisRobotPreviewKeyLight");
            lightObject.transform.SetParent(cameraObject.transform, false);
            lightObject.transform.localPosition = Vector3.zero;
            lightObject.transform.localRotation = Quaternion.identity;
            var keyLight = lightObject.AddComponent<Light>();
            keyLight.type = LightType.Spot;
            keyLight.color = new Color(1f, 0.96f, 0.90f);
            keyLight.intensity = 4f;
            keyLight.range = 6f;
            keyLight.spotAngle = 90f;
            keyLight.innerSpotAngle = 55f;
            keyLight.shadows = LightShadows.None;
            keyLight.cullingMask = 1 << RobotPreviewLayer;

            var canvasObject = new GameObject("IgrisRobotPreviewCanvas");
            canvasObject.layer = 5;
            canvasObject.transform.SetParent(m_headUiRoot, false);
            canvasObject.transform.localPosition = new Vector3(-0.03f, 0.21f, 0.78f);
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one * 0.00055f;
            var canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.overrideSorting = true;
            canvas.sortingOrder = 10;
            canvasObject.AddComponent<CanvasScaler>();
            var canvasRect = canvasObject.GetComponent<RectTransform>();
            canvasRect.sizeDelta = new Vector2(360f, 240f);

            var imageObject = new GameObject("IgrisRobotPreviewImage");
            imageObject.layer = 5;
            imageObject.transform.SetParent(canvasObject.transform, false);
            var imageRect = imageObject.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            var image = imageObject.AddComponent<RawImage>();
            image.raycastTarget = false;
            image.texture = m_robotPreviewTexture;

            m_targetLeftEeAxes = CreatePoseAxes("TargetLeftUmiEe", RobotPreviewLayer);
            m_targetRightEeAxes = CreatePoseAxes("TargetRightUmiEe", RobotPreviewLayer);
            m_worldOriginAxes = CreatePoseAxes("WorldOrigin", RobotPreviewLayer);
            UpdatePoseAxes(m_worldOriginAxes, true, PoseValue.Identity);
            m_robotLeftWristAxes = CreatePoseAxes("RobotLeftEndEffector", RobotPreviewLayer);
            m_robotRightWristAxes = CreatePoseAxes("RobotRightEndEffector", RobotPreviewLayer);
            m_robotCurrentLeftEeAxes = CreatePoseAxes("RobotCurrentLeftEndEffector", RobotPreviewLayer);
            m_robotCurrentRightEeAxes = CreatePoseAxes("RobotCurrentRightEndEffector", RobotPreviewLayer);
            foreach (var axis in m_robotCurrentLeftEeAxes)
            {
                axis.widthMultiplier = 0.006f;
            }
            foreach (var axis in m_robotCurrentRightEeAxes)
            {
                axis.widthMultiplier = 0.006f;
            }
            CaptureRobotHomeEePoses();
            m_hmdAxes = CreatePoseAxes("HMD", RobotPreviewOverlayLayer);
            m_pelvisAxes = CreatePoseAxes("Pelvis", RobotPreviewOverlayLayer);
            m_targetLeftEeLabel = CreateEeLabel(
                "TargetLeftUmiEeLabel",
                "TARGET L EE",
                new Color(1f, 0.15f, 0.8f));
            m_targetRightEeLabel = CreateEeLabel(
                "TargetRightUmiEeLabel",
                "TARGET R EE",
                Color.cyan);
            m_hmdLabel = CreateEeLabel("HMDLabel", "HMD", Color.yellow);
            m_pelvisLabel = CreateEeLabel("PelvisLabel", "PELVIS", new Color(1f, 0.55f, 0.1f));
            m_robotMountedTrackerVisualization = new ViveTrackerVisualization(transform, m_head);
        }

        private static void SetLayerRecursively(GameObject root, int layer)
        {
            root.layer = layer;
            foreach (Transform child in root.transform)
            {
                SetLayerRecursively(child.gameObject, layer);
            }
        }

        private void UpdateRobotPreviewCamera()
        {
            if (m_robotPreviewCamera == null || m_robotPelvis == null || m_robotRoot == null)
            {
                return;
            }

            var robotRotation = m_robotRoot.rotation;
            var target = m_robotPelvis.position + robotRotation * new Vector3(0f, -0.14f, 0f);
            var cameraOffset = robotRotation * new Vector3(0.75f, 0.40f, 1.65f);
            var cameraPosition = target + cameraOffset;
            var up = robotRotation * Vector3.up;
            m_robotPreviewCamera.transform.SetPositionAndRotation(
                cameraPosition,
                Quaternion.LookRotation(target - cameraPosition, up));
        }

        private void CaptureRobotHomeEePoses()
        {
            if (m_hasRobotHomeEePoses || !m_robotPlaced ||
                m_robotLeftWrist == null || m_robotRightWrist == null)
            {
                return;
            }

            m_robotHomeLeftEePose = new PoseValue(m_robotLeftWrist.position, m_robotLeftWrist.rotation);
            m_robotHomeRightEePose = new PoseValue(m_robotRightWrist.position, m_robotRightWrist.rotation);
            m_hasRobotHomeEePoses = true;
        }

        private void UpdateRobotPreviewAxes()
        {
            UpdatePoseAxes(m_worldOriginAxes, true, PoseValue.Identity);
            UpdateEeAxes(m_hmdAxes, m_head);
            UpdateEeAxes(m_pelvisAxes, m_robotPelvis);
            UpdatePoseAxes(m_robotLeftWristAxes, m_hasRobotHomeEePoses, m_robotHomeLeftEePose);
            UpdatePoseAxes(m_robotRightWristAxes, m_hasRobotHomeEePoses, m_robotHomeRightEePose);
            UpdateEeAxes(m_robotCurrentLeftEeAxes, m_robotLeftWrist);
            UpdateEeAxes(m_robotCurrentRightEeAxes, m_robotRightWrist);
            UpdateEeLabel(m_hmdLabel, m_head);
            UpdateEeLabel(m_pelvisLabel, m_robotPelvis);

            UpdatePoseAxes(
                m_targetLeftEeAxes,
                m_leftUmiEeWorld.HasValue,
                m_leftUmiEeWorld.HasValue
                    ? new PoseValue(m_leftUmiEeWorld.Value.position, m_leftUmiEeWorld.Value.rotation)
                    : PoseValue.Identity);
            UpdatePoseAxes(
                m_targetRightEeAxes,
                m_rightUmiEeWorld.HasValue,
                m_rightUmiEeWorld.HasValue
                    ? new PoseValue(m_rightUmiEeWorld.Value.position, m_rightUmiEeWorld.Value.rotation)
                    : PoseValue.Identity);
            UpdatePoseLabel(
                m_targetLeftEeLabel,
                m_leftUmiEeWorld.HasValue,
                m_leftUmiEeWorld.HasValue
                    ? new PoseValue(m_leftUmiEeWorld.Value.position, m_leftUmiEeWorld.Value.rotation)
                    : PoseValue.Identity);
            UpdatePoseLabel(
                m_targetRightEeLabel,
                m_rightUmiEeWorld.HasValue,
                m_rightUmiEeWorld.HasValue
                    ? new PoseValue(m_rightUmiEeWorld.Value.position, m_rightUmiEeWorld.Value.rotation)
                    : PoseValue.Identity);

            var mountedTrackers = new Dictionary<string, Pose>();
            if (m_robotRightWrist != null &&
                UmiMarkerCalibrationPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotRightWrist.position, m_robotRightWrist.rotation),
                    m_rightUmiCalibration,
                    out var rightTracker))
            {
                mountedTrackers.Add("Robot-mounted RightUMI", rightTracker);
            }
            if (m_robotLeftWrist != null &&
                UmiMarkerCalibrationPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotLeftWrist.position, m_robotLeftWrist.rotation),
                    m_leftUmiCalibration,
                    out var leftTracker))
            {
                mountedTrackers.Add("Robot-mounted LeftUMI", leftTracker);
            }
            m_robotMountedTrackerVisualization?.UpdateWorldPoses(
                mountedTrackers, "Robot EE-mounted UMI tracker");
        }

        private static LineRenderer[] CreatePoseAxes(string name, int layer)
        {
            return new[]
            {
                CreatePoseAxis($"{name} +X", Color.red, layer),
                CreatePoseAxis($"{name} +Y", Color.green, layer),
                CreatePoseAxis($"{name} +Z", Color.blue, layer)
            };
        }

        private static LineRenderer CreatePoseAxis(string name, Color color, int layer)
        {
            var axisObject = new GameObject(name);
            axisObject.layer = layer;
            var line = axisObject.AddComponent<LineRenderer>();
            var shader = Shader.Find("Sprites/Default") ??
                         Shader.Find("Universal Render Pipeline/Unlit") ??
                         Shader.Find("Standard");
            line.material = new Material(shader) { color = color };
            line.startColor = color;
            line.endColor = color;
            line.widthMultiplier = 0.012f;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private static TextMesh CreateEeLabel(string name, string text, Color color)
        {
            var labelObject = new GameObject(name);
            labelObject.layer = RobotPreviewOverlayLayer;
            var label = labelObject.AddComponent<TextMesh>();
            label.text = text;
            label.anchor = TextAnchor.MiddleCenter;
            label.alignment = TextAlignment.Center;
            label.fontSize = 48;
            label.characterSize = 0.006f;
            label.color = color;
            return label;
        }

        private static void UpdateEeAxes(LineRenderer[] axes, Transform ee)
        {
            UpdatePoseAxes(
                axes,
                ee != null,
                ee != null ? new PoseValue(ee.position, ee.rotation) : PoseValue.Identity);
        }

        private static void UpdatePoseAxes(LineRenderer[] axes, bool valid, PoseValue pose)
        {
            if (axes == null)
            {
                return;
            }

            foreach (var axis in axes)
            {
                axis.positionCount = valid ? 2 : 0;
            }

            if (!valid)
            {
                return;
            }

            axes[0].SetPosition(0, pose.position);
            axes[0].SetPosition(1, pose.position + pose.rotation * Vector3.right * EeAxisLengthMeters);
            axes[1].SetPosition(0, pose.position);
            axes[1].SetPosition(1, pose.position + pose.rotation * Vector3.up * EeAxisLengthMeters);
            axes[2].SetPosition(0, pose.position);
            axes[2].SetPosition(1, pose.position + pose.rotation * Vector3.forward * EeAxisLengthMeters);
        }

        private void UpdateEeLabel(TextMesh label, Transform ee)
        {
            UpdatePoseLabel(
                label,
                ee != null,
                ee != null ? new PoseValue(ee.position, ee.rotation) : PoseValue.Identity);
        }

        private void UpdatePoseLabel(TextMesh label, bool valid, PoseValue pose)
        {
            if (label == null)
            {
                return;
            }

            label.gameObject.SetActive(valid);
            if (!valid || m_robotPreviewCamera == null)
            {
                return;
            }

            label.transform.SetPositionAndRotation(
                pose.position + m_robotRoot.up * 0.08f,
                m_robotPreviewCamera.transform.rotation);
        }

        private void UpdateHover()
        {
            if (m_playButtonCollider == null)
            {
                return;
            }

            var leftHovering = IsHovering(m_leftRaySource, m_playButtonCollider);
            var rightHovering = IsHovering(m_rightRaySource, m_playButtonCollider);
            var hovering = leftHovering || rightHovering;
            if (!hovering)
            {
                m_hoverStartedAt = -1f;
                m_hoverConsumed = false;
                SetButtonVisual(false, 0f);
                return;
            }

            var clicked = leftHovering && m_leftSelectPressed || rightHovering && m_rightSelectPressed;
            if (!m_hoverConsumed && clicked)
            {
                m_hoverConsumed = true;
                m_trajectoryPlayer?.Play();
                return;
            }

            if (m_hoverStartedAt < 0f)
            {
                m_hoverStartedAt = Time.unscaledTime;
            }

            var elapsed = Time.unscaledTime - m_hoverStartedAt;
            SetButtonVisual(true, elapsed);
            if (!m_hoverConsumed && elapsed >= HoverSeconds)
            {
                m_hoverConsumed = true;
                m_trajectoryPlayer?.Play();
            }
        }

        private void UpdatePelvisPlacementHover()
        {
            if (m_updatePelvisButtonCollider == null || !m_ready)
            {
                return;
            }

            var leftHovering = IsHovering(m_leftRaySource, m_updatePelvisButtonCollider);
            var rightHovering = IsHovering(m_rightRaySource, m_updatePelvisButtonCollider);
            var hovering = leftHovering || rightHovering;
            if (!hovering)
            {
                m_updatePelvisHoverStartedAt = -1f;
                m_updatePelvisHoverConsumed = false;
                SetUpdatePelvisButtonVisual(false, 0f);
                return;
            }

            var clicked = leftHovering && m_leftSelectPressed || rightHovering && m_rightSelectPressed;
            if (!m_updatePelvisHoverConsumed && clicked)
            {
                UpdatePelvisPlacement();
                return;
            }

            if (m_updatePelvisHoverStartedAt < 0f)
            {
                m_updatePelvisHoverStartedAt = Time.unscaledTime;
            }

            var elapsed = Time.unscaledTime - m_updatePelvisHoverStartedAt;
            SetUpdatePelvisButtonVisual(true, elapsed);
            if (!m_updatePelvisHoverConsumed && elapsed >= HoverSeconds)
            {
                UpdatePelvisPlacement();
            }
        }

        private void UpdateRawCameraHover()
        {
            if (m_rawCameraButtonCollider == null) return;
            var leftHovering = IsHovering(m_leftRaySource, m_rawCameraButtonCollider);
            var rightHovering = IsHovering(m_rightRaySource, m_rawCameraButtonCollider);
            if (!leftHovering && !rightHovering)
            {
                m_rawCameraHoverStartedAt = -1f;
                m_rawCameraHoverConsumed = false;
                SetRawCameraButtonVisual(false, 0f);
                return;
            }
            if (m_rawCameraHoverStartedAt < 0f) m_rawCameraHoverStartedAt = Time.unscaledTime;
            var elapsed = Time.unscaledTime - m_rawCameraHoverStartedAt;
            var clicked = leftHovering && m_leftSelectPressed || rightHovering && m_rightSelectPressed;
            if (!m_rawCameraHoverConsumed && (clicked || elapsed >= HoverSeconds))
            {
                m_rawCameraHoverConsumed = true;
                m_rawCameraVisible = !m_rawCameraVisible;
                RefreshRawCameraPreview();
            }
            SetRawCameraButtonVisual(true, elapsed);
        }

        private void SetRawCameraButtonVisual(bool hovering, float elapsed)
        {
            if (m_rawCameraButtonRenderer == null || m_rawCameraButtonText == null) return;
            m_rawCameraButtonRenderer.material.color = hovering
                ? Color.cyan
                : m_rawCameraVisible ? new Color(0.10f, 0.45f, 0.32f) : new Color(0.10f, 0.18f, 0.26f);
            var label = m_rawCameraVisible ? "Raw camera: ON" : "Raw camera: OFF";
            m_rawCameraButtonText.text = hovering && !m_rawCameraHoverConsumed
                ? label + $"\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0"
                : label;
        }

        private void RefreshRawCameraPreview()
        {
            if (m_rawCameraImage == null || m_rawCameraWaiting == null) return;
            if (m_rawCameraAccess == null) m_rawCameraAccess = FindFirstObjectByType<PassthroughCameraAccess>();
            var texture = m_rawCameraVisible && m_rawCameraAccess != null &&
                          m_rawCameraAccess.enabled && m_rawCameraAccess.IsPlaying
                ? m_rawCameraAccess.GetTexture()
                : null;
            m_rawCameraImage.texture = texture;
            m_rawCameraImage.enabled = texture != null;
            m_rawCameraWaiting.gameObject.SetActive(m_rawCameraVisible && texture == null);
            if (!m_rawCameraVisible)
            {
                m_rawCameraTrackerOverlay?.Hide();
                if (m_rawCameraTrackerOverlayImage != null)
                {
                    m_rawCameraTrackerOverlayImage.texture = null;
                    m_rawCameraTrackerOverlayImage.enabled = false;
                }
            }
            if (texture == null || texture.width <= 0 || texture.height <= 0 || m_rawCameraPreviewRect == null) return;
            const float height = 450f;
            m_rawCameraPreviewRect.sizeDelta = new Vector2(height * texture.width / texture.height, height);
        }

        private void UpdateRawCameraTrackerOverlay(ViveTrackerStatusFrame frame, Pose? worldFromSteamVr,
            bool headTracked)
        {
            if (!m_rawCameraVisible || !headTracked || m_rawCameraAccess == null ||
                !TryGetRawCameraProjection(m_rawCameraAccess, out var projection))
            {
                m_rawCameraTrackerOverlay?.Hide();
                if (m_rawCameraTrackerOverlayImage != null)
                {
                    m_rawCameraTrackerOverlayImage.texture = null;
                    m_rawCameraTrackerOverlayImage.enabled = false;
                }
                return;
            }

            m_rawCameraTrackerOverlay?.Update(frame, worldFromSteamVr, projection,
                worldFromSteamVr.HasValue, m_leftUmiEeWorld, m_rightUmiEeWorld);
            var overlayTexture = m_rawCameraTrackerOverlay?.Texture;
            if (m_rawCameraTrackerOverlayImage != null)
            {
                m_rawCameraTrackerOverlayImage.texture = overlayTexture;
                m_rawCameraTrackerOverlayImage.enabled = overlayTexture != null;
            }
        }

        private static bool TryGetRawCameraProjection(PassthroughCameraAccess camera,
            out MarkerBoardCalibrationCameraProjection projection)
        {
            projection = default;
            if (camera == null || !camera.enabled || !camera.IsPlaying) return false;
            var resolution = camera.CurrentResolution;
            if (resolution.x <= 0 || resolution.y <= 0) return false;
            var intrinsics = camera.Intrinsics;
            var width = Mathf.Max(1f, resolution.x);
            var height = Mathf.Max(1f, resolution.y);
            var sensorWidth = Mathf.Max(1f, intrinsics.SensorResolution.x);
            var sensorHeight = Mathf.Max(1f, intrinsics.SensorResolution.y);
            var cropScale = Mathf.Max(width / sensorWidth, height / sensorHeight);
            var cropX = (sensorWidth * cropScale - width) * 0.5f;
            var cropY = (sensorHeight * cropScale - height) * 0.5f;
            projection = new MarkerBoardCalibrationCameraProjection(camera.GetCameraPose(), resolution,
                intrinsics.FocalLength.x * cropScale, intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                height - 1f - (intrinsics.PrincipalPoint.y * cropScale - cropY));
            return true;
        }

        private void UpdatePelvisPlacement()
        {
            m_updatePelvisHoverConsumed = true;
            PlaceRobotFromCalibration();
            UpdateRobotPreviewCamera();
            Debug.Log(
                $"DataCollection: marker placement applied={m_robotPlaced}; " +
                $"robot base={FormatPose(m_zmqRobotBasePose)}");
        }

        private static bool IsHovering(Transform controller, Collider target)
        {
            return controller != null &&
                   Physics.Raycast(controller.position, controller.forward, out var hit, RayDistanceMeters) &&
                   hit.collider == target;
        }

        private void UpdateRayInput()
        {
            var headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            m_hands?.Update(headTracked);
            var leftControllerTracked = ControllerTracked(OVRInput.Controller.LTouch, headTracked);
            var rightControllerTracked = ControllerTracked(OVRInput.Controller.RTouch, headTracked);
            m_leftRaySource = leftControllerTracked ? m_leftController : m_hands?.Left;
            m_rightRaySource = rightControllerTracked ? m_rightController : m_hands?.Right;
            m_leftSelectPressed = leftControllerTracked
                ? OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger)
                : m_hands?.LeftPressed == true;
            m_rightSelectPressed = rightControllerTracked
                ? OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger)
                : m_hands?.RightPressed == true;
        }

        private static bool ControllerTracked(OVRInput.Controller controller, bool headTracked) => headTracked &&
            OVRInput.IsControllerConnected(controller) && OVRInput.GetControllerPositionTracked(controller) &&
            OVRInput.GetControllerOrientationTracked(controller);

        private void SetButtonVisual(bool hovering, float elapsed)
        {
            if (m_playButtonRenderer != null)
            {
                m_playButtonRenderer.material.color = hovering
                    ? Color.cyan
                    : new Color(0.10f, 0.18f, 0.26f);
            }

            if (m_playButtonText != null)
            {
                m_playButtonText.text = hovering
                    ? $"Play trajectory\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0"
                    : "Play trajectory";
            }
        }

        private void SetUpdatePelvisButtonVisual(bool hovering, float elapsed)
        {
            if (m_updatePelvisButtonRenderer != null)
            {
                m_updatePelvisButtonRenderer.material.color = hovering
                    ? Color.cyan
                    : new Color(0.10f, 0.18f, 0.26f);
            }

            if (m_updatePelvisButtonText != null)
            {
                m_updatePelvisButtonText.text = hovering
                    ? $"Update pelvis\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0"
                    : "Update pelvis";
            }
        }

        private void UpdateStatusText()
        {
            var publisher = m_publisher == null
                ? "ZMQ: not started"
                : $"ZMQ: {(!m_robotPlaced ? "paused (alignment)" : m_publisher.IsReady ? "sending" : "off")} " +
                  $"seq={m_publisher.Sequence}";
            var ik = m_ikReceiver?.Status ?? "IK qpos: not started";
            var publisherError = string.IsNullOrEmpty(m_publisher?.LastError)
                ? ""
                : $"\n{m_publisher.LastError}";
            var publisherStall = m_publisher == null ? null : PublisherStallProblem(Time.unscaledTime);
            var publisherStallLine = string.IsNullOrEmpty(publisherStall) ? "" : $"\n{publisherStall}";
            var vive = m_viveTrackerReceiver?.GetStatusText(true) ?? "VIVE: not started";
            var viveLineBreak = vive.IndexOf('\n');
            if (viveLineBreak >= 0) vive = vive.Substring(0, viveLineBreak);
            var eeTx = "ZMQ EE TX: " +
                       (m_leftUmiEeWorld.HasValue ? "Left EE ready" : "Left EE waiting") + ", " +
                       (m_rightUmiEeWorld.HasValue ? "Right EE ready" : "Right EE waiting");
            var eeDistance = m_leftUmiEeWorld.HasValue && m_rightUmiEeWorld.HasValue
                ? $"UMI EE distance: {Vector3.Distance(m_leftUmiEeWorld.Value.position, m_rightUmiEeWorld.Value.position):F3} m"
                : "UMI EE distance: waiting for Left + Right";
            UpdateHealthText(publisherStall);
            SetStatus(
                $"{CoordinateCalibrationStatus()}\n" +
                $"{vive}\n" +
                $"{m_worldAnkerLockStatus}\n" +
                $"{m_umiEeStatus}\n" +
                $"{eeDistance}\n" +
                $"{eeTx}\n" +
                $"{m_robotPlacementStatus}\n" +
                $"Robot adjust: {m_robotPlacementAdjustment?.ModeName ?? "waiting"}/" +
                $"{m_robotPlacementAdjustment?.AxisName ?? "-"}\n" +
                $"{publisher}\n" +
                $"{ik}" +
                publisherError +
                publisherStallLine,
                false);
        }

        private void UpdateHealthText(string publisherStall)
        {
            if (m_healthText == null) return;
            var calibrated = CoordinateCalibrationRuntimeAlignment.TryGet(out _);
            string zmqState;
            string zmqColor;
            if (m_publisher == null)
            {
                zmqState = "NOT STARTED";
                zmqColor = "#ff5577";
            }
            else if (!m_publisher.IsReady || !string.IsNullOrEmpty(m_publisher.LastError) ||
                     !string.IsNullOrEmpty(publisherStall))
            {
                zmqState = !string.IsNullOrEmpty(publisherStall) ? "STALLED" :
                    !m_publisher.IsReady ? "ERROR" : "WAITING";
                zmqColor = "#ff5577";
            }
            else if (!m_robotPlaced || m_publisher.Sequence == 0)
            {
                zmqState = !m_robotPlaced ? "PAUSED" : "STARTING";
                zmqColor = "#ffcc44";
            }
            else
            {
                zmqState = $"SENDING  seq={m_publisher.Sequence}";
                zmqColor = "#44ff88";
            }

            var worldState = !calibrated ? "WAIT CALIBRATION" :
                m_worldAnkerLive ? "RECEIVED / FIXED" :
                m_fixedWorldAnkerWorld.HasValue ? "LAST RECEIVED / FIXED" : "MISSING";
            var worldColor = !calibrated || (!m_worldAnkerLive && m_fixedWorldAnkerWorld.HasValue)
                ? "#ffcc44" : m_worldAnkerLive ? "#44ff88" : "#ff5577";
            var leftState = !calibrated ? "WAIT CALIBRATION" :
                m_leftViveTrackerWorld.HasValue ? "RECEIVED" : "MISSING";
            var rightState = !calibrated ? "WAIT CALIBRATION" :
                m_rightViveTrackerWorld.HasValue ? "RECEIVED" : "MISSING";
            var leftColor = !calibrated ? "#ffcc44" :
                m_leftViveTrackerWorld.HasValue ? "#44ff88" : "#ff5577";
            var rightColor = !calibrated ? "#ffcc44" :
                m_rightViveTrackerWorld.HasValue ? "#44ff88" : "#ff5577";
            m_healthText.text = HealthLine("ZMQ", zmqState, zmqColor) + "\n" +
                                HealthLine("WORLD ANKER", worldState, worldColor) + "\n" +
                                HealthLine("LEFT UMI", leftState, leftColor) + "\n" +
                                HealthLine("RIGHT UMI", rightState, rightColor);
            m_healthText.gameObject.SetActive(true);
        }

        private static string HealthLine(string label, string state, string color) =>
            $"{label,-12} <color={color}><b>{state}</b></color>";

        private static string CoordinateCalibrationStatus()
        {
            if (!CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment))
                return "Coordinate: NOT APPLIED";
            var trim = alignment.RotationTrimDegrees;
            if (!alignment.HasRotationTrim)
                return "Coordinate: APPLIED | Trim: NOT SAVED";
            if (trim.sqrMagnitude < 0.000001f)
                return "Coordinate: APPLIED | Trim: LOADED [0.0, 0.0, 0.0] deg";
            return $"Coordinate: APPLIED | Trim: APPLIED " +
                   $"[{trim.x:+0.0;-0.0;0.0}, {trim.y:+0.0;-0.0;0.0}, {trim.z:+0.0;-0.0;0.0}] deg";
        }

        private void ObservePublisherSequence(long sequence, float now)
        {
            if (sequence == m_lastPublisherSequence) return;
            m_lastPublisherSequence = sequence;
            m_lastPublisherSequenceChangeAt = now;
        }

        private string PublisherStallProblem(float now)
        {
            if (m_lastPublisherSequence < 0 || now - m_lastPublisherSequenceChangeAt < PublisherStallSeconds)
                return null;
            return $"ZMQ: sending stalled at seq={m_lastPublisherSequence}";
        }

        private void SetStatus(string text, bool log = true)
        {
            if (m_statusText != null)
            {
                m_statusText.text = text;
                m_statusText.gameObject.SetActive(true);
            }

            if (log)
            {
                Debug.Log($"DataCollection: {text}");
            }
        }

        private static PoseValue RelativePose(Transform parent, Transform child)
        {
            var inverseParentRotation = Quaternion.Inverse(parent.rotation);
            return new PoseValue(
                inverseParentRotation * (child.position - parent.position),
                inverseParentRotation * child.rotation);
        }

        internal static Transform FindChild(Transform root, string name)
        {
            if (root == null)
            {
                return null;
            }

            if (root.name == name)
            {
                return root;
            }

            for (var i = 0; i < root.childCount; i++)
            {
                var found = FindChild(root.GetChild(i), name);
                if (found != null)
                {
                    return found;
                }
            }

            return null;
        }

        internal static void DisableArticulationSimulation(Transform root)
        {
            foreach (var body in root.GetComponentsInChildren<ArticulationBody>(true))
            {
                body.linearVelocity = Vector3.zero;
                body.angularVelocity = Vector3.zero;
                body.useGravity = false;
                body.enabled = false;
            }
        }

        internal static Dictionary<string, float> ParseQpos(string json)
        {
            var result = new Dictionary<string, float>();
            var qposMatch = Regex.Match(
                json ?? "",
                "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}",
                RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                return result;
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
                    result[match.Groups["name"].Value] = value;
                }
            }

            return result;
        }

        internal static IEnumerator LoadStreamingText(string relativePath, Action<string> onLoaded)
        {
            var path = $"{Application.streamingAssetsPath.TrimEnd('/', '\\')}/{relativePath}";
            if (path.Contains("://") || path.StartsWith("jar:", StringComparison.Ordinal))
            {
                using var request = UnityWebRequest.Get(path);
                yield return request.SendWebRequest();
                onLoaded(request.result == UnityWebRequest.Result.Success ? request.downloadHandler.text : null);
                yield break;
            }

            onLoaded(File.Exists(path) ? File.ReadAllText(path) : null);
        }

        private static string FormatVector(Vector3 value) =>
            $"[{value.x:F4}, {value.y:F4}, {value.z:F4}]";

        private static string FormatPose(PoseValue value) =>
            $"p={FormatVector(value.position)}, q=[{value.rotation.x:F4}, {value.rotation.y:F4}, " +
            $"{value.rotation.z:F4}, {value.rotation.w:F4}]";
    }
}
