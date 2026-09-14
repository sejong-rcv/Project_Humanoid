using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.Calibration2;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.RealTrajectorySend;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration1Trim;
using PassthroughCameraSamples.UMICalibration2;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;
using RobotPlacementAdjustmentService = PassthroughCameraSamples.RobotPlacement.RobotPlacementAdjustmentService;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    [MetaCodeSample("PassthroughCameraApiSamples-HmdIgrisTrajectory")]
    public sealed class HmdIgrisTrajectoryManager : MonoBehaviour
    {
        private const string RobotId = "igris_c";
        private const float HoverSeconds = 3f;
        private const float RayDistanceMeters = 5f;
        private const int RobotPreviewLayer = 29;
        private const int RobotPreviewOverlayLayer = 28;
        private const float EeAxisLengthMeters = 0.14f;

        [SerializeField] private TextAsset m_jointTrajectoryAsset;
        [SerializeField] private float m_pelvisWorldHeightMeters = 0.86f;
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private string m_ikQposBindAddress = "tcp://*:5558";
        [SerializeField] private string m_viveTrackerEndpoint = "tcp://223.195.39.197:5555";
        [SerializeField, Min(0.1f)] private float m_viveTrackerTimeoutSeconds = 1f;
        [SerializeField] private float m_robotRotationAdjustDegreesPerSecond = 2f;
        [SerializeField] private float m_robotTranslationAdjustMetersPerSecond = 0.005f;

        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private Transform m_leftRaySource;
        private Transform m_rightRaySource;
        private TrackerMarkerHandInput m_hands;
        private bool m_leftSelectPressed;
        private bool m_rightSelectPressed;
        private Transform m_robotRoot;
        private Transform m_robotBase;
        private Transform m_robotPelvis;
        private Transform m_robotHead;
        private Transform m_robotLeftWrist;
        private Transform m_robotRightWrist;
        private PoseValue m_rootToPelvis;
        private PoseValue m_zmqRobotBasePose;
        private bool m_ready;
        private PoseOnlyZmqPublisher m_publisher;
        private IgrisRealtimeIkReceiver m_ikReceiver;
        private ViveTrackerStatusReceiver m_viveTrackerReceiver;
        private ViveTrackerVisualization m_viveTrackerVisualization;
        private ViveTrackerVisualization m_robotMountedTrackerVisualization;
        private UmiTrackerMarkerCalibrationRecord m_leftUmiCalibration;
        private UmiTrackerMarkerCalibrationRecord m_rightUmiCalibration;
        private Pose? m_leftUmiEeWorld;
        private Pose? m_rightUmiEeWorld;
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
        private TextMesh m_statusText;
        private Camera m_robotPreviewCamera;
        private RenderTexture m_robotPreviewTexture;
        private LineRenderer[] m_targetLeftEeAxes;
        private LineRenderer[] m_targetRightEeAxes;
        private LineRenderer[] m_worldOriginAxes;
        private LineRenderer[] m_robotLeftWristAxes;
        private LineRenderer[] m_robotRightWristAxes;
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

        private string RobotPlacementRoot => Path.Combine(Application.persistentDataPath, "HmdIgrisTrajectory");
        private string UmiCalibration1TrimRoot => Path.Combine(Application.persistentDataPath,
            UmiCalibration1TrimStore.DirectoryName);

        private IEnumerator Start()
        {
            if (OVRManager.instance != null)
            {
                OVRManager.instance.AllowRecenter = false;
            }

            ResolveRigTransforms();
            if (m_head == null)
            {
                Debug.LogError("HmdIgrisTrajectory: CenterEyeAnchor is missing.");
                yield break;
            }

            m_hands = new TrackerMarkerHandInput(m_head);
            CreateHeadLockedUi();
            m_rawCameraAccess = FindFirstObjectByType<PassthroughCameraAccess>();
            m_rawCameraTrackerOverlay = new ViveTrackerCameraOverlay(transform);
            SetStatus("Loading IGRIS-C home pose...");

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
            DisableArticulationSimulation(m_robotRoot);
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
            m_robotLeftWrist = EnsureEndEffectorLink(m_robotRoot, "end_effector_left",
                "l_hand_dc15_a01_horn_dummy_2");
            m_robotRightWrist = EnsureEndEffectorLink(m_robotRoot, "end_effector_right",
                "r_hand_dc15_a01_horn_dummy_2");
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
            m_robotPlacementAdjustment = new RobotPlacementAdjustmentService(true,
                m_robotRotationAdjustDegreesPerSecond, m_robotTranslationAdjustMetersPerSecond);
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
            LoadUmiCalibration1();
            StartViveTracking();
            m_ready = true;
            Debug.Log(
                $"HmdIgrisTrajectory ready: {fkStatus}, " +
                $"pelvis world Y={m_pelvisWorldHeightMeters:F3} m, " +
                $"marker-relative robot placement, {publisherStatus}, {ikStatus}");
            UpdateStatusText();
        }

        private void Update()
        {
            UpdateRayInput();
            UpdateHover();
            UpdatePelvisPlacementHover();
            UpdateRawCameraHover();
            RefreshRawCameraPreview();
            UpdateRobotPlacementAdjustment();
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
            m_publisher?.Update(m_zmqRobotBasePose, hmdPose, m_leftUmiEeWorld, m_rightUmiEeWorld);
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

        private void LoadUmiCalibration1()
        {
            if (UmiCalibration1Loader.TryLoad(Resources.Load<TextAsset>(UmiCalibration1Loader.ResourcePath),
                    out var right, out var left, out var status))
            {
                var trimLoaded = UmiCalibration1TrimStore.TryLoad(UmiCalibration1TrimRoot,
                    out var trims, out var trimStatus);
                m_rightUmiCalibration = UmiCalibration1TrimStore.Apply(right, trims.Right);
                m_leftUmiCalibration = UmiCalibration1TrimStore.Apply(left, trims.Left);
                m_leftUmiEeWorld = null;
                m_rightUmiEeWorld = null;
                m_umiCalibrationSource = trimLoaded ? "Calibration1+saved trim" : "Calibration1/no trim";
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
            TrackerMarkerRuntimeAlignment.ObserveStream(frame);
            var applied = TrackerMarkerRuntimeAlignment.TryGet(out var alignment);
            m_viveTrackerVisualization?.Update(headTracked ? frame : null,
                applied ? alignment.WorldFromSteamVr : (Pose?)null, true);
            m_viveTrackerVisualization?.SetLabelsVisible(!m_rawCameraVisible);
            m_leftUmiEeWorld = null;
            m_rightUmiEeWorld = null;
            if (!applied || !headTracked)
            {
                UpdateRawCameraTrackerOverlay(frame,
                    applied ? alignment.WorldFromSteamVr : (Pose?)null, headTracked);
                m_umiEeStatus = applied ? $"UMI EE [{m_umiCalibrationSource}]: Quest tracking unavailable" :
                    $"UMI EE [{m_umiCalibrationSource}]: Coordinate Calibration session not applied";
                m_robotPlaced = false;
                if (m_robotRoot != null) m_robotRoot.gameObject.SetActive(false);
                m_robotMountedTrackerVisualization?.Hide();
                UpdatePoseAxes(m_robotLeftWristAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_robotRightWristAxes, false, PoseValue.Identity);
                UpdatePoseAxes(m_pelvisAxes, false, PoseValue.Identity);
                UpdatePoseLabel(m_pelvisLabel, false, PoseValue.Identity);
                return;
            }

            var leftResolved = UmiTrackerMarkerPoseResolver.TryResolveWorldEe(frame, alignment,
                m_leftUmiCalibration, out var leftEe);
            var rightResolved = UmiTrackerMarkerPoseResolver.TryResolveWorldEe(frame, alignment,
                m_rightUmiCalibration, out var rightEe);
            if (leftResolved) m_leftUmiEeWorld = leftEe;
            if (rightResolved) m_rightUmiEeWorld = rightEe;
            UpdateRawCameraTrackerOverlay(frame, alignment.WorldFromSteamVr, headTracked);
            m_umiEeStatus = $"UMI EE [{m_umiCalibrationSource}]: " +
                            (leftResolved ? "LeftUMI applied" : "LeftUMI waiting") + ", " +
                            (rightResolved ? "RightUMI applied" : "RightUMI waiting");
            if (!m_robotPlaced) PlaceRobotFromCalibration();
        }

        private void ResolveRigTransforms()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
        }

        private void PlaceRobotFromCalibration()
        {
            m_robotPlaced = false;
            if (m_robotRoot == null) return;
            if (!TrackerMarkerRuntimeAlignment.TryGet(out var alignment) ||
                !TryGetMarkerPelvisPose(alignment.WorldMarker, m_pelvisWorldHeightMeters, out var pelvis))
            {
                m_robotPlacementStatus = "robot placement: waiting for Coordinate Calibration marker";
                m_robotRoot.gameObject.SetActive(false);
                return;
            }
            m_currentWorldMarker = alignment.WorldMarker;
            m_defaultWorldPelvis = new PoseValue(pelvis.position, pelvis.rotation);
            var worldPelvis = m_defaultWorldPelvis;
            if (HmdIgrisRobotPlacementStore.TryLoad(RobotPlacementRoot, out var markerFromPelvis,
                    out m_robotPlacementStatus))
            {
                var saved = HmdViveHandEyeSolver.Compose(m_currentWorldMarker, markerFromPelvis);
                worldPelvis = new PoseValue(saved.position, saved.rotation);
            }
            ApplyPelvisPose(worldPelvis);
            m_robotPlacementAdjustment?.Initialize(PlacementPose(m_defaultWorldPelvis), PlacementPose(worldPelvis));
        }

        private void ApplyPelvisPose(PoseValue worldPelvis)
        {
            var worldRoot = PoseValue.Compose(worldPelvis, PoseValue.Inverse(m_rootToPelvis));
            m_robotRoot.SetPositionAndRotation(worldRoot.position, worldRoot.rotation);
            m_robotRoot.gameObject.SetActive(true);
            m_zmqRobotBasePose = new PoseValue(m_robotBase.position, m_robotBase.rotation);
            m_robotPlaced = true;
        }

        private void UpdateRobotPlacementAdjustment()
        {
            if (!m_ready || !m_robotPlaced || m_robotPlacementAdjustment == null) return;
            var update = m_robotPlacementAdjustment.Poll(PlacementPose(m_defaultWorldPelvis));
            if (update.resetRequested)
            {
                try
                {
                    HmdIgrisRobotPlacementStore.Delete(RobotPlacementRoot);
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
                    new Pose(adjustedPose.position, adjustedPose.rotation));
                HmdIgrisRobotPlacementStore.Save(RobotPlacementRoot, markerFromPelvis);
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
            if (!TrackerMarkerPoseUtility.Finite(marker) || float.IsNaN(height) || float.IsInfinity(height)) return false;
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
            CreateHeadButton("RawCameraButton", "Raw camera: OFF",
                new Vector3(0.40f, 0.04f, 0.80f), out m_rawCameraButtonCollider,
                out m_rawCameraButtonRenderer, out m_rawCameraButtonText);
            CreateRawCameraPreview();

            var status = new GameObject("HmdIgrisTrajectoryStatus");
            status.transform.SetParent(m_head, false);
            status.transform.localPosition = new Vector3(-0.36f, 0.13f, 0.80f);
            status.transform.localScale = Vector3.one * 0.0060f;
            m_statusText = status.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 36;
            m_statusText.color = Color.white;
            SetRawCameraButtonVisual(false, 0f);
        }

        private void CreateRawCameraPreview()
        {
            var canvasObject = new GameObject("HmdIgrisRawCameraPreview");
            canvasObject.layer = 5;
            canvasObject.transform.SetParent(m_head, false);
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

            var imageObject = new GameObject("HmdIgrisRawCameraImage");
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

            var overlayObject = new GameObject("HmdIgrisRawCameraTrackerOverlay");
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

            var waitingObject = new GameObject("HmdIgrisRawCameraWaiting");
            waitingObject.transform.SetParent(m_head, false);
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
            button.transform.SetParent(m_head, false);
            button.transform.localPosition = position;
            button.transform.localScale = new Vector3(0.26f, 0.065f, 0.012f);
            buttonCollider = button.GetComponent<Collider>();
            buttonRenderer = button.GetComponent<Renderer>();
            var label = new GameObject(name + "Label");
            label.transform.SetParent(m_head, false);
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
            canvasObject.transform.SetParent(m_head, false);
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

        private void UpdateRobotPreviewAxes()
        {
            UpdatePoseAxes(m_worldOriginAxes, true, PoseValue.Identity);
            UpdateEeAxes(m_hmdAxes, m_head);
            UpdateEeAxes(m_pelvisAxes, m_robotPelvis);
            UpdateEeAxes(m_robotLeftWristAxes, m_robotLeftWrist);
            UpdateEeAxes(m_robotRightWristAxes, m_robotRightWrist);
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
                UmiTrackerMarkerPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotRightWrist.position, m_robotRightWrist.rotation),
                    m_rightUmiCalibration,
                    out var rightTracker))
            {
                mountedTrackers.Add("Robot-mounted RightUMI", rightTracker);
            }
            if (m_robotLeftWrist != null &&
                UmiTrackerMarkerPoseResolver.TryResolveWorldTrackerFromEe(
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
            out TrackerMarkerCameraProjection projection)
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
            projection = new TrackerMarkerCameraProjection(camera.GetCameraPose(), resolution,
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
                $"HmdIgrisTrajectory: marker placement applied={m_robotPlaced}; " +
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
                : $"ZMQ: {(!m_robotPlaced ? "paused (alignment)" : m_publisher.IsReady ? "sending" : "off")} seq={m_publisher.Sequence}";
            var ik = m_ikReceiver?.Status ?? "IK qpos: not started";
            var publisherError = string.IsNullOrEmpty(m_publisher?.LastError)
                ? ""
                : $"\n{m_publisher.LastError}";
            var vive = m_viveTrackerReceiver?.GetStatusText(true) ?? "VIVE: not started";
            var viveLineBreak = vive.IndexOf('\n');
            if (viveLineBreak >= 0) vive = vive.Substring(0, viveLineBreak);
            SetStatus(
                $"{CoordinateCalibrationStatus()}\n" +
                $"{vive}\n" +
                $"{m_umiEeStatus}\n" +
                $"{m_robotPlacementStatus}\n" +
                $"Robot adjust: {m_robotPlacementAdjustment?.ModeName ?? "waiting"}/" +
                $"{m_robotPlacementAdjustment?.AxisName ?? "-"}\n" +
                $"{publisher}\n" +
                $"{ik}" +
                publisherError,
                false);
        }

        private static string CoordinateCalibrationStatus()
        {
            if (!TrackerMarkerRuntimeAlignment.TryGet(out var alignment))
                return "Coordinate: NOT APPLIED";
            var trim = alignment.RotationTrimDegrees;
            if (!alignment.HasRotationTrim)
                return "Coordinate: APPLIED | Trim: NOT SAVED";
            if (trim.sqrMagnitude < 0.000001f)
                return "Coordinate: APPLIED | Trim: LOADED [0.0, 0.0, 0.0] deg";
            return $"Coordinate: APPLIED | Trim: APPLIED " +
                   $"[{trim.x:+0.0;-0.0;0.0}, {trim.y:+0.0;-0.0;0.0}, {trim.z:+0.0;-0.0;0.0}] deg";
        }

        private void SetStatus(string text, bool log = true)
        {
            if (m_statusText != null)
            {
                m_statusText.text = text;
            }

            if (log)
            {
                Debug.Log($"HmdIgrisTrajectory: {text}");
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
