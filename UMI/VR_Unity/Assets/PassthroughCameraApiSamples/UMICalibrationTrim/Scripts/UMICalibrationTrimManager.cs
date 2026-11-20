using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using NetMQ;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.StartScene;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.UMICalibrationTrim
{
    public sealed partial class UMICalibrationTrimManager : MonoBehaviour
    {
        public static readonly string[] ButtonTitles =
        {
            "Target: RightUMI", "Mode: Rotation", "Axis: X",
            "Step: 0.1 deg", "Adjust -0.1 deg", "Adjust +0.1 deg",
            "Reset target trim", "Save both trims",
            "Auto left capture", "Auto right capture", "Auto calibrate"
        };

        private enum TrimTarget { RightUMI, LeftUMI, Auto }

        private const float RotationStepDegrees = 0.1f;
        private const float TranslationStepMeters = 0.0001f;
        private const float CoarseStepMultiplier = 10f;
        private const float EeAxisLengthMeters = 0.14f;
        private const string RobotId = "igris_c";
        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.191:5555";
        [SerializeField, Min(0.1f)] private float m_trackerTimeoutSeconds = 1f;
        [SerializeField] private float m_pelvisWorldHeightMeters = 0.86f;
        [SerializeField, Tooltip("Hide on-screen logs and buttons while keeping robot and tracker visualizations.")]
        private bool m_hideLogsAndButtons;
        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private MarkerBoardCalibrationHandInput m_hands;
        private MarkerBoardCalibrationCamera m_camera;
        private ViveTrackerCameraOverlay m_cameraOverlay;
        private Pose? m_previewWorldFromSteamVr;
        private Pose? m_leftEeWorld;
        private Pose? m_rightEeWorld;
        private HmdViveCalibrationView m_view;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_trackerPreview;
        private ViveTrackerVisualization m_robotMountedTrackerPreview;
        private Transform m_robotRoot;
        private Transform m_robotPelvis;
        private Transform m_robotLeftEe;
        private Transform m_robotRightEe;
        private LineRenderer[] m_robotLeftEeAxes;
        private LineRenderer[] m_robotRightEeAxes;
        private LineRenderer[] m_leftResolvedEeAxes;
        private LineRenderer[] m_rightResolvedEeAxes;
        private ViveTrackerStatusFrame m_frame;
        private UmiMarkerCalibrationRecord m_rightBase;
        private UmiMarkerCalibrationRecord m_leftBase;
        private UmiMarkerCalibrationRecord m_rightAdjusted;
        private UmiMarkerCalibrationRecord m_leftAdjusted;
        private Pose? m_fixedWorldAnkerWorld;
        private Pose? m_lastWorldAnkerSteamVr;
        private string m_fixedWorldAnkerSerial;
        private string m_worldAnkerLockStatus = "WorldAnker lock: waiting for first valid pose";
        private UmiCalibrationTrimSet m_trims = new UmiCalibrationTrimSet();
        private string m_baseStatus = "UMI Calibration Trim: not loaded";
        private string m_trimStatus = "UMI Calibration Trim: NOT SAVED";
        private string m_resolvedEeStatus = "UMI Calibration Trim EE axes: waiting";
        private string m_actionStatus = "Ready";
        private TrimTarget m_target;
        private bool m_rotationMode = true;
        private bool m_coarseStep;
        private bool m_dirty;
        private bool m_headTracked;
        private bool m_stopped;
        private int m_axis;
        private float m_nextStatus;

        private string RootPath => Path.Combine(Application.persistentDataPath,
            UmiCalibrationTrimStore.DirectoryName);

        private IEnumerator Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null)
            {
                Debug.LogError("UMI Calibration Trim: CenterEyeAnchor missing.");
                yield break;
            }
            m_view = new HmdViveCalibrationView(m_head, ButtonTitles, "UMICalibrationTrimUI",
                0.06f, 0.12f, true, true, statusTextScale: 0.0072f,
                statusShader: Resources.Load<Shader>("UMICalibrationTrim/StatusText"));
            m_view.RequireSelection = true;
            m_view.SetControllerActions(9, 8, 10, 0);
            m_view.Clicked += HandleAction;
            ConfigureSavedArtifacts();
            ApplyUiVisibility();
            m_hands = new MarkerBoardCalibrationHandInput(m_head);
            m_camera = new MarkerBoardCalibrationCamera(transform, true, false);
            m_cameraOverlay = new ViveTrackerCameraOverlay(transform);
            m_trackerPreview = new ViveTrackerVisualization(transform, m_head);
            m_robotMountedTrackerPreview = new ViveTrackerVisualization(transform, m_head);
            CreateResolvedEeAxes();
            LoadCalibrations();
            yield return LoadRobotAtHmdPose();
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, m_trackerTimeoutSeconds);
            m_receiver.Start();
            RefreshButtonTitles();
            if (OVRManager.instance != null) OVRManager.instance.AllowRecenter = false;
        }

        private void Update()
        {
            if (!m_stopped && m_view != null && OVRInput.GetDown(OVRInput.Button.Start))
                SceneManager.LoadScene("StartScene");
        }

        private void LateUpdate()
        {
            if (m_stopped || m_receiver == null) return;
            m_headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            m_receiver.TryGetLatestFrame(out m_frame);
            if (m_view.CameraPreviewVisible) m_camera.Update();
            m_view.SetCameraPreview(m_camera.PreviewTexture);
            UpdatePreview();
            UpdateRobotVisualization();
            var leftTracked = ControllerTracked(OVRInput.Controller.LTouch);
            var rightTracked = ControllerTracked(OVRInput.Controller.RTouch);
            m_view.UpdateControllers(m_leftController, leftTracked, m_rightController, rightTracked);
            m_hands.Update(m_headTracked);
            m_view.Poll(leftTracked ? m_leftController : m_hands.Left,
                rightTracked ? m_rightController : m_hands.Right, !leftTracked, !rightTracked,
                leftTracked ? OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger) : m_hands.LeftPressed,
                rightTracked ? OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger) : m_hands.RightPressed);
            if (rightTracked && m_view.Artifacts?.BlocksSceneInput != true)
            {
                HandleThumbstickAdjustment(
                    OVRInput.GetDown(OVRInput.RawButton.RThumbstickLeft),
                    OVRInput.GetDown(OVRInput.RawButton.RThumbstickRight));
            }
            if (Time.unscaledTime >= m_nextStatus)
            {
                m_nextStatus = Time.unscaledTime + 0.1f;
                UpdateStatus();
            }
        }

        private bool ControllerTracked(OVRInput.Controller controller) => m_headTracked &&
            OVRInput.IsControllerConnected(controller) && OVRInput.GetControllerPositionTracked(controller) &&
            OVRInput.GetControllerOrientationTracked(controller);

        private void LoadCalibrations()
        {
            if (!UmiCalibrationTrimBaseLoader.TryLoad(Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath),
                    out m_rightBase, out m_leftBase, out m_baseStatus)) return;
            if (!UmiCalibrationTrimStore.TryLoad(RootPath, out m_trims, out m_trimStatus) &&
                !SceneArtifactSelection.AllowsDefault(RootPath, UmiCalibrationTrimStore.FileName))
            {
                m_rightAdjusted = m_leftAdjusted = null;
                m_actionStatus = "Saved trim unavailable";
                return;
            }
            ApplyTrims();
        }

        private void ReloadSavedTrims()
        {
            LoadCalibrations();
            m_autoLeftTracker = m_autoRightTracker = null;
            m_autoCaptureAlignment = null;
            m_dirty = false;
            m_actionStatus = "Saved trims loaded";
            RefreshButtonTitles();
        }

        private void ConfigureSavedArtifacts()
        {
            var savedTrims = SceneArtifactCatalog.Trim(RootPath, ReloadSavedTrims);
            savedTrims.Notice = () => m_dirty ? "Unsaved preview edits will be replaced when you load a result." : null;
            m_view.ConfigureSavedArtifacts("UMI Calibration Trim", savedTrims);
        }

        private void ApplyUiVisibility()
        {
            var visible = !m_hideLogsAndButtons;
            m_view.SetLogsAndButtonsVisible(visible);
            foreach (var root in gameObject.scene.GetRootGameObjects())
                foreach (var returnUi in root.GetComponentsInChildren<ReturnToStartScene>(true))
                    returnUi.SetUiVisible(visible);
        }

        private void ApplyTrims()
        {
            if (m_rightBase == null || m_leftBase == null) return;
            m_rightAdjusted = UmiCalibrationTrimStore.Apply(m_rightBase, m_trims.Right);
            m_leftAdjusted = UmiCalibrationTrimStore.Apply(m_leftBase, m_trims.Left);
            UpdateRobotVisualization();
            if (m_trackerPreview != null && m_view != null) UpdatePreview();
        }

        private IEnumerator LoadRobotAtHmdPose()
        {
            RobotProfile profile = null;
            yield return RobotProfileService.LoadById(RobotId, loaded => profile = loaded);
            if (profile == null)
            {
                m_actionStatus = "IGRIS-C profile not found";
                yield break;
            }

            string qposText = null;
            string urdfText = null;
            yield return DataCollectionManager.LoadStreamingText(
                profile.qpos_streaming_relative_path, text => qposText = text);
            yield return DataCollectionManager.LoadStreamingText(
                profile.urdf_streaming_relative_path, text => urdfText = text);
            var qpos = DataCollectionManager.ParseQpos(qposText);
            var prefab = Resources.Load<GameObject>($"Robots/{RobotId}");
            if (!CreateRobotAtHmdPose(prefab, urdfText, qpos))
            {
                m_actionStatus = "IGRIS-C HOME robot load failed";
            }
        }

        private bool CreateRobotAtHmdPose(GameObject prefab, string urdfText,
            Dictionary<string, float> qpos)
        {
            if (prefab == null || string.IsNullOrWhiteSpace(urdfText) || qpos == null || qpos.Count == 0)
            {
                return false;
            }

            m_robotRoot = Instantiate(prefab).transform;
            m_robotRoot.name = RobotId;
            m_robotRoot.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            DataCollectionManager.DisableArticulationSimulation(m_robotRoot);
            m_robotLeftEe = DataCollectionManager.EnsureEndEffectorLink(m_robotRoot,
                "end_effector_left", "l_hand_dc15_a01_horn_dummy_2");
            m_robotRightEe = DataCollectionManager.EnsureEndEffectorLink(m_robotRoot,
                "end_effector_right", "r_hand_dc15_a01_horn_dummy_2");
            if (!RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                    m_robotRoot, urdfText, qpos, out _, out _))
            {
                Destroy(m_robotRoot.gameObject);
                m_robotRoot = null;
                return false;
            }

            m_robotPelvis = DataCollectionManager.FindChild(m_robotRoot, "pelvis");
            if (m_robotLeftEe == null || m_robotRightEe == null || m_robotPelvis == null ||
                !PlaceRobotAtHmdPose())
            {
                Destroy(m_robotRoot.gameObject);
                m_robotRoot = null;
                return false;
            }

            m_robotLeftEeAxes = CreatePoseAxes("RobotLeftEndEffector");
            m_robotRightEeAxes = CreatePoseAxes("RobotRightEndEffector");
            if (m_robotMountedTrackerPreview == null)
            {
                m_robotMountedTrackerPreview = new ViveTrackerVisualization(transform, m_head);
            }
            UpdateRobotVisualization();
            return true;
        }

        private bool PlaceRobotAtHmdPose()
        {
            if (m_head == null || m_robotRoot == null || m_robotPelvis == null) return false;
            var forward = Vector3.ProjectOnPlane(m_head.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f) forward = Vector3.forward;
            var pelvisRotation = Quaternion.LookRotation(forward.normalized, Vector3.up);
            var pelvisPosition = new Vector3(
                m_head.position.x,
                m_pelvisWorldHeightMeters,
                m_head.position.z);
            var inverseRootRotation = Quaternion.Inverse(m_robotRoot.rotation);
            var rootFromPelvis = new Pose(
                inverseRootRotation * (m_robotPelvis.position - m_robotRoot.position),
                inverseRootRotation * m_robotPelvis.rotation);
            var worldRoot = HmdViveHandEyeSolver.Compose(
                new Pose(pelvisPosition, pelvisRotation),
                HmdViveHandEyeSolver.Inverse(rootFromPelvis));
            m_robotRoot.SetPositionAndRotation(worldRoot.position, worldRoot.rotation);
            return true;
        }

        private void UpdateRobotVisualization()
        {
            UpdatePoseAxes(m_robotLeftEeAxes, m_robotLeftEe);
            UpdatePoseAxes(m_robotRightEeAxes, m_robotRightEe);
            var poses = new Dictionary<string, Pose>();
            if (m_robotRightEe != null &&
                UmiMarkerCalibrationPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotRightEe.position, m_robotRightEe.rotation),
                    m_rightAdjusted,
                    out var rightTracker))
            {
                poses.Add("Robot-mounted RightUMI", rightTracker);
            }
            if (m_robotLeftEe != null &&
                UmiMarkerCalibrationPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotLeftEe.position, m_robotLeftEe.rotation),
                    m_leftAdjusted,
                    out var leftTracker))
            {
                poses.Add("Robot-mounted LeftUMI", leftTracker);
            }
            m_robotMountedTrackerPreview?.UpdateWorldPoses(poses, "Robot EE-mounted UMI tracker");
        }

        private LineRenderer[] CreatePoseAxes(string name)
        {
            return new[]
            {
                CreatePoseAxis(name + " +X", Color.red),
                CreatePoseAxis(name + " +Y", Color.green),
                CreatePoseAxis(name + " +Z", Color.blue)
            };
        }

        private void CreateResolvedEeAxes()
        {
            if (m_leftResolvedEeAxes == null)
                m_leftResolvedEeAxes = CreatePoseAxes("ResolvedLeftEndEffector");
            if (m_rightResolvedEeAxes == null)
                m_rightResolvedEeAxes = CreatePoseAxes("ResolvedRightEndEffector");
        }

        private void UpdateResolvedEePreview(Pose? rightEe, Pose? leftEe)
        {
            UpdatePoseAxes(m_rightResolvedEeAxes, rightEe);
            UpdatePoseAxes(m_leftResolvedEeAxes, leftEe);
            var count = (rightEe.HasValue ? 1 : 0) + (leftEe.HasValue ? 1 : 0);
            m_resolvedEeStatus = count == 0
                ? "EE axes: waiting"
                : $"EE axes: {count} ACTIVE";
            if (!rightEe.HasValue || !leftEe.HasValue)
            {
                m_resolvedEeStatus += "\nEE comparison: waiting for Left + Right";
                return;
            }

            var right = rightEe.Value;
            var left = leftEe.Value;
            var xAngle = Vector3.Angle(right.rotation * Vector3.right, left.rotation * Vector3.right);
            var yAngle = Vector3.Angle(right.rotation * Vector3.up, left.rotation * Vector3.up);
            var zAngle = Vector3.Angle(right.rotation * Vector3.forward, left.rotation * Vector3.forward);
            var distance = Vector3.Distance(right.position, left.position);
            m_resolvedEeStatus += "\nEE axis angles (deg):" +
                                  $"\nX {xAngle:F1}  Y {yAngle:F1}  Z {zAngle:F1}" +
                                  $"\nEE distance: {distance:F3} m ({distance * 1000f:F3} mm)";
        }

        private LineRenderer CreatePoseAxis(string name, Color color)
        {
            var axisObject = new GameObject(name);
            axisObject.transform.SetParent(transform, false);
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

        private static void UpdatePoseAxes(LineRenderer[] axes, Transform pose)
        {
            if (axes == null) return;
            foreach (var axis in axes) axis.positionCount = pose == null ? 0 : 2;
            if (pose == null) return;
            axes[0].SetPosition(0, pose.position);
            axes[0].SetPosition(1, pose.position + pose.right * EeAxisLengthMeters);
            axes[1].SetPosition(0, pose.position);
            axes[1].SetPosition(1, pose.position + pose.up * EeAxisLengthMeters);
            axes[2].SetPosition(0, pose.position);
            axes[2].SetPosition(1, pose.position + pose.forward * EeAxisLengthMeters);
        }

        private static void UpdatePoseAxes(LineRenderer[] axes, Pose? pose)
        {
            if (axes == null) return;
            foreach (var axis in axes) axis.positionCount = pose.HasValue ? 2 : 0;
            if (!pose.HasValue) return;
            var value = pose.Value;
            axes[0].SetPosition(0, value.position);
            axes[0].SetPosition(1, value.position + value.rotation * Vector3.right * EeAxisLengthMeters);
            axes[1].SetPosition(0, value.position);
            axes[1].SetPosition(1, value.position + value.rotation * Vector3.up * EeAxisLengthMeters);
            axes[2].SetPosition(0, value.position);
            axes[2].SetPosition(1, value.position + value.rotation * Vector3.forward * EeAxisLengthMeters);
        }

        private void HandleAction(int action)
        {
            if (m_target == TrimTarget.Auto && action >= 1 && action <= 6) return;
            if (action == 0)
            {
                m_target = (TrimTarget)(((int)m_target + 1) % 3);
                m_actionStatus = "Target selected: " + m_target;
            }
            else if (action == 1)
            {
                m_rotationMode = !m_rotationMode;
                m_actionStatus = "Mode selected: " + (m_rotationMode ? "Rotation" : "Translation");
            }
            else if (action == 2)
            {
                m_axis = (m_axis + 1) % 3;
                m_actionStatus = "Axis selected: " + AxisName();
            }
            else if (action == 3)
            {
                m_coarseStep = !m_coarseStep;
                m_actionStatus = "Step selected: " + StepTitle();
            }
            else if (action == 4 || action == 5) Adjust(action == 4 ? -1f : 1f, m_coarseStep);
            else if (action == 6) ResetTarget();
            else if (action == 7) Save();
            else if (action == 8 || action == 9) CaptureAutoTracker(action == 9);
            else if (action == 10 && AutoCalibrate()) Save();
            RefreshButtonTitles();
        }

        private void HandleThumbstickAdjustment(bool decrease, bool increase)
        {
            if (m_target == TrimTarget.Auto || decrease == increase) return;
            Adjust(decrease ? -1f : 1f, m_coarseStep);
            RefreshButtonTitles();
        }

        private void Adjust(float direction, bool coarse)
        {
            var trim = CurrentTrim();
            var axis = Axis();
            var multiplier = coarse ? CoarseStepMultiplier : 1f;
            if (m_rotationMode)
            {
                var value = trim.RotationDegrees + axis * (RotationStepDegrees * multiplier * direction);
                value[m_axis] = Mathf.Clamp(value[m_axis],
                    -Mathf.Max(45f, Mathf.Abs(trim.RotationDegrees[m_axis])),
                    Mathf.Max(45f, Mathf.Abs(trim.RotationDegrees[m_axis])));
                trim.RotationDegrees = value;
            }
            else
            {
                var value = trim.TranslationMeters + axis * (TranslationStepMeters * multiplier * direction);
                value[m_axis] = Mathf.Clamp(value[m_axis],
                    -Mathf.Max(0.25f, Mathf.Abs(trim.TranslationMeters[m_axis])),
                    Mathf.Max(0.25f, Mathf.Abs(trim.TranslationMeters[m_axis])));
                trim.TranslationMeters = value;
            }
            m_dirty = true;
            m_actionStatus = $"{m_target} {AxisName()} {(direction < 0f ? "-" : "+")}{StepTitle()} (unsaved)";
            ApplyTrims();
        }

        private void ResetTarget()
        {
            var trim = CurrentTrim();
            trim.TranslationMeters = Vector3.zero;
            trim.RotationDegrees = Vector3.zero;
            m_dirty = true;
            m_actionStatus = m_target + " trim reset (unsaved)";
            ApplyTrims();
        }

        private void Save()
        {
            try
            {
                UmiCalibrationTrimStore.Save(RootPath, m_trims);
                m_dirty = false;
                m_trimStatus = "UMI Calibration Trim: SAVED";
                m_actionStatus = "Both trims saved";
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is ArgumentException)
            {
                m_actionStatus = "SAVE FAILED: " + error.GetType().Name;
            }
        }

        private void UpdatePreview()
        {
            m_previewWorldFromSteamVr = null;
            m_rightEeWorld = null;
            m_leftEeWorld = null;
            CoordinateCalibrationRuntimeAlignment.ObserveStream(m_frame);
            InvalidateAutoCapturesIfNeeded();
            var aligned = CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment) && m_headTracked;
            m_trackerPreview.SetLabelsVisible(!m_view.CameraPreviewVisible);
            if (!aligned)
            {
                m_trackerPreview.Update(null, null, true);
                UpdateResolvedEePreview(null, null);
                HideRawCameraOverlay();
                return;
            }

            if (!TryResolveLockedWorldFromSteamVr(m_frame, alignment, out var lockedWorldFromSteamVr))
            {
                m_trackerPreview.Update(null, null, true);
                UpdateResolvedEePreview(null, null);
                HideRawCameraOverlay();
                return;
            }

            m_previewWorldFromSteamVr = lockedWorldFromSteamVr;
            m_trackerPreview.Update(m_frame, lockedWorldFromSteamVr, true);
            if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                    m_frame, lockedWorldFromSteamVr, m_rightAdjusted, out var resolvedRight))
                m_rightEeWorld = resolvedRight;
            if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                    m_frame, lockedWorldFromSteamVr, m_leftAdjusted, out var resolvedLeft))
                m_leftEeWorld = resolvedLeft;
            UpdateResolvedEePreview(m_rightEeWorld, m_leftEeWorld);
            UpdateRawCameraOverlay();
        }

        private void UpdateRawCameraOverlay()
        {
            if (m_view == null || !m_view.CameraPreviewVisible || m_camera == null ||
                !m_camera.TryGetProjection(out var projection))
            {
                HideRawCameraOverlay();
                return;
            }
            RenderRawCameraOverlay(projection);
        }

        private void RenderRawCameraOverlay(MarkerBoardCalibrationCameraProjection projection)
        {
            if (m_cameraOverlay == null || m_view == null || !m_view.CameraPreviewVisible ||
                !m_headTracked || !m_previewWorldFromSteamVr.HasValue)
            {
                HideRawCameraOverlay();
                return;
            }
            m_cameraOverlay.Update(m_frame, m_previewWorldFromSteamVr.Value, projection, true,
                m_leftEeWorld, m_rightEeWorld);
            m_view.SetCameraOverlay(m_cameraOverlay.Texture);
        }

        private void HideRawCameraOverlay()
        {
            m_cameraOverlay?.Hide();
            m_view?.SetCameraOverlay(null);
        }

        private bool TryResolveLockedWorldFromSteamVr(
            ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment,
            out Pose lockedWorldFromSteamVr)
        {
            lockedWorldFromSteamVr = default;
            var receivedWorldAnker = TryGetWorldAnker(frame, m_fixedWorldAnkerSerial,
                out var serial, out var steamVrWorldAnker);
            if (receivedWorldAnker)
            {
                m_lastWorldAnkerSteamVr = steamVrWorldAnker;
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

        private void UpdateStatus()
        {
            var worldAnkerOk = TryGetWorldAnker(m_frame, m_fixedWorldAnkerSerial, out _, out _);
            var coordinateOk = CoordinateCalibrationRuntimeAlignment.TryGet(out _);
            var trims = m_target == TrimTarget.Auto
                ? RoleStatus(" L", m_trims.Left) + RoleStatus(" R", m_trims.Right)
                : RoleStatus("", CurrentTrim());
            m_view.SetStatus("<b><color=white>" +
                $"WorldAnker: {StatusValue(worldAnkerOk, "OK", "Unavailable")}\n" +
                $"Coordinate Calibration: {StatusValue(coordinateOk, "OK", "FAIL")}\n" +
                $"LeftUMI : {StatusValue(HasValidUmiTracker(m_leftBase), "OK", "Unavailable")}\n" +
                $"RightUMI : {StatusValue(HasValidUmiTracker(m_rightBase), "OK", "Unavailable")}\n\n" +
                trims +
                $"AUTO L: {StatusValue(m_autoLeftTracker.HasValue, "CAPTURED", "WAIT")}\n" +
                $"AUTO R: {StatusValue(m_autoRightTracker.HasValue, "CAPTURED", "WAIT")}\n" +
                $"LOG: {m_actionStatus}</color></b>");
        }

        private bool HasValidUmiTracker(UmiMarkerCalibrationRecord calibration) =>
            calibration != null && !string.IsNullOrEmpty(calibration.TrackerSerial) && m_frame != null &&
            m_frame.Roles.TryGetValue(calibration.TrackerSerial, out var role) && role == calibration.TrackerRole &&
            m_frame.SteamVrPoses.ContainsKey(calibration.TrackerSerial);

        private static string StatusValue(bool ok, string available, string unavailable) =>
            $"<color={(ok ? "green" : "red")}>{(ok ? available : unavailable)}</color>";

        private void RefreshButtonTitles()
        {
            if (m_view == null) return;
            var auto = m_target == TrimTarget.Auto;
            m_view.SetButtonTitle(0, "Target: " + m_target);
            m_view.SetButtonTitle(1, "Mode: " + (auto ? "Auto" : m_rotationMode ? "Rotation" : "Translation"));
            m_view.SetButtonTitle(2, "Axis: " + (auto ? "--" : AxisName()));
            m_view.SetButtonTitle(3, "Step: " + (auto ? "--" : StepTitle()));
            m_view.SetButtonTitle(4, "Adjust -" + StepTitle());
            m_view.SetButtonTitle(5, "Adjust +" + StepTitle());
            for (var i = 1; i <= 6; i++) m_view.SetButtonEnabled(i, !auto);
            m_view.SetButtonEnabled(8, auto);
            m_view.SetButtonEnabled(9, auto);
            m_view.SetButtonEnabled(10, auto && m_autoLeftTracker.HasValue && m_autoRightTracker.HasValue);
        }

        private UmiCalibrationTrimTransform CurrentTrim() => m_target == TrimTarget.RightUMI
            ? m_trims.Right : m_trims.Left;
        private Vector3 Axis() => m_axis == 0 ? Vector3.right : m_axis == 1 ? Vector3.up : Vector3.forward;
        private string AxisName() => m_axis == 0 ? "X" : m_axis == 1 ? "Y" : "Z";
        private string StepTitle() => m_rotationMode
            ? (m_coarseStep ? "1 deg" : "0.1 deg")
            : (m_coarseStep ? "1 mm" : "0.1 mm");

        private static string RoleStatus(string role, UmiCalibrationTrimTransform trim) =>
            $"ROT{role}: {Format(trim.RotationDegrees, 1f)} (deg)\n" +
            $"POS{role}: {Format(trim.TranslationMeters, 1000f)} (mm)\n";

        private static string Format(Vector3 value, float scale) =>
            $"x {value.x * scale:F1}, y {value.y * scale:F1}, z {value.z * scale:F1}";

        private void OnDisable()
        {
            if (m_stopped) return;
            m_stopped = true;
            m_receiver?.Dispose();
            m_camera?.Dispose();
            m_hands?.Dispose();
            m_view?.SetCameraPreview(null);
            HideRawCameraOverlay();
            m_trackerPreview?.Hide();
            m_robotMountedTrackerPreview?.Hide();
            NetMQConfig.Cleanup(false);
        }

        private void OnDestroy()
        {
            OnDisable();
            m_trackerPreview?.Dispose();
            m_robotMountedTrackerPreview?.Dispose();
            m_cameraOverlay?.Dispose();
            m_view?.Dispose();
        }
    }
}
