using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using NetMQ;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration2;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.UMICalibration1Trim
{
    public sealed class UMICalibration1TrimManager : MonoBehaviour
    {
        public static readonly string[] ButtonTitles =
        {
            "Target: RightUMI", "Mode: Rotation", "Axis: X",
            "Fine -0.1 deg", "Fine +0.1 deg", "Coarse -1 deg", "Coarse +1 deg",
            "Reset target trim", "Save both trims"
        };

        private const float RotationStepDegrees = 0.1f;
        private const float TranslationStepMeters = 0.001f;
        private const float CoarseStepMultiplier = 10f;
        private const float EeAxisLengthMeters = 0.14f;
        private const string RobotId = "igris_c";
        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.197:5555";
        [SerializeField] private float m_pelvisWorldHeightMeters = 0.86f;
        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private TrackerMarkerHandInput m_hands;
        private TrackerMarkerCamera m_camera;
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
        private UmiTrackerMarkerCalibrationRecord m_rightBase;
        private UmiTrackerMarkerCalibrationRecord m_leftBase;
        private UmiTrackerMarkerCalibrationRecord m_rightAdjusted;
        private UmiTrackerMarkerCalibrationRecord m_leftAdjusted;
        private UmiCalibration1TrimSet m_trims = new UmiCalibration1TrimSet();
        private string m_baseStatus = "Calibration1: not loaded";
        private string m_trimStatus = "Calibration1 trim: NOT SAVED";
        private string m_resolvedEeStatus = "Calibration1 trimmed EE axes: waiting";
        private string m_actionStatus;
        private bool m_rightTarget = true;
        private bool m_rotationMode = true;
        private bool m_dirty;
        private bool m_headTracked;
        private bool m_stopped;
        private int m_axis;
        private float m_nextStatus;

        private string RootPath => Path.Combine(Application.persistentDataPath,
            UmiCalibration1TrimStore.DirectoryName);

        private IEnumerator Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null)
            {
                Debug.LogError("UMI Calibration1 Trim: CenterEyeAnchor missing.");
                yield break;
            }
            m_view = new HmdViveCalibrationView(m_head, ButtonTitles, "UMICalibration1TrimUI",
                0.06f, 0.12f, true, true);
            m_view.RequireSelection = true;
            m_view.Clicked += HandleAction;
            m_hands = new TrackerMarkerHandInput(m_head);
            m_camera = new TrackerMarkerCamera(transform, true, false);
            m_trackerPreview = new ViveTrackerVisualization(transform, m_head);
            m_robotMountedTrackerPreview = new ViveTrackerVisualization(transform, m_head);
            CreateResolvedEeAxes();
            LoadCalibrations();
            yield return LoadRobotAtHmdPose();
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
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
            if (!UmiCalibration1Loader.TryLoad(Resources.Load<TextAsset>(UmiCalibration1Loader.ResourcePath),
                    out m_rightBase, out m_leftBase, out m_baseStatus)) return;
            UmiCalibration1TrimStore.TryLoad(RootPath, out m_trims, out m_trimStatus);
            ApplyTrims();
        }

        private void ApplyTrims()
        {
            if (m_rightBase == null || m_leftBase == null) return;
            m_rightAdjusted = UmiCalibration1TrimStore.Apply(m_rightBase, m_trims.Right);
            m_leftAdjusted = UmiCalibration1TrimStore.Apply(m_leftBase, m_trims.Left);
            UpdateRobotVisualization();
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
            yield return HmdIgrisTrajectoryManager.LoadStreamingText(
                profile.qpos_streaming_relative_path, text => qposText = text);
            yield return HmdIgrisTrajectoryManager.LoadStreamingText(
                profile.urdf_streaming_relative_path, text => urdfText = text);
            var qpos = HmdIgrisTrajectoryManager.ParseQpos(qposText);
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

            m_robotRoot = Instantiate(prefab, transform).transform;
            m_robotRoot.name = RobotId;
            m_robotRoot.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            HmdIgrisTrajectoryManager.DisableArticulationSimulation(m_robotRoot);
            if (!RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                    m_robotRoot, urdfText, qpos, out _, out _))
            {
                Destroy(m_robotRoot.gameObject);
                m_robotRoot = null;
                return false;
            }

            m_robotLeftEe = HmdIgrisTrajectoryManager.EnsureEndEffectorLink(m_robotRoot,
                "end_effector_left", "l_hand_dc15_a01_horn_dummy_2");
            m_robotRightEe = HmdIgrisTrajectoryManager.EnsureEndEffectorLink(m_robotRoot,
                "end_effector_right", "r_hand_dc15_a01_horn_dummy_2");
            m_robotPelvis = HmdIgrisTrajectoryManager.FindChild(m_robotRoot, "pelvis");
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
                UmiTrackerMarkerPoseResolver.TryResolveWorldTrackerFromEe(
                    new Pose(m_robotRightEe.position, m_robotRightEe.rotation),
                    m_rightAdjusted,
                    out var rightTracker))
            {
                poses.Add("Robot-mounted RightUMI", rightTracker);
            }
            if (m_robotLeftEe != null &&
                UmiTrackerMarkerPoseResolver.TryResolveWorldTrackerFromEe(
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
                ? "Calibration1 trimmed EE axes: waiting"
                : $"Calibration1 trimmed EE axes: {count} ACTIVE (mesh OFF)";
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
            m_actionStatus = null;
            if (action == 0) m_rightTarget = !m_rightTarget;
            else if (action == 1) m_rotationMode = !m_rotationMode;
            else if (action == 2) m_axis = (m_axis + 1) % 3;
            else if (action == 3 || action == 4) Adjust(action == 3 ? -1f : 1f, false);
            else if (action == 5 || action == 6) Adjust(action == 5 ? -1f : 1f, true);
            else if (action == 7) ResetTarget();
            else if (action == 8) Save();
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
                trim.RotationDegrees = new Vector3(Mathf.Clamp(value.x, -45f, 45f),
                    Mathf.Clamp(value.y, -45f, 45f), Mathf.Clamp(value.z, -45f, 45f));
            }
            else
            {
                var value = trim.TranslationMeters + axis * (TranslationStepMeters * multiplier * direction);
                trim.TranslationMeters = new Vector3(Mathf.Clamp(value.x, -0.25f, 0.25f),
                    Mathf.Clamp(value.y, -0.25f, 0.25f), Mathf.Clamp(value.z, -0.25f, 0.25f));
            }
            m_dirty = true;
            m_actionStatus = "PREVIEW UPDATED / NOT SAVED";
            ApplyTrims();
        }

        private void ResetTarget()
        {
            var trim = CurrentTrim();
            trim.TranslationMeters = Vector3.zero;
            trim.RotationDegrees = Vector3.zero;
            m_dirty = true;
            m_actionStatus = "TARGET TRIM RESET / NOT SAVED";
            ApplyTrims();
        }

        private void Save()
        {
            try
            {
                var path = UmiCalibration1TrimStore.Save(RootPath, m_trims);
                m_dirty = false;
                m_trimStatus = "Calibration1 trim: SAVED";
                m_actionStatus = "SAVED " + Path.GetFileName(path);
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is ArgumentException)
            {
                m_actionStatus = "SAVE FAILED: " + error.GetType().Name;
            }
        }

        private void UpdatePreview()
        {
            TrackerMarkerRuntimeAlignment.ObserveStream(m_frame);
            var aligned = TrackerMarkerRuntimeAlignment.TryGet(out var alignment) && m_headTracked;
            m_trackerPreview.Update(m_headTracked ? m_frame : null,
                aligned ? alignment.WorldFromSteamVr : (Pose?)null, true);
            Pose? rightEe = null;
            Pose? leftEe = null;
            if (aligned)
            {
                if (UmiTrackerMarkerPoseResolver.TryResolveWorldEe(m_frame, alignment, m_rightAdjusted,
                        out var resolvedRight)) rightEe = resolvedRight;
                if (UmiTrackerMarkerPoseResolver.TryResolveWorldEe(m_frame, alignment, m_leftAdjusted,
                        out var resolvedLeft)) leftEe = resolvedLeft;
            }
            UpdateResolvedEePreview(rightEe, leftEe);
        }

        private void UpdateStatus()
        {
            var vive = m_receiver.GetStatusText(true);
            var lineBreak = vive.IndexOf('\n');
            if (lineBreak >= 0) vive = vive.Substring(0, lineBreak);
            m_view.SetStatus("UMI CALIBRATION1 TRIM\n" +
                "Tracker-local T_Tracker_EE adjustment\n" +
                $"Target: {(m_rightTarget ? "RightUMI" : "LeftUMI")} / " +
                $"{(m_rotationMode ? "ROTATION 0.1 / 1 deg" : "TRANSLATION 1 / 10 mm")} / {AxisName()}\n" +
                RoleStatus("RightUMI", m_trims.Right) + "\n" + RoleStatus("LeftUMI", m_trims.Left) + "\n" +
                m_baseStatus + " / " + m_trimStatus + (m_dirty ? " / UNSAVED" : "") + "\n" +
                (TrackerMarkerRuntimeAlignment.TryGet(out _) ? "Coordinate: APPLIED" : "Coordinate: NOT APPLIED") +
                "\n" + vive + "\n" + m_resolvedEeStatus +
                (string.IsNullOrEmpty(m_actionStatus) ? "" : "\n" + m_actionStatus));
        }

        private void RefreshButtonTitles()
        {
            m_view.SetButtonTitle(0, "Target: " + (m_rightTarget ? "RightUMI" : "LeftUMI"));
            m_view.SetButtonTitle(1, "Mode: " + (m_rotationMode ? "Rotation" : "Translation"));
            m_view.SetButtonTitle(2, "Axis: " + AxisName());
            m_view.SetButtonTitle(3, m_rotationMode ? "Fine -0.1 deg" : "Fine -1 mm");
            m_view.SetButtonTitle(4, m_rotationMode ? "Fine +0.1 deg" : "Fine +1 mm");
            m_view.SetButtonTitle(5, m_rotationMode ? "Coarse -1 deg" : "Coarse -10 mm");
            m_view.SetButtonTitle(6, m_rotationMode ? "Coarse +1 deg" : "Coarse +10 mm");
        }

        private UmiCalibration1TransformTrim CurrentTrim() => m_rightTarget ? m_trims.Right : m_trims.Left;
        private Vector3 Axis() => m_axis == 0 ? Vector3.right : m_axis == 1 ? Vector3.up : Vector3.forward;
        private string AxisName() => m_axis == 0 ? "X" : m_axis == 1 ? "Y" : "Z";

        private static string RoleStatus(string role, UmiCalibration1TransformTrim trim) =>
            $"{role} ROT {Format(trim.RotationDegrees, 1f)} deg POS {Format(trim.TranslationMeters, 1000f)} mm";

        private static string Format(Vector3 value, float scale) =>
            $"[{value.x * scale:+0.0;-0.0;0.0},{value.y * scale:+0.0;-0.0;0.0}," +
            $"{value.z * scale:+0.0;-0.0;0.0}]";

        private void OnDisable()
        {
            if (m_stopped) return;
            m_stopped = true;
            m_receiver?.Dispose();
            m_camera?.Dispose();
            m_hands?.Dispose();
            m_view?.SetCameraPreview(null);
            m_trackerPreview?.Hide();
            m_robotMountedTrackerPreview?.Hide();
            NetMQConfig.Cleanup(false);
        }

        private void OnDestroy()
        {
            OnDisable();
            m_trackerPreview?.Dispose();
            m_robotMountedTrackerPreview?.Dispose();
            m_view?.Dispose();
        }
    }
}
