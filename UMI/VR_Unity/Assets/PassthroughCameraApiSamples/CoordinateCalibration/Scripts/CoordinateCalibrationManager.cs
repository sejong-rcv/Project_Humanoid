using System;
using System.IO;
using NetMQ;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.CoordinateCalibration
{
    public sealed class CoordinateCalibrationManager : MonoBehaviour
    {
        private const string WorldAnkerRole = "WorldAnker";
        private static readonly string[] Titles =
        {
            "X  Capture sample", "A  Register + apply", "Y  Marker reapply", "B  Confirm fixed origin", "Clear alignment",
            "Trim axis: X", "Rotate -0.1 deg", "Rotate +0.1 deg", "Reset rotation trim"
        };

        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.191:5555";
        private Transform m_head;
        private Transform m_left;
        private Transform m_right;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_preview;
        private ViveTrackerCameraOverlay m_cameraOverlay;
        private HmdViveCalibrationView m_view;
        private MarkerBoardCalibrationVisualHelper m_markerVisual;
        private MarkerBoardCalibrationCamera m_camera;
        private MarkerBoardCalibrationHandInput m_hands;
        private CoordinateCalibrationAlignment m_alignment;
        private ViveTrackerStatusFrame m_frame;
        private MarkerBoardCalibrationObservation? m_observation;
        private bool m_headTracked;
        private bool m_previousTracked;
        private bool m_stopped;
        private float m_nextStatus;
        private string m_actionStatus;
        private int m_rotationAxis;

        private string RootPath => SceneArtifactPaths.Root(SceneArtifactPaths.Coordinate);

        private void Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_left = GameObject.Find("LeftControllerAnchor")?.transform;
            m_right = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null) { Debug.LogError("Coordinate Calibration: CenterEyeAnchor missing."); return; }
            m_view = new HmdViveCalibrationView(m_head, Titles, "CoordinateCalibrationUI", 0.06f, 0.12f, true, true);
            m_view.RequireSelection = true;
            m_view.Clicked += HandleAction;
            m_markerVisual = new MarkerBoardCalibrationVisualHelper(transform, "FixedMarkerAxes");
            m_preview = new ViveTrackerVisualization(transform, m_head);
            m_cameraOverlay = new ViveTrackerCameraOverlay(transform);
            m_camera = new MarkerBoardCalibrationCamera(transform);
            m_hands = new MarkerBoardCalibrationHandInput(m_head);
            m_alignment = new CoordinateCalibrationAlignment();
            m_alignment.LoadLatest(SceneArtifactPaths.Root(SceneArtifactPaths.MarkerBoard), RootPath);
            ConfigureSavedArtifacts();
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
            m_receiver.Start();
            if (OVRManager.display != null) OVRManager.display.RecenteredPose += InvalidateQuestOrigin;
            Debug.Log("Coordinate Calibration ready: FIXED MARKER DICT_6X6_100 ID 0, 0.08 m; no automatic Y reuse.");
        }

        private void Update()
        {
            if (m_stopped || m_view == null) return;
            if (OVRInput.GetDown(OVRInput.Button.Start)) SceneManager.LoadScene("StartScene");
        }

        private void LateUpdate()
        {
            if (m_stopped || m_receiver == null) return;
            m_headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            if (m_previousTracked && !m_headTracked) InvalidateQuestOrigin();
            m_previousTracked = m_headTracked;
            m_camera.Update();
            m_view.SetCameraPreview(m_camera.PreviewTexture);
            m_observation = m_headTracked && m_camera.TryGetLatest(Time.realtimeSinceStartupAsDouble, out var observation)
                ? observation : null;
            m_receiver.TryGetLatestFrame(out m_frame);
            var wasApplied = m_alignment.IsApplied;
            m_alignment.Update(m_observation, m_frame, Time.realtimeSinceStartupAsDouble);
            if (wasApplied != m_alignment.IsApplied) m_actionStatus = null;
            if (m_camera.TryGetProjection(out var cameraProjection))
            {
                m_cameraOverlay.Update(m_frame, m_alignment.WorldFromSteamVr, cameraProjection,
                    m_headTracked && m_view.CameraPreviewVisible);
            }
            else
            {
                m_cameraOverlay.Hide();
            }
            m_view.SetCameraOverlay(m_cameraOverlay.Texture);
            m_markerVisual.Update(m_observation?.WorldMarker);
            UpdatePreview();
            var leftTracked = ControllerTracked(OVRInput.Controller.LTouch);
            var rightTracked = ControllerTracked(OVRInput.Controller.RTouch);
            m_view.UpdateControllers(m_left, leftTracked, m_right, rightTracked);
            m_hands.Update(m_headTracked);
            m_view.Poll(leftTracked ? m_left : m_hands.Left, rightTracked ? m_right : m_hands.Right,
                !leftTracked, !rightTracked,
                leftTracked ? OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger) : m_hands.LeftPressed,
                rightTracked ? OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger) : m_hands.RightPressed);
            if (Time.unscaledTime >= m_nextStatus) { m_nextStatus = Time.unscaledTime + 0.1f; UpdateStatus(); }
        }

        private bool ControllerTracked(OVRInput.Controller controller) => m_headTracked &&
            OVRInput.IsControllerConnected(controller) && OVRInput.GetControllerPositionTracked(controller) &&
            OVRInput.GetControllerOrientationTracked(controller);

        private void UpdatePreview()
        {
            if (m_alignment.IsApplied)
            {
                m_preview.Update(m_headTracked ? m_frame : null, m_alignment.WorldFromSteamVr, true);
                return;
            }
            var mount = m_alignment.MarkerFromWorldAnker;
            if (!mount.HasValue)
            {
                m_preview.Update(null, null, true);
                return;
            }
            Pose? tracker = null;
            if (m_headTracked && m_observation.HasValue)
            {
                var observation = m_observation.Value;
                var age = Time.realtimeSinceStartupAsDouble - observation.ReceivedAt;
                if (age >= 0d && age <= 0.5d && MarkerBoardCalibrationPoseUtility.Finite(observation.WorldMarker))
                    tracker = HmdViveHandEyeSolver.Compose(observation.WorldMarker, mount.Value);
            }
            m_preview.UpdateWorldPose(m_alignment.TrackerSerial, tracker);
        }

        private static bool HasValidWorldAnker(ViveTrackerStatusFrame frame, string serial) => frame != null &&
            !string.IsNullOrEmpty(serial) && frame.Roles.TryGetValue(serial, out var role) &&
            string.Equals(role, WorldAnkerRole, StringComparison.Ordinal) && frame.SteamVrPoses.ContainsKey(serial);

        private void HandleAction(int action)
        {
            var now = Time.realtimeSinceStartupAsDouble;
            if (action == 0)
            {
                if (!m_observation.HasValue || !HasValidWorldAnker(m_frame, m_alignment.TrackerSerial))
                    m_actionStatus = "CAPTURE BLOCKED: need fresh marker + valid WorldAnker";
                else m_actionStatus = m_alignment.CaptureRegistrationSample(m_observation.Value, m_frame, now)
                    ? $"CAPTURED SAMPLE {m_alignment.RegistrationSampleCount}" : m_alignment.Status;
            }
            else if (action == 1)
            {
                var registered = m_alignment.RegisterAndApply();
                m_actionStatus = registered && m_alignment.LockCurrentWorldAnker(m_frame)
                    ? "K SAVED / Y APPLIED / WORLD ANKER FIXED" : m_alignment.Status;
            }
            else if (action == 2)
            {
                m_actionStatus = m_observation.HasValue && m_alignment.ReapplyFromMarker(m_observation.Value, now)
                    ? "MARKER REAPPLY: Y APPLIED" : m_alignment.Status;
            }
            else if (action == 3)
            {
                m_actionStatus = m_frame != null && m_alignment.ConfirmFixedOrigin(m_frame.StreamId, m_frame.Origin)
                    ? "FIXED ORIGIN CONFIRMED; press Y to reapply" : m_alignment.Status;
            }
            else if (action == 4)
            {
                m_alignment.ClearAlignment();
                m_preview.Hide();
                m_actionStatus = "Alignment cleared from memory; saved X / K kept";
            }
            else if (action == 5)
            {
                m_rotationAxis = (m_rotationAxis + 1) % 3;
                m_view.SetButtonTitle(5, "Trim axis: " + RotationAxisName());
                m_actionStatus = "ROTATION TRIM AXIS: " + RotationAxisName();
            }
            else if (action == 6 || action == 7)
            {
                var amount = action == 6 ? -0.1f : 0.1f;
                m_actionStatus = m_alignment.AdjustRotation(RotationAxis(), amount)
                    ? "ROTATION TRIM APPLIED" : m_alignment.Status;
            }
            else if (action == 8)
            {
                m_actionStatus = m_alignment.ResetRotationAdjustment()
                    ? "ROTATION TRIM RESET" : m_alignment.Status;
            }
        }

        private void ReloadArtifacts()
        {
            m_alignment.LoadLatest(SceneArtifactPaths.Root(SceneArtifactPaths.MarkerBoard), RootPath);
            m_preview.Hide();
            m_actionStatus = "Saved source loaded. Confirm the fixed origin and use Marker reapply with a fresh marker.";
        }

        private void ConfigureSavedArtifacts() => m_view.ConfigureSavedArtifacts("Coordinate Calibration",
            SceneArtifactCatalog.Board(SceneArtifactPaths.Root(SceneArtifactPaths.MarkerBoard), ReloadArtifacts),
            SceneArtifactCatalog.Registration(RootPath, () => m_alignment.Mount, ReloadArtifacts),
            SceneArtifactCatalog.Rotation(RootPath, () => m_alignment.Mount, ReloadArtifacts));

        private void UpdateStatus()
        {
            var applied = m_alignment.IsApplied ? "<color=#44ff88>Y APPLIED</color>" : "Y NOT APPLIED";
            var x = m_alignment.HasMount ? "<color=#44ff88>X LOADED</color>" : "X NOT LOADED";
            var k = m_alignment.HasFixedMarker ? "<color=#44ff88>K LOADED</color>" : "K NOT LOADED";
            m_view.SetStatus("COORDINATE CALIBRATION\n" +
                "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                "<color=#ffcc44>FIXED MARKER: do not move</color>\n" +
                $"{x}   {k}\n{applied}\n" +
                $"WORLD ANKER: {m_alignment.WorldAnkerLockStatus}\n" +
                $"MANUAL SAMPLES: {m_alignment.RegistrationSampleCount}\n" +
                $"ROT TRIM {(m_alignment.HasRotationTrim ? "LOADED" : "NOT SAVED")} XYZ: " +
                $"{m_alignment.RotationAdjustmentDegrees.x:F1}, " +
                $"{m_alignment.RotationAdjustmentDegrees.y:F1}, {m_alignment.RotationAdjustmentDegrees.z:F1} deg\n" +
                (m_headTracked ? "" : "Quest tracking LOST\n") +
                m_receiver.GetCalibrationStatusText(m_alignment.TrackerSerial) + "\n" +
                m_camera.Status + "\n" + m_preview.Status + "\n" + m_alignment.Status +
                (string.IsNullOrEmpty(m_actionStatus) || m_actionStatus == m_alignment.Status ? "" : "\n" + m_actionStatus));
        }

        private Vector3 RotationAxis() => m_rotationAxis == 0 ? Vector3.right :
            m_rotationAxis == 1 ? Vector3.up : Vector3.forward;

        private string RotationAxisName() => m_rotationAxis == 0 ? "X" : m_rotationAxis == 1 ? "Y" : "Z";

        private void InvalidateQuestOrigin()
        {
            m_alignment?.InvalidateQuestOrigin();
            m_camera?.Invalidate();
            m_observation = null;
            m_markerVisual?.Update(null);
            m_preview?.Hide();
            m_actionStatus = "Quest origin changed: Y invalidated; X / K kept";
        }

        private void OnDisable()
        {
            if (m_stopped) return;
            m_stopped = true;
            if (OVRManager.display != null) OVRManager.display.RecenteredPose -= InvalidateQuestOrigin;
            m_receiver?.Dispose();
            m_camera?.Dispose();
            m_hands?.Dispose();
            m_view?.SetCameraPreview(null);
            m_view?.SetCameraOverlay(null);
            m_cameraOverlay?.Hide();
            m_preview?.Hide();
            NetMQConfig.Cleanup(false);
        }

        private void OnDestroy()
        {
            OnDisable();
            m_preview?.Dispose();
            m_cameraOverlay?.Dispose();
            m_markerVisual?.Dispose();
            m_view?.Dispose();
        }
    }
}
