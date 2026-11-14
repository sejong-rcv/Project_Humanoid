using System;
using System.IO;
using System.Linq;
using NetMQ;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public sealed class MarkerBoardCalibrationManager : MonoBehaviour
    {
        private const string WorldAnkerRole = "WorldAnker";
        private static readonly string[] Titles =
            { "X  Next WorldAnker", "A  Capture pose", "Y  Solve + save", "B  Reset samples" };

        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.191:5555";
        private readonly MarkerBoardCalibrationSession m_session = new MarkerBoardCalibrationSession();
        private Transform m_head;
        private Transform m_left;
        private Transform m_right;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_preview;
        private HmdViveCalibrationView m_view;
        private MarkerBoardCalibrationVisualHelper m_markerVisual;
        private MarkerBoardCalibrationCamera m_camera;
        private MarkerBoardCalibrationHandInput m_hands;
        private ViveTrackerStatusFrame m_frame;
        private MarkerBoardCalibrationObservation? m_observation;
        private bool m_headTracked;
        private bool m_previousTracked;
        private bool m_stopped;
        private float m_nextStatus;
        private string m_saveError;
        private Pose? m_savedMarkerFromWorldAnker;
        private string m_savedWorldAnkerSerial;

        private string RootPath => Path.Combine(Application.persistentDataPath, "MarkerBoardCalibration");

        private void Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_left = GameObject.Find("LeftControllerAnchor")?.transform;
            m_right = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null) { Debug.LogError("MarkerBoardCalibration: CenterEyeAnchor missing."); return; }
            m_view = new HmdViveCalibrationView(m_head, Titles, "MarkerBoardCalibrationUI", 0.06f, 0.12f, true);
            m_view.RequireSelection = true;
            m_view.Clicked += HandleAction;
            ConfigureSavedArtifacts();
            m_markerVisual = new MarkerBoardCalibrationVisualHelper(transform);
            m_preview = new ViveTrackerVisualization(transform, m_head);
            m_camera = new MarkerBoardCalibrationCamera(transform, allowMotionDuringDetection: true);
            m_hands = new MarkerBoardCalibrationHandInput(m_head);
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
            m_receiver.Start();
            LoadSavedBoard();
            if (OVRManager.display != null) OVRManager.display.RecenteredPose += InvalidateQuestContinuity;
            Debug.Log("MarkerBoardCalibration ready: marker DICT_6X6_100 ID 0, 0.08 m; no robot publisher.");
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
            if (m_previousTracked && !m_headTracked) InvalidateQuestContinuity();
            m_previousTracked = m_headTracked;
            m_camera.Update();
            m_view.SetCameraPreview(m_camera.PreviewTexture);
            m_observation = m_headTracked && m_camera.TryGetLatest(Time.realtimeSinceStartupAsDouble, out var observation)
                ? observation : null;
            m_receiver.TryGetLatestFrame(out m_frame);
            SelectWorldAnker();
            m_session.Observe(m_frame, m_observation, Time.realtimeSinceStartupAsDouble);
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

        private static bool HasValidWorldAnker(ViveTrackerStatusFrame frame, string serial) => frame != null &&
            serial != null && frame.Roles.TryGetValue(serial, out var role) &&
            string.Equals(role, WorldAnkerRole, StringComparison.Ordinal) && frame.SteamVrPoses.ContainsKey(serial);

        private void SelectWorldAnker()
        {
            if (m_session.Serial == null && m_frame != null)
                m_session.Select(m_frame.Roles.Where(e => string.Equals(e.Value, WorldAnkerRole, StringComparison.Ordinal))
                    .Select(e => e.Key).Where(s => m_frame.SteamVrPoses.ContainsKey(s))
                    .OrderBy(s => s, StringComparer.Ordinal).FirstOrDefault());
        }

        private void UpdatePreview()
        {
            if (!m_savedMarkerFromWorldAnker.HasValue)
            {
                m_preview.Update(m_headTracked && HasValidWorldAnker(m_frame, m_session.Serial) ? m_frame : null);
                return;
            }
            Pose? worldPose = null;
            if (m_headTracked && m_savedWorldAnkerSerial == m_session.Serial && m_observation.HasValue)
            {
                var observation = m_observation.Value;
                var age = Time.realtimeSinceStartupAsDouble - observation.ReceivedAt;
                if (age >= 0 && age <= 0.5 && MarkerBoardCalibrationPoseUtility.Finite(observation.WorldMarker))
                    worldPose = HmdViveHandEyeSolver.Compose(observation.WorldMarker, m_savedMarkerFromWorldAnker.Value);
            }
            m_preview.UpdateWorldPose(m_savedWorldAnkerSerial, worldPose);
        }

        private void LoadSavedBoard()
        {
            if (!MarkerBoardCalibrationStore.LoadLatestMount(RootPath, out var saved, out _)) return;
            m_savedMarkerFromWorldAnker = saved.MarkerFromWorldAnker;
            m_savedWorldAnkerSerial = saved.TrackerSerial;
            m_session.Select(saved.TrackerSerial);
            CoordinateCalibration.CoordinateCalibrationRuntimeAlignment.Invalidate("board selection changed; Coordinate Calibration required");
            m_saveError = "Saved board loaded for preview. Coordinate Calibration must be applied again.";
        }

        private void ConfigureSavedArtifacts() => m_view.ConfigureSavedArtifacts("MarkerBoard Calibration",
            SceneArtifactCatalog.Board(RootPath, LoadSavedBoard), SceneArtifactCatalog.Captures(RootPath));

        private bool SaveCalibration(string root)
        {
            try
            {
                var path = m_session.Save(root);
                CoordinateCalibration.CoordinateCalibrationRuntimeAlignment.Invalidate("board calibration saved; Coordinate Calibration required");
                m_savedMarkerFromWorldAnker = m_session.Result.MarkerFromWorldAnker;
                m_savedWorldAnkerSerial = m_session.Serial;
                m_saveError = null;
                Debug.Log("MarkerBoardCalibration saved " + path);
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
            {
                m_saveError = "SAVE FAILED: " + error.Message;
                Debug.LogError(m_saveError);
                return false;
            }
        }

        private void SaveCaptureDiagnostics(string root)
        {
            if (m_session.SampleCount == 0) return;
            try
            {
                var path = MarkerBoardCalibrationStore.SaveCapture(root, m_session.Serial, m_session.StreamId,
                    m_session.Origin, m_session.Samples, m_session.Message);
                Debug.Log("MarkerBoardCalibration capture backup " + path);
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
            {
                m_saveError = "CAPTURE BACKUP FAILED: " + error.Message;
                Debug.LogError(m_saveError);
            }
        }

        private void HandleAction(int action)
        {
            m_saveError = null;
            if (action == 0 && m_frame != null && !m_session.Capturing)
            {
                var serials = m_frame.Roles.Where(e => string.Equals(e.Value, WorldAnkerRole, StringComparison.Ordinal))
                    .Select(e => e.Key).Where(s => m_frame.SteamVrPoses.ContainsKey(s))
                    .OrderBy(s => s, StringComparer.Ordinal).ToArray();
                if (serials.Length > 0) m_session.Select(serials[(Array.IndexOf(serials, m_session.Serial) + 1) % serials.Length]);
            }
            else if (action == 1)
            {
                var previousCount = m_session.SampleCount;
                m_session.BeginCapture(Time.realtimeSinceStartupAsDouble);
                if (m_session.SampleCount != previousCount) SaveCaptureDiagnostics(RootPath);
            }
            else if (action == 2)
            {
                var solved = m_session.Solve();
                SaveCaptureDiagnostics(RootPath);
                if (solved) SaveCalibration(RootPath);
            }
            else if (action == 3) m_session.Reset();
        }

        private void UpdateStatus()
        {
            var result = m_session.Result;
            var residual = result == null ? "X: NOT SOLVED" :
                $"X: SOLVED  RMS {result.PositionRmsMeters * 1000f:F1} mm / {result.RotationRmsDegrees:F2} deg";
            m_view.SetStatus("MARKERBOARD CALIBRATION\n" +
                "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                m_receiver.GetCalibrationStatusText(m_session.Serial) + "\n" +
                m_camera.Status + "\n" +
                m_preview.Status + "\n" +
                (m_headTracked ? "" : "Quest tracking LOST\n") +
                $"Samples: {m_session.SampleCount}\n" + residual + "\n" +
                m_session.Message + (m_saveError == null ? "" : "\n" + m_saveError));
        }

        private void InvalidateQuestContinuity()
        {
            m_session.Reset();
            m_camera?.Invalidate();
            m_observation = null;
            m_markerVisual?.Update(null);
            m_preview?.Hide();
        }

        private void OnDisable()
        {
            if (m_stopped) return;
            m_stopped = true;
            if (OVRManager.display != null) OVRManager.display.RecenteredPose -= InvalidateQuestContinuity;
            m_receiver?.Dispose();
            m_camera?.Dispose();
            m_hands?.Dispose();
            m_view?.SetCameraPreview(null);
            m_preview?.Hide();
            NetMQConfig.Cleanup(false);
        }

        private void OnDestroy()
        {
            OnDisable();
            m_preview?.Dispose();
            m_markerVisual?.Dispose();
            m_view?.Dispose();
        }
    }
}
