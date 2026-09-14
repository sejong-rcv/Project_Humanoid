using System;
using System.IO;
using System.Linq;
using NetMQ;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public sealed class HmdViveCalibrationManager : MonoBehaviour
    {
        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.197:5555";
        private Transform m_head;
        private Transform m_left;
        private Transform m_right;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_preview;
        private ViveTrackerAlignment m_alignment;
        private HmdViveCalibrationView m_view;
        private readonly HmdViveCalibrationSession m_session = new HmdViveCalibrationSession();
        private ViveTrackerStatusFrame m_frame;
        private bool m_headTracked;
        private float m_nextStatus;
        private float m_nextReceptionLog;
        private bool m_stopped;
        private bool m_previousAllowRecenter;
        private bool m_changedRecenter;
        private string m_saveError;

        private void Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_left = GameObject.Find("LeftControllerAnchor")?.transform;
            m_right = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null) { Debug.LogError("HMD Vive calibration: CenterEyeAnchor missing."); return; }
            if (OVRManager.instance != null)
            {
                m_previousAllowRecenter = OVRManager.instance.AllowRecenter;
                OVRManager.instance.AllowRecenter = false;
                m_changedRecenter = true;
            }
            m_view = new HmdViveCalibrationView(m_head);
            m_view.Clicked += HandleAction;
            m_preview = new ViveTrackerVisualization(transform, m_head);
            m_alignment = new ViveTrackerAlignment();
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
            m_receiver.Start();
            Debug.Log("HmdViveCalibration ready: SUB " + m_trackerEndpoint + "; no robot publisher.");
        }

        private void Update()
        {
            if (m_stopped || m_view == null) return;
            if (OVRInput.GetDown(OVRInput.Button.Start))
            {
                SceneManager.LoadScene("StartScene");
                return;
            }
        }

        private void LateUpdate()
        {
            if (m_stopped || m_receiver == null) return;
            m_receiver.TryGetLatestFrame(out m_frame);
            SelectUnassignedTracker();
            m_headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            var leftTracked = ControllerTracked(OVRInput.Controller.LTouch);
            var rightTracked = ControllerTracked(OVRInput.Controller.RTouch);
            m_view.UpdateControllers(m_left, leftTracked, m_right, rightTracked);
            m_view.Poll(leftTracked ? m_left : null, rightTracked ? m_right : null);
            m_session.Observe(m_frame, new Pose(m_head.position, m_head.rotation), m_headTracked, Time.unscaledTime);
            m_alignment.Update(m_frame, new Pose(m_head.position, m_head.rotation), m_headTracked, Time.unscaledTime);
            m_preview.Update(m_frame, m_alignment.WorldFromSteamVr, m_alignment.HasCalibration);
            if (Time.unscaledTime < m_nextStatus) return;
            m_nextStatus = Time.unscaledTime + 0.1f;
            UpdateStatus();
            if (Time.unscaledTime >= m_nextReceptionLog)
            {
                m_nextReceptionLog = Time.unscaledTime + 5f;
                Debug.Log("HmdViveCalibration reception: " + m_receiver.GetStatusText(true).Replace('\n', ';'));
            }
        }

        private bool ControllerTracked(OVRInput.Controller controller) => m_headTracked &&
            OVRInput.IsControllerConnected(controller) && OVRInput.GetControllerPositionTracked(controller) &&
            OVRInput.GetControllerOrientationTracked(controller);

        private void SelectUnassignedTracker()
        {
            if (m_session.Serial == null && m_frame != null)
            {
                m_session.Select(m_frame.Trackers.Keys.Where(m_frame.IsUnassigned)
                    .OrderByDescending(s => m_frame.SteamVrPoses.ContainsKey(s))
                    .ThenBy(s => s, StringComparer.Ordinal).FirstOrDefault());
            }
        }

        private void UpdateStatus()
        {
            var result = m_session.Result;
            var transformText = result == null ? "" :
                $"\nT_HMD_Tracker p(m): {result.HeadFromTracker.position:F3}\nq(xyzw): {result.HeadFromTracker.rotation:F3}";
            m_view.SetStatus("HMD / VIVE RIGID CALIBRATION\n" +
                (m_alignment?.HudStatus ?? "VIVE calibration: NOT APPLIED") + "\n" +
                $"HMD: {(m_headTracked ? "TRACKED" : "NOT TRACKED")}   Samples: {m_session.SampleCount}/12+\n" +
                $"Selected: {(m_session.Serial == null ? "none" : "Unassigned")}\n" +
                m_receiver.GetStatusText(true) + "\n\n" + m_session.Message + transformText +
                (m_saveError == null ? "" : "\n" + m_saveError) +
                "\nRotate pitch / yaw / roll; hold still. Menu: return.");
        }

        private void HandleAction(int action)
        {
            m_saveError = null;
            if (action == 0 && m_frame != null && !m_session.Capturing)
            {
                var serials = m_frame.Trackers.Keys.Where(m_frame.IsUnassigned).OrderBy(s => s, StringComparer.Ordinal).ToArray();
                if (serials.Length > 0) m_session.Select(serials[(Array.IndexOf(serials, m_session.Serial) + 1) % serials.Length]);
            }
            else if (action == 1 && m_headTracked) m_session.BeginCapture(Time.unscaledTime);
            else if (action == 2 && m_session.Solve())
            {
                try
                {
                    var path = m_session.Save(Path.Combine(Application.persistentDataPath, "HmdViveCalibrationCaptures"));
                    ApplySavedCalibration(path);
                    Debug.Log("HmdViveCalibration saved " + path);
                }
                catch (Exception error) when (error is IOException || error is UnauthorizedAccessException)
                {
                    m_saveError = "SAVE FAILED: " + error.Message;
                    Debug.LogError(m_saveError);
                }
            }
            else if (action == 3) m_session.Reset();
        }

        private void ApplySavedCalibration(string path)
        {
            m_alignment.ApplySaved(path, m_session.Result, m_session.Serial, m_session.StreamId, m_session.Origin);
            m_preview.Update(m_frame, m_alignment.WorldFromSteamVr, true);
        }

        private void OnDisable()
        {
            if (m_stopped) return;
            m_stopped = true;
            m_receiver?.Dispose();
            m_alignment?.Dispose();
            m_preview?.Hide();
            NetMQConfig.Cleanup(false);
        }

        private void OnDestroy()
        {
            OnDisable();
            m_preview?.Dispose();
            m_view?.Dispose();
            if (m_changedRecenter && OVRManager.instance != null) OVRManager.instance.AllowRecenter = m_previousAllowRecenter;
        }
    }
}
