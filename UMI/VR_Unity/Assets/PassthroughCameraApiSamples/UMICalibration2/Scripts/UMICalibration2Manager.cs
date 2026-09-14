using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NetMQ;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.UMICalibration2
{
    public sealed class UMICalibration2Manager : MonoBehaviour
    {
        private static readonly string[] Titles =
        {
            "X  Capture RightUMI", "A  Solve + save RightUMI",
            "Y  Capture LeftUMI", "B  Solve + save LeftUMI"
        };

        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.197:5555";
        private readonly UmiTrackerMarkerCalibrationSession m_right =
            new UmiTrackerMarkerCalibrationSession(UmiTrackerMarkerCalibrationStore.RightRole);
        private readonly UmiTrackerMarkerCalibrationSession m_left =
            new UmiTrackerMarkerCalibrationSession(UmiTrackerMarkerCalibrationStore.LeftRole);
        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_preview;
        private HmdViveCalibrationView m_view;
        private TrackerMarkerVisualHelper m_markerVisual;
        private TrackerMarkerCamera m_camera;
        private TrackerMarkerHandInput m_hands;
        private ViveTrackerStatusFrame m_frame;
        private TrackerMarkerObservation? m_observation;
        private UmiTrackerMarkerCalibrationRecord m_rightSaved;
        private UmiTrackerMarkerCalibrationRecord m_leftSaved;
        private string m_activeRole = UmiTrackerMarkerCalibrationStore.RightRole;
        private string m_saveError;
        private bool m_headTracked;
        private bool m_previousTracked;
        private bool m_stopped;
        private float m_nextStatus;

        private string RootPath => Path.Combine(Application.persistentDataPath,
            UmiTrackerMarkerCalibrationStore.DirectoryName);

        private void Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null) { Debug.LogError("UMI-EE Marker Calibration: CenterEyeAnchor missing."); return; }
            m_view = new HmdViveCalibrationView(m_head, Titles, "UMICalibration2UI", 0.06f, 0.12f, true);
            m_view.RequireSelection = true;
            m_view.Clicked += HandleAction;
            m_markerVisual = new TrackerMarkerVisualHelper(transform, "UMICalibration2MarkerAxes");
            m_preview = new ViveTrackerVisualization(transform, m_head);
            m_camera = new TrackerMarkerCamera(transform, allowMotionDuringDetection: true);
            m_hands = new TrackerMarkerHandInput(m_head);
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
            UmiTrackerMarkerCalibrationStore.TryLoad(RootPath, UmiTrackerMarkerCalibrationStore.RightRole,
                out m_rightSaved, out _);
            UmiTrackerMarkerCalibrationStore.TryLoad(RootPath, UmiTrackerMarkerCalibrationStore.LeftRole,
                out m_leftSaved, out _);
            m_receiver.Start();
            if (OVRManager.display != null) OVRManager.display.RecenteredPose += InvalidateQuestContinuity;
            if (OVRManager.instance != null) OVRManager.instance.AllowRecenter = false;
            Debug.Log("UMI-EE Marker Calibration ready: RightUMI/LeftUMI, DICT_6X6_100 ID 0, 0.08 m.");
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
            if (m_previousTracked && !m_headTracked) InvalidateQuestContinuity();
            m_previousTracked = m_headTracked;
            m_camera.Update();
            m_view.SetCameraPreview(m_camera.PreviewTexture);
            m_observation = m_headTracked && m_camera.TryGetLatest(Time.realtimeSinceStartupAsDouble,
                out var observation) ? observation : null;
            m_receiver.TryGetLatestFrame(out m_frame);
            SelectRoleTrackers();
            var now = Time.realtimeSinceStartupAsDouble;
            m_right.Observe(m_frame, m_observation, now);
            m_left.Observe(m_frame, m_observation, now);
            m_markerVisual.Update(m_observation?.WorldMarker);
            UpdatePreview();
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

        private void SelectRoleTrackers()
        {
            SelectRoleTracker(m_right);
            SelectRoleTracker(m_left);
        }

        private void SelectRoleTracker(UmiTrackerMarkerCalibrationSession session)
        {
            if (session.Serial != null || m_frame == null) return;
            session.Select(m_frame.Roles.Where(entry => entry.Value == session.Role &&
                    m_frame.SteamVrPoses.ContainsKey(entry.Key)).Select(entry => entry.Key)
                .OrderBy(serial => serial, StringComparer.Ordinal).FirstOrDefault());
        }

        private void HandleAction(int action)
        {
            m_saveError = null;
            var right = action < 2;
            var session = right ? m_right : m_left;
            m_activeRole = session.Role;
            if (action == 0 || action == 2)
            {
                session.Capture(Time.realtimeSinceStartupAsDouble);
                return;
            }
            if (!session.Solve()) return;
            try
            {
                var path = UmiTrackerMarkerCalibrationStore.Save(RootPath, session.Role, session.Serial,
                    session.StreamId, session.Origin, session.Result, session.Samples);
                UmiTrackerMarkerCalibrationStore.TryLoad(RootPath, session.Role, out var saved, out _);
                if (right) m_rightSaved = saved; else m_leftSaved = saved;
                UpdatePreview();
                Debug.Log("UMICalibration2 saved constant: " + path);
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is InvalidOperationException || error is ArgumentException)
            {
                m_saveError = "SAVE FAILED: " + error.Message;
                Debug.LogError(m_saveError);
            }
        }

        private void UpdatePreview()
        {
            TrackerMarkerRuntimeAlignment.ObserveStream(m_frame);
            var eePoses = new Dictionary<string, Pose>();
            if (m_headTracked && TrackerMarkerRuntimeAlignment.TryGet(out var alignment))
            {
                if (UmiTrackerMarkerPoseResolver.TryResolveWorldEe(m_frame, alignment, m_rightSaved,
                        out var rightEe))
                {
                    eePoses.Add("Right EE", rightEe);
                }
                if (UmiTrackerMarkerPoseResolver.TryResolveWorldEe(m_frame, alignment, m_leftSaved,
                        out var leftEe))
                {
                    eePoses.Add("Left EE", leftEe);
                }
            }
            m_preview.UpdateWorldPoses(eePoses, "UMI EE");
        }

        private void UpdateStatus()
        {
            m_view.SetStatus("UMI-EE MARKER CALIBRATION\n" +
                "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                "Move each rigid tracker+marker through varied pitch/yaw/roll\n" +
                m_receiver.GetStatusText(true) + "\n" + m_camera.Status + "\n" +
                RoleStatus(m_right, m_rightSaved) + "\n" + RoleStatus(m_left, m_leftSaved) + "\n" +
                TrackerMarkerRuntimeAlignment.Status + "\n" + m_preview.Status +
                (string.IsNullOrEmpty(m_saveError) ? "" : "\n" + m_saveError));
        }

        private static string RoleStatus(UmiTrackerMarkerCalibrationSession session,
            UmiTrackerMarkerCalibrationRecord saved)
        {
            var value = $"{session.Role}: samples {session.SampleCount} / " +
                        (saved == null ? "NOT SAVED" : "JSON SAVED");
            return value + "\n" + session.Message;
        }

        private void InvalidateQuestContinuity()
        {
            m_right.Reset();
            m_left.Reset();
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
