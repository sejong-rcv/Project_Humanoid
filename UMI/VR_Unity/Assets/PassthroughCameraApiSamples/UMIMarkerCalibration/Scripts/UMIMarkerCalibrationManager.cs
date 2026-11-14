using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using NetMQ;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.UMIMarkerCalibration
{
    public sealed class UMIMarkerCalibrationManager : MonoBehaviour
    {
        private const string WorldAnkerRole = "WorldAnker";
        private static readonly string[] Titles =
        {
            "X  Capture RightUMI", "A  Solve + save RightUMI",
            "Y  Capture LeftUMI", "B  Solve + save LeftUMI"
        };
        private static readonly string[] RawCameraTrackerRoles =
        {
            UmiMarkerCalibrationStore.RightRole,
            UmiMarkerCalibrationStore.LeftRole
        };

        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.191:5555";
        private readonly UmiMarkerCalibrationSession m_right =
            new UmiMarkerCalibrationSession(UmiMarkerCalibrationStore.RightRole);
        private readonly UmiMarkerCalibrationSession m_left =
            new UmiMarkerCalibrationSession(UmiMarkerCalibrationStore.LeftRole);
        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private ViveTrackerStatusReceiver m_receiver;
        private ViveTrackerVisualization m_preview;
        private HmdViveCalibrationView m_view;
        private MarkerBoardCalibrationVisualHelper m_markerVisual;
        private MarkerBoardCalibrationCamera m_camera;
        private MarkerBoardCalibrationHandInput m_hands;
        private ViveTrackerCameraOverlay m_cameraOverlay;
        private ViveTrackerStatusFrame m_frame;
        private MarkerBoardCalibrationObservation? m_observation;
        private UmiMarkerCalibrationRecord m_rightSaved;
        private UmiMarkerCalibrationRecord m_leftSaved;
        private Pose? m_rightEeWorld;
        private Pose? m_leftEeWorld;
        private Pose? m_lockedWorldFromSteamVr;
        private Pose? m_fixedWorldAnkerWorld;
        private Pose? m_lastWorldAnkerSteamVr;
        private string m_fixedWorldAnkerSerial;
        private string m_worldAnkerLockStatus = "WorldAnker lock: Coordinate Calibration required";
        private string m_activeRole = UmiMarkerCalibrationStore.RightRole;
        private string m_saveError;
        private bool m_headTracked;
        private bool m_previousTracked;
        private bool m_stopped;
        private float m_nextStatus;

        private string RootPath => Path.Combine(Application.persistentDataPath,
            UmiMarkerCalibrationStore.DirectoryName);

        private void Start()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            if (m_head == null) { Debug.LogError("UMI Marker Calibration: CenterEyeAnchor missing."); return; }
            m_view = new HmdViveCalibrationView(m_head, Titles, "UMIMarkerCalibrationUI", 0.06f, 0.12f, true);
            m_view.RequireSelection = true;
            m_view.Clicked += HandleAction;
            ConfigureSavedArtifacts();
            m_markerVisual = new MarkerBoardCalibrationVisualHelper(transform, "UMIMarkerCalibrationMarkerAxes");
            m_preview = new ViveTrackerVisualization(transform, m_head);
            m_camera = new MarkerBoardCalibrationCamera(transform, allowMotionDuringDetection: true);
            m_cameraOverlay = new ViveTrackerCameraOverlay(transform);
            m_hands = new MarkerBoardCalibrationHandInput(m_head);
            m_receiver = new ViveTrackerStatusReceiver(m_trackerEndpoint, 0.15f);
            TryLoadEeCalibration(RootPath, UmiMarkerCalibrationStore.RightRole, out m_rightSaved);
            TryLoadEeCalibration(RootPath, UmiMarkerCalibrationStore.LeftRole, out m_leftSaved);
            m_receiver.Start();
            if (OVRManager.display != null) OVRManager.display.RecenteredPose += InvalidateQuestContinuity;
            if (OVRManager.instance != null) OVRManager.instance.AllowRecenter = false;
            Debug.Log("UMI Marker Calibration ready: RightUMI/LeftUMI, DICT_6X6_100 ID 0, 0.08 m.");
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
            CoordinateCalibrationRuntimeAlignment.ObserveStream(m_frame);
            SelectRoleTrackers();
            var now = Time.realtimeSinceStartupAsDouble;
            UpdateWorldAnkerLock();
            m_right.Observe(m_frame, m_observation, now, m_lockedWorldFromSteamVr);
            m_left.Observe(m_frame, m_observation, now, m_lockedWorldFromSteamVr);
            m_markerVisual.Update(m_observation?.WorldMarker);
            UpdatePreview();
            UpdateRawCameraOverlay();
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

        private void SelectRoleTracker(UmiMarkerCalibrationSession session)
        {
            if (session.Serial != null || m_frame == null) return;
            session.Select(m_frame.Roles.Where(entry => entry.Value == session.Role &&
                    m_frame.SteamVrPoses.ContainsKey(entry.Key)).Select(entry => entry.Key)
                .OrderBy(serial => serial, StringComparer.Ordinal).FirstOrDefault());
        }

        private void UpdateWorldAnkerLock()
        {
            m_lockedWorldFromSteamVr = null;
            if (!m_headTracked)
            {
                m_worldAnkerLockStatus = "WorldAnker lock: Quest tracking unavailable";
                return;
            }
            if (!CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment))
            {
                ResetWorldAnkerLock("WorldAnker lock: Coordinate Calibration required");
                return;
            }
            if (TryResolveLockedWorldFromSteamVr(m_frame, alignment, out var lockedWorldFromSteamVr))
                m_lockedWorldFromSteamVr = lockedWorldFromSteamVr;
        }

        private bool TryResolveLockedWorldFromSteamVr(
            ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment,
            out Pose lockedWorldFromSteamVr)
        {
            lockedWorldFromSteamVr = default;
            if (alignment == null || frame == null || frame.StreamId != alignment.StreamId ||
                frame.Origin != alignment.Origin)
            {
                m_worldAnkerLockStatus = "WorldAnker lock: waiting for Coordinate Calibration stream";
                return false;
            }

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
                if (entry.Value != WorldAnkerRole ||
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

        private void ResetWorldAnkerLock(string status)
        {
            m_lockedWorldFromSteamVr = null;
            m_fixedWorldAnkerWorld = null;
            m_lastWorldAnkerSteamVr = null;
            m_fixedWorldAnkerSerial = null;
            m_worldAnkerLockStatus = status;
        }

        private void HandleAction(int action)
        {
            m_saveError = null;
            if (!m_lockedWorldFromSteamVr.HasValue || !CoordinateCalibrationRuntimeAlignment.TryGet(out _))
            {
                m_saveError = "BLOCKED: Coordinate Calibration + WorldAnker lock required";
                return;
            }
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
                var path = UmiMarkerCalibrationStore.Save(RootPath, session.Role, session.Serial,
                    session.StreamId, session.Origin, session.Result, session.Samples);
                TryLoadEeCalibration(RootPath, session.Role, out var saved);
                if (right) m_rightSaved = saved; else m_leftSaved = saved;
                UpdatePreview();
                Debug.Log("UMIMarkerCalibration saved constant: " + path);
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
            m_rightEeWorld = null;
            m_leftEeWorld = null;
            var eePoses = new Dictionary<string, Pose>();
            if (m_headTracked && m_lockedWorldFromSteamVr.HasValue)
            {
                if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                        m_frame, m_lockedWorldFromSteamVr.Value, m_rightSaved,
                        out var rightEe))
                {
                    m_rightEeWorld = rightEe;
                    eePoses.Add("Right EE", rightEe);
                }
                if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                        m_frame, m_lockedWorldFromSteamVr.Value, m_leftSaved,
                        out var leftEe))
                {
                    m_leftEeWorld = leftEe;
                    eePoses.Add("Left EE", leftEe);
                }
            }
            m_preview.UpdateWorldPoses(eePoses, "UMI EE");
        }

        private void ReloadSavedMarkers()
        {
            TryLoadEeCalibration(RootPath, UmiMarkerCalibrationStore.RightRole, out m_rightSaved);
            TryLoadEeCalibration(RootPath, UmiMarkerCalibrationStore.LeftRole, out m_leftSaved);
            UpdatePreview();
            m_saveError = "Saved hand calibration loaded. Live preview updated.";
        }

        private void ConfigureSavedArtifacts() => m_view.ConfigureSavedArtifacts("UMI Marker Calibration",
            SceneArtifactCatalog.UmiMarker(RootPath, UmiMarkerCalibrationStore.RightRole, ReloadSavedMarkers),
            SceneArtifactCatalog.UmiMarker(RootPath, UmiMarkerCalibrationStore.LeftRole, ReloadSavedMarkers));

        private void UpdateRawCameraOverlay()
        {
            if (m_camera == null || !m_camera.TryGetProjection(out var projection))
            {
                HideRawCameraOverlay();
                return;
            }
            RenderRawCameraOverlay(projection);
        }

        private void RenderRawCameraOverlay(MarkerBoardCalibrationCameraProjection projection)
        {
            if (m_cameraOverlay == null || m_view == null || !m_view.CameraPreviewVisible ||
                !m_headTracked || !m_lockedWorldFromSteamVr.HasValue)
            {
                HideRawCameraOverlay();
                return;
            }

            m_cameraOverlay.Update(m_frame, m_lockedWorldFromSteamVr.Value, projection, true,
                m_leftEeWorld, m_rightEeWorld, RawCameraTrackerRoles);
            m_view.SetCameraOverlay(m_cameraOverlay.Texture);
        }

        private void HideRawCameraOverlay()
        {
            m_cameraOverlay?.Hide();
            m_view?.SetCameraOverlay(null);
        }

        private static bool TryLoadEeCalibration(string rootPath, string role,
            out UmiMarkerCalibrationRecord calibration)
        {
            calibration = null;
            if (!UmiMarkerCalibrationStore.TryLoad(rootPath, role, out var saved, out _))
            {
                return false;
            }

            calibration = UmiTrackerEeAxisCorrection.Apply(saved);
            return calibration != null;
        }

        private void UpdateStatus()
        {
            m_view.SetStatus("UMI MARKER CALIBRATION\n" +
                "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                "Move each rigid tracker+marker through varied pitch/yaw/roll\n" +
                m_receiver.GetStatusText(true) + "\n" + m_camera.Status + "\n" +
                m_worldAnkerLockStatus + "\n" +
                RoleStatus(m_right, m_rightSaved) + "\n" + RoleStatus(m_left, m_leftSaved) + "\n" +
                CoordinateCalibrationRuntimeAlignment.Status + "\n" + m_preview.Status +
                (string.IsNullOrEmpty(m_saveError) ? "" : "\n" + m_saveError));
        }

        private static string RoleStatus(UmiMarkerCalibrationSession session,
            UmiMarkerCalibrationRecord saved)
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
            m_rightEeWorld = null;
            m_leftEeWorld = null;
            ResetWorldAnkerLock("WorldAnker lock: Coordinate Calibration required");
            m_markerVisual?.Update(null);
            m_preview?.Hide();
            HideRawCameraOverlay();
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
            m_view?.SetCameraOverlay(null);
            m_preview?.Hide();
            m_cameraOverlay?.Hide();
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
