using System;
using System.IO;
using Meta.XR;
using PassthroughCameraSamples.CoordinateCalibration;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRgbRecordingManager : MonoBehaviour
    {
        [SerializeField] private string m_trackerEndpoint = "tcp://223.195.39.191:5555";
        private readonly UmiRecordingCountdown m_countdown = new UmiRecordingCountdown();
        private UmiRecordingFrameBuffer m_frames;
        private UmiRecordingPoseSource m_poses;
        private UmiRecordingVisualization m_visualization;
        private UmiRecordingView m_view;
        private PassthroughCameraAccess m_camera;
        private UmiMp4RecordingSession m_session;
        private CoordinateCalibrationRuntimeAlignment.Snapshot m_recordingAlignment;
        private bool m_recording;
        private bool m_finishing;
        private bool m_returnToMenu;
        private string m_failure;
        private string m_lastResult;
        private UmiRecordingFrameClock m_frameClock;

        private void Start()
        {
            var head = GameObject.Find("CenterEyeAnchor")?.transform;
            if (head == null) { enabled = false; Debug.LogError("UMI RGB Recording: CenterEyeAnchor missing"); return; }
            m_view = new UmiRecordingView(head);
            m_poses = new UmiRecordingPoseSource(m_trackerEndpoint);
            m_visualization = new UmiRecordingVisualization(transform, head);
            var cameraObject = new GameObject("UmiRecordingLeftCamera");
            cameraObject.SetActive(false);
            cameraObject.transform.SetParent(transform, false);
            m_camera = cameraObject.AddComponent<PassthroughCameraAccess>();
            m_camera.enabled = false;
            m_camera.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            m_camera.RequestedResolution = new Vector2Int(1280, 960);
            m_camera.MaxFramerate = 30;
            cameraObject.SetActive(true);
            m_camera.enabled = true;
            if (OVRManager.instance != null) OVRManager.instance.AllowRecenter = false;
        }

        private void LateUpdate()
        {
            if (m_view == null) return;
            try { UpdateRecording(); }
            catch (Exception error)
            {
                Debug.LogException(error);
                StopRecording(error.Message);
            }
        }

        private void UpdateRecording()
        {
            m_poses.Poll();
            var focused = OVRManager.hasVrFocus && OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head);
            m_visualization.UpdateTrackers(focused ? m_poses.LiveFrame : null, m_poses.WorldFromSteamVr);
            m_visualization.UpdateEe(focused ? m_poses.LeftWorldEe : null, focused ? m_poses.RightWorldEe : null);
            var stopPressed = OVRInput.GetDown(OVRInput.RawButton.Y);
            if (stopPressed) StopRecording();
            if (OVRInput.GetDown(OVRInput.RawButton.Start)) { m_returnToMenu = true; StopRecording(); }
            if (!focused && (m_recording || m_countdown.IsPending)) StopRecording("Headset focus/tracking lost");
            if (m_session != null)
            {
                if (m_session.Error != null) { m_frames.Abort(); StopRecording(m_session.Error); }
                if (m_recording && (!CoordinateCalibrationRuntimeAlignment.TryGet(out var current) ||
                        !ReferenceEquals(current, m_recordingAlignment)))
                    StopRecording("Coordinate Calibration changed; reapply calibration");
                FlushFrames();
                if (m_recording && m_session.IsReady) CaptureFrame();
                if (m_recording && (!m_camera.IsPlaying ||
                        (m_session.IsReady && m_frameClock.IsStalled(Time.unscaledTimeAsDouble))))
                    StopRecording("Left RGB camera stopped or no new frame for 1 second");
                if (m_finishing && m_frames.IsDrained) m_session.Complete(m_failure, m_frames.SkippedFrames);
                if (m_session.IsFinished && m_frames.PendingCount == 0) FinishSession();
            }
            if (m_returnToMenu && m_session == null) { SceneManager.LoadScene("StartScene"); return; }
            var ready = focused && m_poses.IsReady && m_camera.IsPlaying && SystemInfo.supportsAsyncGPUReadback;
            if (m_countdown.IsPending)
            {
                if (!ready) StopRecording("Camera or calibrated trackers unavailable");
                else if (m_countdown.TakeStart(Time.unscaledTimeAsDouble)) BeginRecording();
                else { m_view.Countdown(m_countdown.Remaining(Time.unscaledTimeAsDouble)); return; }
            }
            if (m_session == null && focused && !stopPressed && OVRInput.GetDown(OVRInput.RawButton.X))
            {
                if (ready)
                {
                    m_lastResult = null;
                    m_failure = null;
                    m_countdown.Begin(Time.unscaledTimeAsDouble);
                    m_view.Countdown(3);
                    return;
                }
                m_lastResult = "Cannot start: camera and both calibrated UMI trackers must be ready";
            }
            if (m_session != null)
                m_view.Show(m_recording ? $"REC  {m_session.WrittenFrames} frames / 30 Hz target\n{m_poses.Status}\nLeft Y: stop"
                    : "Saving MP4 and EE trajectory...", m_recording ? new Color(1f, 0.5f, 0.4f) : Color.white);
            else m_view.Show(m_lastResult ?? $"UMI RGB RECORDING\n{(m_camera.IsPlaying ? m_poses.Status : "Waiting for left RGB camera")}\nLeft X: start   Left Y: stop",
                m_failure == null ? Color.white : new Color(1f, 0.6f, 0.4f));
        }

        private void BeginRecording()
        {
            m_recordingAlignment = m_poses.Alignment;
            var metadata = m_poses.Describe();
            metadata["camera"] = "Quest left passthrough RGB";
            metadata["camera_pose_source"] = "PassthroughCameraAccess.GetCameraPose at camera exposure Timestamp; not current HMD pose";
            metadata["camera_pose_frame"] = "coordinate_marker_flu";
            metadata["camera_pose_local_axes"] = "FLU: +X=optical forward, +Y=optical left, +Z=optical up; not OpenCV RDF";
            var intrinsics = m_camera.Intrinsics;
            metadata["camera_intrinsics"] = new Newtonsoft.Json.Linq.JObject
            {
                ["focal_length_xy"] = new Newtonsoft.Json.Linq.JArray(intrinsics.FocalLength.x, intrinsics.FocalLength.y),
                ["principal_point_xy"] = new Newtonsoft.Json.Linq.JArray(intrinsics.PrincipalPoint.x, intrinsics.PrincipalPoint.y),
                ["sensor_resolution_xy"] = new Newtonsoft.Json.Linq.JArray(intrinsics.SensorResolution.x, intrinsics.SensorResolution.y)
            };
            m_session = new UmiMp4RecordingSession(Path.Combine(Application.persistentDataPath, "UMIRgbRecording"),
                m_camera.CurrentResolution, metadata);
            m_recording = true;
            m_finishing = false;
            m_frames = new UmiRecordingFrameBuffer();
            m_frameClock = new UmiRecordingFrameClock(DateTime.UtcNow.Ticks, Time.unscaledTimeAsDouble);
        }

        private void CaptureFrame()
        {
            if (!m_camera.IsUpdatedThisFrame) return;
            var ticks = m_camera.Timestamp.Ticks;
            if (!m_frameClock.TryAccept(ticks, Time.unscaledTimeAsDouble)) return;
            var observed = DateTime.UtcNow.Ticks;
            var age = (observed - ticks) / (double)TimeSpan.TicksPerSecond;
            if (age < -0.1d || age > 0.5d) { StopRecording("Camera timestamp is outside the local UTC time window"); return; }
            var index = m_frames.BeginCapture();
            if (index < 0) return;
            try
            {
                var poses = m_poses.Match(ticks);
                var cameraPose = UmiRecordingCameraPose.InMarker(m_camera.GetCameraPose(), m_recordingAlignment.WorldMarker);
                AsyncGPUReadback.Request(m_camera.GetTexture(), 0, TextureFormat.RGBA32, request =>
                {
                    UmiRecordedFrame frame = null;
                    try
                    {
                        if (request.hasError) throw new InvalidOperationException("Camera GPU readback failed");
                        frame = new UmiRecordedFrame(index, ticks, observed, request.GetData<sbyte>().ToArray(), poses, cameraPose);
                    }
                    catch (Exception error) { m_frames.Abort(); StopRecording(error.Message); }
                    finally { m_frames.EndCapture(frame); }
                });
            }
            catch
            {
                m_frames.EndCapture(null);
                m_frames.Abort();
                throw;
            }
        }

        private void FlushFrames()
        {
            m_frames.Flush(m_session.TryWrite);
        }

        private void StopRecording(string failure = null)
        {
            m_countdown.Cancel();
            m_recording = false;
            m_finishing = m_session != null;
            if (failure != null) { m_failure = m_failure ?? failure; m_lastResult = FailureStatus(); }
            else if (m_session == null) m_lastResult = "Cancelled\nLeft X: start";
        }

        private void FinishSession()
        {
            m_failure = m_failure ?? m_session.Error;
            m_lastResult = m_failure == null
                ? $"Saved {m_session.WrittenFrames} frames\n{Path.GetFileName(m_session.DirectoryPath)}\nLeft X: new recording"
                : FailureStatus();
            m_session.Dispose();
            m_session = null;
            m_finishing = false;
        }

        private string FailureStatus()
        {
            var cause = (m_failure ?? "Recording unavailable").Split('\n')[0];
            if (cause.Length > 100) cause = cause.Substring(0, 97) + "...";
            return "Stopped: " + cause + "\nCheck camera / trackers. Left X: retry";
        }

        private void OnApplicationPause(bool paused)
        {
            if (paused) DrainAndStop("Application paused");
        }

        private void DrainAndStop(string reason)
        {
            StopRecording(reason);
            if (m_session == null) return;
            AsyncGPUReadback.WaitAllRequests();
            var draining = System.Diagnostics.Stopwatch.StartNew();
            while (!m_frames.IsDrained && m_session.Error == null && draining.ElapsedMilliseconds < 3000)
            {
                FlushFrames();
                if (!m_frames.IsDrained) System.Threading.Thread.Sleep(2);
            }
            if (!m_frames.IsDrained) m_frames.Abort();
            m_session.Complete(m_failure, m_frames.SkippedFrames);
            m_session.Dispose();
            m_session = null;
        }

        private void OnDestroy()
        {
            DrainAndStop("Scene closed");
            m_poses?.Dispose();
            m_visualization?.Dispose();
            m_view?.Dispose();
        }
    }
}
