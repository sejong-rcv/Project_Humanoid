using System;
using System.Diagnostics;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingPoseSource : IDisposable
    {
        private readonly ViveTrackerStatusReceiver m_receiver;
        private readonly UmiMarkerCalibrationRecord m_left;
        private readonly UmiMarkerCalibrationRecord m_right;
        private readonly long m_clockTicks = Stopwatch.GetTimestamp();
        private readonly long m_clockUtcTicks = DateTime.UtcNow.Ticks;
        private long m_sequence = -1;
        private Pose? m_fixedAnchor;
        private string m_anchorSerial;
        private readonly UmiEePoseHistory m_history = new UmiEePoseHistory();
        public CoordinateCalibrationRuntimeAlignment.Snapshot Alignment { get; private set; }
        public string Status { get; private set; }
        public bool IsReady { get; private set; }
        public ViveTrackerStatusFrame LiveFrame { get; private set; }
        public Pose? WorldFromSteamVr { get; private set; }
        public Pose? LeftWorldEe { get; private set; }
        public Pose? RightWorldEe { get; private set; }

        public UmiRecordingPoseSource(string endpoint)
        {
            if (!UmiCalibrationTrimBaseLoader.TryLoad(Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath),
                    out var right, out var left, out var status) ||
                !UmiCalibrationTrimStore.TryLoad(SceneArtifactPaths.Root(SceneArtifactPaths.UmiTrim),
                    out var trims, out status))
            {
                Status = status + " / Save UMI Calibration Trim first";
                return;
            }
            m_left = UmiCalibrationTrimStore.Apply(left, trims.Left);
            m_right = UmiCalibrationTrimStore.Apply(right, trims.Right);
            m_receiver = new ViveTrackerStatusReceiver(endpoint, 0.2d);
            m_receiver.Start();
            Status = "Waiting for Coordinate Calibration and both UMI trackers";
        }

        public void Poll()
        {
            IsReady = false;
            LiveFrame = null;
            WorldFromSteamVr = LeftWorldEe = RightWorldEe = null;
            if (m_receiver == null) return;
            if (!m_receiver.TryGetLatestFrame(out var frame, out var receivedTicks))
            {
                Status = "Waiting for live VIVE trackers";
                return;
            }
            CoordinateCalibrationRuntimeAlignment.ObserveStream(frame);
            if (!CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment))
            {
                Status = "Apply Coordinate Calibration first";
                return;
            }
            if (!ReferenceEquals(Alignment, alignment))
            {
                Alignment = alignment;
                m_history.Clear();
                m_fixedAnchor = null;
                m_sequence = -1;
            }
            var hasAnchor = TryWorldFromSteamVr(frame, out var worldFromSteamVr);
            Pose? left = null;
            Pose? right = null;
            if (hasAnchor)
            {
                LiveFrame = frame;
                WorldFromSteamVr = worldFromSteamVr;
                var markerFromWorld = HmdViveHandEyeSolver.Inverse(alignment.WorldMarker);
                if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                        frame, worldFromSteamVr, m_left, out var worldLeft))
                {
                    LeftWorldEe = worldLeft;
                    left = HmdViveHandEyeSolver.Compose(markerFromWorld, worldLeft);
                }
                if (UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                        frame, worldFromSteamVr, m_right, out var worldRight))
                {
                    RightWorldEe = worldRight;
                    right = HmdViveHandEyeSolver.Compose(markerFromWorld, worldRight);
                }
            }
            IsReady = left.HasValue && right.HasValue;
            Status = IsReady ? "Both calibrated UMI EE poses ready" : "Tracking missing: WorldAnker / LeftUMI / RightUMI";
            if (frame.Sequence == m_sequence) return;
            m_sequence = frame.Sequence;
            var utcTicks = m_clockUtcTicks + (long)((receivedTicks - m_clockTicks) /
                (double)Stopwatch.Frequency * TimeSpan.TicksPerSecond);
            m_history.Add(new UmiEePoseSample(utcTicks, frame.Sequence, left, right));
        }

        private bool TryWorldFromSteamVr(ViveTrackerStatusFrame frame, out Pose worldFromSteamVr)
        {
            worldFromSteamVr = default;
            string serial = null;
            Pose anchor = default;
            foreach (var role in frame.Roles)
            {
                if (role.Value != MarkerBoardCalibrationStore.TrackerRole ||
                    (m_fixedAnchor.HasValue && role.Key != m_anchorSerial) ||
                    !frame.SteamVrPoses.TryGetValue(role.Key, out var raw)) continue;
                if (serial != null) return false;
                serial = role.Key;
                anchor = ViveTrackerStatusFrame.ToUnityPose(raw);
            }
            if (serial == null) return false;
            if (!m_fixedAnchor.HasValue)
            {
                m_anchorSerial = serial;
                m_fixedAnchor = HmdViveHandEyeSolver.Compose(Alignment.WorldFromSteamVr, anchor);
            }
            worldFromSteamVr = HmdViveHandEyeSolver.Compose(m_fixedAnchor.Value,
                HmdViveHandEyeSolver.Inverse(anchor));
            return true;
        }

        public UmiEePoseMatch Match(long cameraUtcTicks) => m_history.Match(cameraUtcTicks);

        public JObject Describe() => new JObject
        {
            ["pose_frame"] = "coordinate_marker_flu",
            ["pose_axes"] = "x=marker Unity +Z, y=marker Unity -X, z=marker Unity +Y",
            ["quaternion_order"] = "xyzw",
            ["units"] = "meters",
            ["hand_mapping"] = "LeftUMI -> left_ee, RightUMI -> right_ee (no crossing)",
            ["pose_source"] = "VIVE tracker * packaged T_Tracker_EE * saved UMI Calibration Trim; no IK",
            ["synchronization"] = "camera exposure UTC with linearly interpolated Quest-local VIVE receive times; network/capture latency is uncorrected",
            ["maximum_pose_sample_gap_ms"] = 100,
            ["stream_id"] = Alignment.StreamId,
            ["origin"] = Alignment.Origin,
            ["left_tracker_serial"] = m_left.TrackerSerial,
            ["right_tracker_serial"] = m_right.TrackerSerial,
            ["world_anker_serial"] = m_anchorSerial,
            ["T_UnityWorld_CoordinateMarker"] = MarkerBoardCalibrationPoseUtility.Write(Alignment.WorldMarker),
            ["T_UnityWorld_SteamVr"] = MarkerBoardCalibrationPoseUtility.Write(Alignment.WorldFromSteamVr),
            ["T_UnityWorld_FixedWorldAnker"] = MarkerBoardCalibrationPoseUtility.Write(m_fixedAnchor.Value),
            ["T_LeftTracker_EE_Unity"] = MarkerBoardCalibrationPoseUtility.Write(m_left.TrackerFromMarker),
            ["T_RightTracker_EE_Unity"] = MarkerBoardCalibrationPoseUtility.Write(m_right.TrackerFromMarker)
        };

        public void Dispose() => m_receiver?.Dispose();
    }
}
