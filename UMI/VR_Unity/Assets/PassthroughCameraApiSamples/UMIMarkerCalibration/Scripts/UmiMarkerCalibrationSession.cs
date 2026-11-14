using System.Collections.Generic;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMIMarkerCalibration
{
    public sealed class UmiMarkerCalibrationSession
    {
        private const double MaximumObservationAge = 0.5d;
        private readonly string m_role;
        private readonly List<MarkerBoardCalibrationPosePair> m_samples = new List<MarkerBoardCalibrationPosePair>();
        private readonly List<HmdVivePosePair> m_solverSamples = new List<HmdVivePosePair>();
        private readonly MarkerBoardCalibrationTrackerHistory m_history;
        private readonly MarkerBoardCalibrationTrackerHistory m_lockedHistory;
        private ViveTrackerStatusFrame m_frame;
        private MarkerBoardCalibrationObservation? m_observation;
        private long m_lastCameraSequence = -1;

        public UmiMarkerCalibrationSession(string role)
        {
            m_role = role;
            m_history = new MarkerBoardCalibrationTrackerHistory(role);
            m_lockedHistory = new MarkerBoardCalibrationTrackerHistory(role);
            Message = role + ": waiting for tracker and marker";
        }

        public string Role => m_role;
        public string Serial { get; private set; }
        public string StreamId { get; private set; }
        public string Origin { get; private set; }
        public string Message { get; private set; }
        public int SampleCount => m_samples.Count;
        public MarkerBoardCalibrationResult Result { get; private set; }
        public IReadOnlyList<MarkerBoardCalibrationPosePair> Samples => m_samples.AsReadOnly();

        public void Select(string serial)
        {
            if (Serial == serial) return;
            Serial = string.IsNullOrWhiteSpace(serial) ? null : serial;
            Reset(Serial == null ? m_role + ": tracker unavailable" : m_role + ": ready; capture varied poses");
        }

        public void Observe(ViveTrackerStatusFrame frame, MarkerBoardCalibrationObservation? observation, double now)
        {
            Observe(frame, observation, now, Pose.identity);
        }

        public void Observe(ViveTrackerStatusFrame frame, MarkerBoardCalibrationObservation? observation, double now,
            Pose? lockedWorldFromSteamVr)
        {
            if (frame != null && (StreamId != frame.StreamId || Origin != frame.Origin))
            {
                if (StreamId != null) Reset(m_role + ": stream/origin changed; samples cleared");
                StreamId = frame.StreamId;
                Origin = frame.Origin;
                m_history.Clear();
                m_lockedHistory.Clear();
            }
            if (frame == null || Serial == null || !frame.Roles.TryGetValue(Serial, out var role) ||
                role != m_role || !frame.SteamVrPoses.ContainsKey(Serial))
            {
                m_history.Clear();
                m_lockedHistory.Clear();
            }
            m_history.Observe(frame, Serial, now);
            if (lockedWorldFromSteamVr.HasValue && frame != null && Serial != null &&
                frame.Roles.TryGetValue(Serial, out var lockedRole) && lockedRole == m_role &&
                frame.SteamVrPoses.TryGetValue(Serial, out var rawTracker))
            {
                var tracker = ViveTrackerStatusFrame.ToUnityPose(rawTracker);
                var lockedTracker = HmdViveHandEyeSolver.Compose(lockedWorldFromSteamVr.Value, tracker);
                m_lockedHistory.ObservePose(lockedTracker, frame.Sequence, now);
            }
            else
            {
                m_lockedHistory.Clear();
            }
            m_frame = frame;
            m_observation = observation;
        }

        public bool Capture(double now)
        {
            if (Serial == null) return Fail(m_role + ": tracker unavailable");
            if (m_frame == null || !m_frame.Roles.TryGetValue(Serial, out var role) || role != m_role ||
                !m_frame.SteamVrPoses.ContainsKey(Serial)) return Fail(m_role + ": current pose unavailable");
            if (!m_observation.HasValue) return Fail(m_role + ": fresh marker required");
            var item = m_observation.Value;
            if (item.Sequence < 0 || string.IsNullOrWhiteSpace(item.CameraTimestamp) ||
                !MarkerBoardCalibrationPoseUtility.Finite(item.WorldMarker) || !MarkerBoardCalibrationPoseUtility.Finite(item.WorldCamera))
                return Fail(m_role + ": invalid marker observation");
            if (item.Sequence <= m_lastCameraSequence) return Fail(m_role + ": this camera frame was already captured");
            if (double.IsNaN(now) || double.IsInfinity(now) || double.IsNaN(item.ReceivedAt) ||
                double.IsInfinity(item.ReceivedAt) || item.ReceivedAt > now || now - item.ReceivedAt > MaximumObservationAge)
                return Fail(m_role + ": marker observation stale");
            if (!m_history.TryMovingPoseAt(item.ReceivedAt, now, out var tracker, out var trackerSequence))
                return Fail(m_role + ": tracker history missing near camera capture");
            if (!m_lockedHistory.TryMovingPoseAt(item.ReceivedAt, now, out var lockedTracker, out _))
                return Fail(m_role + ": Coordinate Calibration and WorldAnker lock required");
            m_samples.Add(new MarkerBoardCalibrationPosePair(item.WorldMarker, tracker, item.Sequence,
                trackerSequence, item.CameraTimestamp));
            m_solverSamples.Add(new HmdVivePosePair(item.WorldMarker, lockedTracker, trackerSequence));
            m_lastCameraSequence = item.Sequence;
            Result = null;
            Message = $"{m_role}: captured {SampleCount}; vary pitch/yaw/roll";
            return true;
        }

        public bool Solve()
        {
            if (!HmdViveHandEyeSolver.TrySolveRobust(m_solverSamples, out var value, out var error, out var rejected))
            {
                Result = null;
                Message = m_role + ": " + error;
                return false;
            }
            Result = MarkerBoardCalibrationResult.From(value);
            Message = $"{m_role}: solved; excluded {rejected}, RMS " +
                      $"{Result.PositionRmsMeters * 1000f:F1} mm / {Result.RotationRmsDegrees:F2} deg";
            return true;
        }

        public void Reset(string message = null)
        {
            m_samples.Clear();
            m_solverSamples.Clear();
            m_history.Clear();
            m_lockedHistory.Clear();
            m_frame = null;
            m_observation = null;
            m_lastCameraSequence = -1;
            Result = null;
            Message = message ?? m_role + ": samples cleared; saved JSON unchanged";
        }

        private bool Fail(string message)
        {
            Message = message;
            return false;
        }
    }
}
