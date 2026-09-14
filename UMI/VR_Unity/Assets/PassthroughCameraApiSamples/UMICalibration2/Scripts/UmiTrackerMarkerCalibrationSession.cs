using System.Collections.Generic;
using System.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;

namespace PassthroughCameraSamples.UMICalibration2
{
    public sealed class UmiTrackerMarkerCalibrationSession
    {
        private const double MaximumObservationAge = 0.5d;
        private readonly string m_role;
        private readonly List<TrackerMarkerPosePair> m_samples = new List<TrackerMarkerPosePair>();
        private readonly TrackerMarkerTrackerHistory m_history;
        private ViveTrackerStatusFrame m_frame;
        private TrackerMarkerObservation? m_observation;
        private long m_lastCameraSequence = -1;

        public UmiTrackerMarkerCalibrationSession(string role)
        {
            m_role = role;
            m_history = new TrackerMarkerTrackerHistory(role);
            Message = role + ": waiting for tracker and marker";
        }

        public string Role => m_role;
        public string Serial { get; private set; }
        public string StreamId { get; private set; }
        public string Origin { get; private set; }
        public string Message { get; private set; }
        public int SampleCount => m_samples.Count;
        public TrackerMarkerCalibrationResult Result { get; private set; }
        public IReadOnlyList<TrackerMarkerPosePair> Samples => m_samples.AsReadOnly();

        public void Select(string serial)
        {
            if (Serial == serial) return;
            Serial = string.IsNullOrWhiteSpace(serial) ? null : serial;
            Reset(Serial == null ? m_role + ": tracker unavailable" : m_role + ": ready; capture varied poses");
        }

        public void Observe(ViveTrackerStatusFrame frame, TrackerMarkerObservation? observation, double now)
        {
            if (frame != null && (StreamId != frame.StreamId || Origin != frame.Origin))
            {
                if (StreamId != null) Reset(m_role + ": stream/origin changed; samples cleared");
                StreamId = frame.StreamId;
                Origin = frame.Origin;
                m_history.Clear();
            }
            if (frame == null || Serial == null || !frame.Roles.TryGetValue(Serial, out var role) ||
                role != m_role || !frame.SteamVrPoses.ContainsKey(Serial)) m_history.Clear();
            m_history.Observe(frame, Serial, now);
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
                !TrackerMarkerPoseUtility.Finite(item.WorldMarker) || !TrackerMarkerPoseUtility.Finite(item.WorldCamera))
                return Fail(m_role + ": invalid marker observation");
            if (item.Sequence <= m_lastCameraSequence) return Fail(m_role + ": this camera frame was already captured");
            if (double.IsNaN(now) || double.IsInfinity(now) || double.IsNaN(item.ReceivedAt) ||
                double.IsInfinity(item.ReceivedAt) || item.ReceivedAt > now || now - item.ReceivedAt > MaximumObservationAge)
                return Fail(m_role + ": marker observation stale");
            if (!m_history.TryMovingPoseAt(item.ReceivedAt, now, out var tracker, out var trackerSequence))
                return Fail(m_role + ": tracker history missing near camera capture");
            m_samples.Add(new TrackerMarkerPosePair(item.WorldMarker, tracker, item.Sequence,
                trackerSequence, item.CameraTimestamp));
            m_lastCameraSequence = item.Sequence;
            Result = null;
            Message = $"{m_role}: captured {SampleCount}; vary pitch/yaw/roll";
            return true;
        }

        public bool Solve()
        {
            var pairs = m_samples.Select(sample =>
                new HmdVivePosePair(sample.Marker, sample.WorldAnker, sample.TrackerSequence)).ToArray();
            if (!HmdViveHandEyeSolver.TrySolveRobust(pairs, out var value, out var error, out var rejected))
            {
                Result = null;
                Message = m_role + ": " + error;
                return false;
            }
            Result = TrackerMarkerCalibrationResult.From(value);
            Message = $"{m_role}: solved; excluded {rejected}, RMS " +
                      $"{Result.PositionRmsMeters * 1000f:F1} mm / {Result.RotationRmsDegrees:F2} deg";
            return true;
        }

        public void Reset(string message = null)
        {
            m_samples.Clear();
            m_history.Clear();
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
