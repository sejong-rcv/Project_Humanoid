using System;
using System.Collections.Generic;
using System.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public sealed class MarkerBoardCalibrationSession
    {
        private const double MaximumObservationAge = 0.5;
        private readonly List<MarkerBoardCalibrationPosePair> m_samples = new List<MarkerBoardCalibrationPosePair>();
        private readonly MarkerBoardCalibrationTrackerHistory m_trackerHistory = new MarkerBoardCalibrationTrackerHistory();
        private string m_streamId;
        private string m_origin;
        private long m_lastCameraSequence = -1;
        private ViveTrackerStatusFrame m_frame;
        private MarkerBoardCalibrationObservation? m_observation;

        public string Serial { get; private set; }
        public string StreamId => m_streamId;
        public string Origin => m_origin;
        public string Message { get; private set; } = "Select the exact WorldAnker tracker.";
        public int SampleCount => m_samples.Count;
        public bool Capturing => false;
        public MarkerBoardCalibrationResult Result { get; private set; }
        public IReadOnlyList<MarkerBoardCalibrationPosePair> Samples => m_samples.AsReadOnly();

        public void Select(string serial)
        {
            if (Serial == serial) return;
            Serial = string.IsNullOrWhiteSpace(serial) ? null : serial;
            Reset(Serial == null ? "Select the exact WorldAnker tracker." :
                "WorldAnker selected. Capture poses with varied pitch, yaw and roll.");
        }

        public void Reset(string message = "Samples cleared. Saved files are unchanged.")
        {
            m_samples.Clear();
            m_trackerHistory.Clear();
            m_frame = null;
            m_observation = null;
            Result = null;
            Message = message;
        }

        public void BeginCapture(double now)
        {
            if (Serial == null) { Message = "Select the exact WorldAnker serial first."; return; }
            if (m_frame != null && m_frame.RelativeReferenceSerial == Serial)
            { Message = "Capture failed: need absolute WorldAnker poses; the v2 reference is always identity."; return; }
            if (m_frame == null || !m_frame.Roles.TryGetValue(Serial, out var role) ||
                role != MarkerBoardCalibrationStore.TrackerRole || !m_frame.SteamVrPoses.ContainsKey(Serial))
            { Message = "Capture failed: selected WorldAnker pose is unavailable."; return; }
            if (!m_observation.HasValue)
            { Message = "Capture failed: no fresh marker result or Quest tracking lost."; return; }
            var item = m_observation.Value;
            if (item.Sequence < 0 || string.IsNullOrWhiteSpace(item.CameraTimestamp) ||
                !MarkerBoardCalibrationPoseUtility.Finite(item.WorldMarker) || !MarkerBoardCalibrationPoseUtility.Finite(item.WorldCamera))
            { Message = "Capture failed: invalid marker observation."; return; }
            if (item.Sequence <= m_lastCameraSequence)
            { Message = "Capture failed: this camera observation was already captured."; return; }
            if (double.IsNaN(now) || double.IsInfinity(now) ||
                double.IsNaN(item.ReceivedAt) || double.IsInfinity(item.ReceivedAt) ||
                item.ReceivedAt > now || now - item.ReceivedAt > MaximumObservationAge)
            { Message = "Capture failed: marker observation is stale."; return; }
            if (!m_trackerHistory.TryMovingPoseAt(item.ReceivedAt, now, out var tracker, out var trackerSequence))
            { Message = "Capture failed: no fresh WorldAnker history near the camera capture time."; return; }
            m_samples.Add(new MarkerBoardCalibrationPosePair(item.WorldMarker, tracker, item.Sequence,
                trackerSequence, item.CameraTimestamp));
            m_lastCameraSequence = item.Sequence;
            Result = null;
            Message = $"Captured {SampleCount}. Change pitch, yaw and roll; solve when ready.";
        }

        public void Observe(ViveTrackerStatusFrame frame, MarkerBoardCalibrationObservation? observation, double now)
        {
            if (frame != null && (m_streamId != frame.StreamId || m_origin != frame.Origin))
            {
                if (m_streamId != null) Reset("SteamVR stream/origin changed. Samples reset.");
                m_streamId = frame.StreamId;
                m_origin = frame.Origin;
                m_trackerHistory.Clear();
            }
            if (frame == null || Serial == null || !frame.Roles.TryGetValue(Serial, out var role) ||
                role != MarkerBoardCalibrationStore.TrackerRole || !frame.SteamVrPoses.ContainsKey(Serial))
                m_trackerHistory.Clear();
            m_trackerHistory.Observe(frame, Serial, now);
            m_frame = frame;
            m_observation = observation;
        }

        public bool Solve()
        {
            var pairs = m_samples.Select(s => new HmdVivePosePair(s.Marker, s.WorldAnker, s.TrackerSequence)).ToArray();
            if (!HmdViveHandEyeSolver.TrySolveRobust(pairs, out var value, out var error, out var rejectedCount))
            {
                Result = null;
                Message = error;
                return false;
            }
            Result = MarkerBoardCalibrationResult.From(value);
            Message = $"Solved. Excluded {rejectedCount} outliers. RMS {Result.PositionRmsMeters * 1000:F1} mm / {Result.RotationRmsDegrees:F2} deg";
            return true;
        }

        public string Save(string root)
        {
            if (Result == null) throw new InvalidOperationException("No valid calibration result to save.");
            var path = MarkerBoardCalibrationStore.SaveMount(root, Result, Serial, m_streamId, m_origin, m_samples);
            Message += "\nSaved: " + System.IO.Path.GetFileName(System.IO.Path.GetDirectoryName(path));
            return path;
        }
    }
}
