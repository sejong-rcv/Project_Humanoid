using System.Collections.Generic;
using PassthroughCameraSamples.DataCollection;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    internal sealed class MarkerBoardCalibrationTrackerHistory
    {
        private readonly string m_requiredRole;
        private readonly List<Entry> m_entries = new List<Entry>();
        private long m_lastSequence = -1;

        internal MarkerBoardCalibrationTrackerHistory(string requiredRole = MarkerBoardCalibrationStore.TrackerRole)
        {
            m_requiredRole = requiredRole;
        }

        internal void Clear()
        {
            m_entries.Clear();
            m_lastSequence = -1;
        }

        internal void Observe(ViveTrackerStatusFrame frame, string serial, double now)
        {
            if (frame == null || frame.Sequence <= m_lastSequence || serial == null ||
                !frame.Roles.TryGetValue(serial, out var role) || role != m_requiredRole ||
                !frame.SteamVrPoses.TryGetValue(serial, out var raw)) return;
            var pose = ViveTrackerStatusFrame.ToUnityPose(raw);
            ObservePose(pose, frame.Sequence, now);
        }

        internal void ObservePose(Pose pose, long sequence, double now)
        {
            if (sequence <= m_lastSequence || !MarkerBoardCalibrationPoseUtility.Finite(pose)) return;
            m_entries.Add(new Entry(now, pose, sequence));
            m_lastSequence = sequence;
            m_entries.RemoveAll(entry => now - entry.At > 1d);
        }

        internal bool TryPoseAt(double capturedAt, double completedAt, out Pose pose)
        {
            pose = default;
            var before = -1;
            for (var i = 0; i < m_entries.Count; i++)
                if (m_entries[i].At <= capturedAt) before = i;
            if (before < 0 || capturedAt - m_entries[before].At > 0.2d ||
                m_entries.Count == 0 || completedAt - m_entries[m_entries.Count - 1].At > 0.2d) return false;
            pose = m_entries[before].Pose;
            var previousAt = m_entries[before].At;
            for (var i = before + 1; i < m_entries.Count; i++)
            {
                if (m_entries[i].At - previousAt > 0.2d || !Stable(pose, m_entries[i].Pose)) return false;
                previousAt = m_entries[i].At;
            }
            return true;
        }

        internal bool TryMovingPoseAt(double capturedAt, double now, out Pose pose, out long sequence)
        {
            pose = default;
            sequence = -1;
            if (m_entries.Count == 0 || capturedAt < m_entries[0].At || capturedAt > now ||
                now - m_entries[m_entries.Count - 1].At > 0.2d) return false;
            var before = 0;
            for (var i = 1; i < m_entries.Count && m_entries[i].At <= capturedAt; i++) before = i;
            var a = m_entries[before];
            if (capturedAt - a.At > 0.2d) return false;
            // Both timestamps are local observation times, not synchronized camera/SteamVR exposure times.
            pose = a.Pose;
            sequence = a.Sequence;
            for (var i = before + 1; i < m_entries.Count; i++)
                if (m_entries[i].At - m_entries[i - 1].At > 0.2d) return false;
            if (before + 1 < m_entries.Count)
            {
                var b = m_entries[before + 1];
                var fraction = (float)((capturedAt - a.At) / (b.At - a.At));
                pose = new Pose(Vector3.Lerp(a.Pose.position, b.Pose.position, fraction),
                    Quaternion.Slerp(a.Pose.rotation, b.Pose.rotation, fraction));
                if (fraction >= 0.5f) sequence = b.Sequence;
            }
            return true;
        }

        private static bool Stable(Pose a, Pose b) => Vector3.Distance(a.position, b.position) <= 0.006f &&
            Quaternion.Angle(a.rotation, b.rotation) <= 1f;

        private readonly struct Entry
        {
            internal readonly double At;
            internal readonly Pose Pose;
            internal readonly long Sequence;
            internal Entry(double at, Pose pose, long sequence) { At = at; Pose = pose; Sequence = sequence; }
        }
    }
}
