using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using UnityEngine;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public sealed class ViveTrackerAlignment : IDisposable
    {
        private readonly HmdViveCalibrationSession m_capture = new HmdViveCalibrationSession();
        private readonly OVRDisplay m_display;
        private Pose m_headFromTracker;
        private Pose m_worldFromSteamVr;
        private string m_serial;
        private string m_streamId;
        private string m_origin;
        private string m_state = "NOT APPLIED (no file)";
        public bool HasCalibration { get; private set; }
        public bool IsApplied { get; private set; }
        public string FilePath { get; private set; }
        public Pose? WorldFromSteamVr => IsApplied ? m_worldFromSteamVr : (Pose?)null;
        public string Status => "VIVE calibration: " + m_state +
            (FilePath == null ? "" : "\nFile: " + Path.GetFileName(Path.GetDirectoryName(FilePath)));
        public string HudStatus => IsApplied ? "<color=#66FF99><b>" + Status + "</b></color>" : Status;

        public ViveTrackerAlignment()
        {
            m_display = OVRManager.display;
            if (m_display != null) m_display.RecenteredPose += Invalidate;
        }

        public void LoadLatest(string root)
        {
            HasCalibration = false;
            IsApplied = false;
            FilePath = null;
            m_capture.Reset();
            try
            {
                var path = Directory.Exists(root) ? Directory.GetDirectories(root)
                    .Select(d => Path.Combine(d, "calibration.json")).Where(File.Exists)
                    .OrderByDescending(p => Path.GetFileName(Path.GetDirectoryName(p)), StringComparer.Ordinal)
                    .FirstOrDefault() : null;
                if (path == null) { SetState("NOT APPLIED (no file)"); return; }
                FilePath = path;
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != 1 || (string)data["tracker_role"] != "Unassigned" ||
                    (string)data["coordinate_convention"] != "Unity left-handed, metres, quaternion xyzw" ||
                    (string)data["transform_convention"] != "T_A_B maps coordinates from B into A" ||
                    (string)data["hmd_frame"] != "CenterEyeAnchor" || string.IsNullOrWhiteSpace((string)data["tracker_serial"]))
                    throw new FormatException("Unsupported calibration contract");
                m_headFromTracker = ReadPose(data["T_HMD_Tracker"]);
                m_serial = (string)data["tracker_serial"];
                m_streamId = null;
                m_origin = null;
                HasCalibration = true;
                SetState("LOADED / NOT APPLIED (hold still 0.8s)");
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                error is JsonException || error is FormatException || error is InvalidCastException ||
                error is ArgumentException || error is OverflowException)
            {
                SetState("NOT APPLIED (invalid/unreadable file)");
                Debug.LogWarning("VIVE calibration load failed: " + error.GetType().Name);
            }
        }

        public void ApplySaved(string directory, HmdViveCalibrationResult result, string serial, string streamId, string origin)
        {
            FilePath = Path.Combine(directory, "calibration.json");
            m_serial = serial;
            m_headFromTracker = result.HeadFromTracker;
            m_streamId = streamId;
            m_origin = origin;
            HasCalibration = true;
            m_capture.Reset();
            m_worldFromSteamVr = result.QuestFromSteamVr;
            IsApplied = true;
            SetState("APPLIED (saved solve)");
        }

        public void Update(ViveTrackerStatusFrame frame, Pose head, bool headTracked, float now)
        {
            if (!HasCalibration) return;
            if (frame != null && (frame.StreamId != m_streamId || frame.Origin != m_origin))
            {
                m_streamId = frame.StreamId;
                m_origin = frame.Origin;
                Invalidate();
            }
            if (!headTracked)
            {
                IsApplied = false;
                m_capture.Reset();
                SetState("NOT APPLIED (HMD tracking lost)");
                return;
            }
            if (IsApplied) return;
            if (frame == null || !frame.IsUnassigned(m_serial) || !frame.SteamVrPoses.ContainsKey(m_serial))
            {
                m_capture.Reset();
                SetState("LOADED / NOT APPLIED (need saved tracker)");
                return;
            }
            m_capture.Select(m_serial);
            m_capture.Observe(frame, head, true, now);
            if (m_capture.SampleCount == 0 && !m_capture.Capturing) m_capture.BeginCapture(now);
            m_capture.Observe(frame, head, true, now);
            SetState("LOADED / NOT APPLIED (hold still 0.8s)");
            if (m_capture.SampleCount == 0) return;
            var sample = m_capture.Samples[0];
            // AX = YB; re-anchor the saved rigid mount in this scene's current Quest world.
            m_worldFromSteamVr = HmdViveHandEyeSolver.Compose(
                HmdViveHandEyeSolver.Compose(sample.Head, m_headFromTracker), HmdViveHandEyeSolver.Inverse(sample.Tracker));
            IsApplied = true;
            SetState("APPLIED (current Quest origin)");
        }

        public void Invalidate()
        {
            IsApplied = false;
            m_capture.Reset();
            if (HasCalibration) SetState("NOT APPLIED (origin changed; hold still)");
        }

        public void RequestReapply()
        {
            if (!HasCalibration) return;
            Invalidate();
            SetState("NOT APPLIED (manual reapply; hold still 0.8s)");
        }

        private void SetState(string state)
        {
            if (m_state == state) return;
            m_state = state;
            Debug.Log(Status);
        }

        private static Pose ReadPose(JToken token)
        {
            if (!(token is JObject pose) || !(pose["position_m"] is JArray p) || p.Count != 3 ||
                !(pose["quaternion_xyzw"] is JArray q) || q.Count != 4) throw new FormatException("Invalid mount pose");
            var values = p.Concat(q).Select(v =>
            {
                if (v.Type != JTokenType.Float && v.Type != JTokenType.Integer) throw new FormatException("Non-numeric pose");
                var value = (float)v;
                if (float.IsNaN(value) || float.IsInfinity(value)) throw new FormatException("Non-finite pose");
                return value;
            }).ToArray();
            var rotation = new Quaternion(values[3], values[4], values[5], values[6]);
            if (Mathf.Abs(Quaternion.Dot(rotation, rotation) - 1f) > 0.02f) throw new FormatException("Non-unit quaternion");
            return new Pose(new Vector3(values[0], values[1], values[2]), rotation.normalized);
        }

        public void Dispose()
        {
            if (m_display != null) m_display.RecenteredPose -= Invalidate;
        }
    }
}
