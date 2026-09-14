using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using UnityEngine;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public sealed class HmdViveCalibrationSession
    {
        private readonly List<HmdVivePosePair> m_samples = new List<HmdVivePosePair>();
        private readonly List<Pose> m_headWindow = new List<Pose>();
        private readonly List<Pose> m_trackerWindow = new List<Pose>();
        private string m_streamId;
        private string m_origin;
        private long m_lastSequence = -1;
        private float m_windowStarted;
        private float m_lastFrameTime;
        private float m_captureStarted;
        public string Serial { get; private set; }
        public string StreamId => m_streamId;
        public string Origin => m_origin;
        public string Message { get; private set; } = "Waiting for an Unassigned tracker attached to the HMD.";
        public int SampleCount => m_samples.Count;
        public bool Capturing { get; private set; }
        public HmdViveCalibrationResult Result { get; private set; }
        public IReadOnlyList<HmdVivePosePair> Samples => m_samples.AsReadOnly();

        public void Select(string serial)
        {
            if (Serial == serial) return;
            Serial = serial;
            Reset(serial == null ? "Waiting for an Unassigned tracker." : "Selected Unassigned. Capture 12+ diverse stationary poses.");
        }

        public void Reset(string message = "Samples cleared. Saved files are unchanged.")
        {
            m_samples.Clear();
            m_headWindow.Clear();
            m_trackerWindow.Clear();
            Capturing = false;
            Result = null;
            Message = message;
        }

        public void BeginCapture(float now)
        {
            if (Capturing) return;
            if (string.IsNullOrEmpty(Serial)) { Message = "Select a tracker first."; return; }
            if (SampleCount >= 40) { Message = "40 poses reached. Solve or reset."; return; }
            Capturing = true;
            m_captureStarted = now;
            m_headWindow.Clear();
            m_trackerWindow.Clear();
            Message = "Hold still for 0.8 s; capture times out after 8 s.";
        }

        public void Observe(ViveTrackerStatusFrame frame, Pose head, bool headTracked, float now)
        {
            if (!headTracked)
            {
                if (Capturing || SampleCount > 0 || Result != null) Reset("HMD tracking lost. Session reset; do not recenter.");
                return;
            }
            if (frame != null && (m_streamId != frame.StreamId || m_origin != frame.Origin))
            {
                if (m_streamId != null) Reset("SteamVR stream/origin changed. Session reset.");
                m_streamId = frame.StreamId;
                m_origin = frame.Origin;
                m_lastSequence = -1;
            }
            if (frame != null && Serial != null && frame.Trackers.ContainsKey(Serial) && !frame.IsUnassigned(Serial))
            {
                Serial = null;
                Reset("Tracker role is not Unassigned. Session reset.");
                return;
            }
            if (!Capturing) return;
            if (now - m_captureStarted > 8f)
            {
                Capturing = false;
                Message = "Capture timed out. Check tracking and hold both devices still.";
                return;
            }
            if (frame == null || !frame.IsUnassigned(Serial) || !frame.SteamVrPoses.TryGetValue(Serial, out var raw))
            {
                m_headWindow.Clear();
                m_trackerWindow.Clear();
                Message = "Waiting for a fresh valid selected tracker pose...";
                return;
            }
            if (frame.Sequence == m_lastSequence) return;
            var tracker = ViveTrackerStatusFrame.ToUnityPose(raw);
            var moved = m_headWindow.Count > 0 &&
                (!Stable(m_headWindow[0], head) || !Stable(m_trackerWindow[0], tracker) || now - m_lastFrameTime > 0.15f);
            if (moved) { m_headWindow.Clear(); m_trackerWindow.Clear(); }
            if (m_headWindow.Count == 0) m_windowStarted = now;
            m_headWindow.Add(head);
            m_trackerWindow.Add(tracker);
            m_lastSequence = frame.Sequence;
            m_lastFrameTime = now;
            Message = $"Hold still: {Mathf.Clamp01((now - m_windowStarted) / 0.8f):P0}";
            if (now - m_windowStarted < 0.8f || m_headWindow.Count < 12) return;
            var headMean = HmdViveHandEyeSolver.MeanPose(m_headWindow);
            var trackerMean = HmdViveHandEyeSolver.MeanPose(m_trackerWindow);
            Capturing = false;
            if (m_samples.Any(s => Quaternion.Angle(s.Head.rotation, headMean.rotation) < 8f))
            {
                Message = "Pose too similar. Rotate the HMD in a different direction.";
                return;
            }
            m_samples.Add(new HmdVivePosePair(headMean, trackerMean, frame.Sequence));
            Result = null;
            Message = $"Captured {SampleCount}/12+. Change pitch, yaw and roll, then capture again.";
        }

        private static bool Stable(Pose a, Pose b) => Vector3.Distance(a.position, b.position) <= 0.006f &&
            Quaternion.Angle(a.rotation, b.rotation) <= 1f;

        public bool Solve()
        {
            if (Capturing) { Message = "Wait for the capture to finish."; return false; }
            var success = HmdViveHandEyeSolver.TrySolve(m_samples, out var result, out var error);
            Result = result;
            Message = success ? $"Solved. RMS {result.PositionRmsMeters * 1000:F1} mm / {result.RotationRmsDegrees:F2} deg" : error;
            return success;
        }

        public string Save(string root)
        {
            if (Result == null) throw new InvalidOperationException("No valid calibration result to save.");
            var directory = Path.Combine(root, DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") + "_" + Guid.NewGuid().ToString("N").Substring(0, 8));
            Directory.CreateDirectory(directory);
            var samples = new JArray(m_samples.Select(s => new JObject
            {
                ["sequence"] = s.Sequence, ["T_Quest_HMD"] = PoseJson(s.Head), ["T_SteamVrUnity_Tracker"] = PoseJson(s.Tracker)
            }));
            var document = new JObject
            {
                ["schema_version"] = 1, ["created_utc"] = DateTime.UtcNow.ToString("O"), ["tracker_serial"] = Serial,
                ["tracker_role"] = "Unassigned",
                ["stream_id"] = m_streamId, ["origin"] = m_origin, ["sample_count"] = SampleCount,
                ["hmd_frame"] = "CenterEyeAnchor", ["coordinate_convention"] = "Unity left-handed, metres, quaternion xyzw",
                ["transform_convention"] = "T_A_B maps coordinates from B into A",
                ["steamvr_conversion"] = "p=(x,y,-z); q=(-x,-y,z,w)",
                ["pairing"] = "0.8 s stationary window; >=12 distinct messages; no synchronized PC/Quest clock assumption",
                ["T_HMD_Tracker"] = PoseJson(Result.HeadFromTracker),
                ["T_Tracker_HMD"] = PoseJson(HmdViveHandEyeSolver.Inverse(Result.HeadFromTracker)),
                ["T_Quest_SteamVrUnity"] = PoseJson(Result.QuestFromSteamVr),
                ["world_alignment_scope"] = "Captured Quest and SteamVR origin sessions only; do not reuse after recenter/restart",
                ["position_rms_m"] = Result.PositionRmsMeters, ["rotation_rms_deg"] = Result.RotationRmsDegrees,
                ["max_position_error_m"] = Result.MaxPositionErrorMeters, ["max_rotation_error_deg"] = Result.MaxRotationErrorDegrees,
                ["excitation_ratio"] = Result.ExcitationRatio
            };
            File.WriteAllText(Path.Combine(directory, "samples.json"), samples.ToString());
            File.WriteAllText(Path.Combine(directory, "calibration.json"), document.ToString());
            Message += "\nSaved: " + Path.GetFileName(directory);
            return directory;
        }

        private static JObject PoseJson(Pose pose) => new JObject
        {
            ["position_m"] = new JArray(pose.position.x, pose.position.y, pose.position.z),
            ["quaternion_xyzw"] = new JArray(pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w)
        };
    }
}
