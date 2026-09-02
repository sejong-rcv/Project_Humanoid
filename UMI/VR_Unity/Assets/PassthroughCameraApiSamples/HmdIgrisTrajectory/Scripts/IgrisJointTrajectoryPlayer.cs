using System;
using System.Collections.Generic;
using UnityEngine;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    internal sealed class IgrisJointTrajectoryPlayer
    {
        private const float StartBlendSeconds = 1f;

        private readonly RobotUrdfFkApplier.Prepared m_fk;
        private readonly Dictionary<string, float> m_homeQpos;
        private readonly Dictionary<string, float> m_currentQpos;
        private JointTrajectoryFile m_trajectory;
        private float[] m_blendStartPositions;
        private float m_startedAt;
        private int m_upperIndex;

        public bool IsPlaying { get; private set; }
        public bool IsLoaded => m_trajectory != null;
        public string Status { get; private set; } = "trajectory asset: not assigned";

        public IgrisJointTrajectoryPlayer(
            Transform robotRoot,
            string urdfText,
            IReadOnlyDictionary<string, float> homeQpos)
        {
            m_homeQpos = new Dictionary<string, float>(homeQpos);
            m_currentQpos = new Dictionary<string, float>(m_homeQpos);
            if (RobotUrdfFkApplier.TryPrepare(robotRoot, urdfText, out var prepared, out var summary))
            {
                m_fk = prepared;
            }
            else
            {
                Status = $"trajectory FK preparation failed: {summary}";
            }
        }

        public bool Load(TextAsset asset)
        {
            IsPlaying = false;
            m_trajectory = null;
            if (m_fk == null)
            {
                return false;
            }

            if (asset == null)
            {
                Status = "trajectory asset: not assigned";
                return false;
            }

            try
            {
                var parsed = JsonUtility.FromJson<JointTrajectoryFile>(asset.text);
                if (parsed == null ||
                    parsed.schema != "igris_joint_trajectory_v1" ||
                    (!string.IsNullOrEmpty(parsed.robot) && parsed.robot != "igris_c") ||
                    parsed.joint_order == null || parsed.joint_order.Length == 0 ||
                    parsed.points == null || parsed.points.Length == 0)
                {
                    Status = "trajectory invalid: expected igris_joint_trajectory_v1";
                    return false;
                }

                var jointNames = new HashSet<string>(StringComparer.Ordinal);
                foreach (var jointName in parsed.joint_order)
                {
                    if (string.IsNullOrWhiteSpace(jointName) ||
                        !jointNames.Add(jointName) ||
                        !m_fk.ContainsJoint(jointName))
                    {
                        Status = $"trajectory invalid joint: {jointName}";
                        return false;
                    }
                }

                var previousTime = -1f;
                foreach (var point in parsed.points)
                {
                    if (point == null ||
                        !IsFinite(point.time_s) ||
                        point.time_s < 0f ||
                        point.time_s < previousTime ||
                        point.positions == null ||
                        point.positions.Length != parsed.joint_order.Length)
                    {
                        Status = "trajectory invalid: time/order/positions mismatch";
                        return false;
                    }

                    foreach (var position in point.positions)
                    {
                        if (!IsFinite(position))
                        {
                            Status = "trajectory invalid: position contains NaN or infinity";
                            return false;
                        }
                    }

                    previousTime = point.time_s;
                }

                m_trajectory = parsed;
                var duration = parsed.points[parsed.points.Length - 1].time_s;
                Status = $"trajectory ready: {asset.name}, {parsed.points.Length} points, {duration:F2}s";
                return true;
            }
            catch (Exception e)
            {
                Status = $"trajectory parse failed: {e.Message}";
                return false;
            }
        }

        public bool Play()
        {
            if (m_trajectory == null)
            {
                return false;
            }

            var jointOrder = m_trajectory.joint_order;
            if (m_blendStartPositions == null || m_blendStartPositions.Length != jointOrder.Length)
            {
                m_blendStartPositions = new float[jointOrder.Length];
            }

            for (var i = 0; i < jointOrder.Length; i++)
            {
                if (!m_currentQpos.TryGetValue(jointOrder[i], out m_blendStartPositions[i]))
                {
                    m_homeQpos.TryGetValue(jointOrder[i], out m_blendStartPositions[i]);
                }
            }

            m_startedAt = Time.unscaledTime;
            m_upperIndex = 1;
            IsPlaying = true;
            Status = "trajectory blending to start";
            return true;
        }

        public void Update()
        {
            if (!IsPlaying || m_trajectory == null)
            {
                return;
            }

            var elapsed = Time.unscaledTime - m_startedAt;
            if (elapsed < StartBlendSeconds)
            {
                ApplyBlendToFirst(Mathf.Clamp01(elapsed / StartBlendSeconds));
                return;
            }

            var trajectoryElapsed = elapsed - StartBlendSeconds;
            var points = m_trajectory.points;
            var lastPoint = points[points.Length - 1];
            if (points.Length == 1 || trajectoryElapsed >= lastPoint.time_s)
            {
                ApplyPoint(lastPoint, lastPoint, 0f);
                IsPlaying = false;
                Status = "trajectory complete";
                return;
            }

            Status = "trajectory playing";
            while (m_upperIndex < points.Length && points[m_upperIndex].time_s < trajectoryElapsed)
            {
                m_upperIndex++;
            }

            var lower = points[Mathf.Max(0, m_upperIndex - 1)];
            var upper = points[m_upperIndex];
            var duration = upper.time_s - lower.time_s;
            var t = duration > 1e-6f ? (trajectoryElapsed - lower.time_s) / duration : 1f;
            ApplyPoint(lower, upper, Mathf.Clamp01(t));
        }

        private void ApplyBlendToFirst(float t)
        {
            var first = m_trajectory.points[0];
            for (var i = 0; i < m_trajectory.joint_order.Length; i++)
            {
                m_currentQpos[m_trajectory.joint_order[i]] =
                    Mathf.Lerp(m_blendStartPositions[i], first.positions[i], t);
            }

            ApplyCurrentQpos();
        }

        private void ApplyPoint(JointTrajectoryPoint lower, JointTrajectoryPoint upper, float t)
        {
            for (var i = 0; i < m_trajectory.joint_order.Length; i++)
            {
                m_currentQpos[m_trajectory.joint_order[i]] =
                    Mathf.Lerp(lower.positions[i], upper.positions[i], t);
            }

            ApplyCurrentQpos();
        }

        private void ApplyCurrentQpos()
        {
            if (!m_fk.TryApply(m_currentQpos, false, out _, out var summary))
            {
                IsPlaying = false;
                Status = $"trajectory FK failed: {summary}";
            }
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        [Serializable]
        private sealed class JointTrajectoryFile
        {
            public string schema = default;
            public string robot = default;
            public string[] joint_order = default;
            public JointTrajectoryPoint[] points = default;
        }

        [Serializable]
        private sealed class JointTrajectoryPoint
        {
            public float time_s = default;
            public float[] positions = default;
        }
    }
}
