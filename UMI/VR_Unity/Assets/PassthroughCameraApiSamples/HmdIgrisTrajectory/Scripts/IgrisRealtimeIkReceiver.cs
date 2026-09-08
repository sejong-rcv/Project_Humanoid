using System;
using System.Collections.Generic;
using NetMQ;
using NetMQ.Sockets;
using UnityEngine;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    internal sealed class IgrisRealtimeIkReceiver : IDisposable
    {
        private const string ExpectedSchema = "igris_ik_qpos_v1";
        private const int MaxFramesPerUpdate = 8;

        private static readonly string[] ExpectedJointOrder =
        {
            "waist_yaw", "waist_roll", "waist_pitch",
            "l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee_pitch", "l_ankle_pitch", "l_ankle_roll",
            "r_hip_pitch", "r_hip_roll", "r_hip_yaw", "r_knee_pitch", "r_ankle_pitch", "r_ankle_roll",
            "l_shoulder_pitch", "l_shoulder_roll", "l_shoulder_yaw", "l_elbow_pitch",
            "l_wrist_yaw", "l_wrist_roll", "l_wrist_pitch",
            "r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow_pitch",
            "r_wrist_yaw", "r_wrist_roll", "r_wrist_pitch", "neck_yaw", "neck_pitch"
        };

        private readonly string m_bindAddress;
        private readonly RobotUrdfFkApplier.Prepared m_fk;
        private readonly Dictionary<string, float> m_qpos = new();
        private SubscriberSocket m_socket;

        public bool IsReady => m_socket != null;
        public long Sequence { get; private set; }
        public string Status { get; private set; }
        public string LastError { get; private set; } = "";

        public IgrisRealtimeIkReceiver(Transform robotRoot, string urdfText, string bindAddress)
        {
            m_bindAddress = bindAddress;
            if (RobotUrdfFkApplier.TryPrepare(robotRoot, urdfText, out var prepared, out var summary))
            {
                m_fk = prepared;
                Status = $"IK qpos FK {summary}";
            }
            else
            {
                Status = $"IK qpos FK preparation failed: {summary}";
            }
        }

        public bool Start(out string status)
        {
            Dispose();
            if (m_fk == null)
            {
                status = Status;
                LastError = status;
                return false;
            }

            try
            {
                m_socket = new SubscriberSocket();
                m_socket.Options.ReceiveHighWatermark = 1;
                m_socket.Options.Linger = TimeSpan.Zero;
                m_socket.Subscribe(string.Empty);
                m_socket.Bind(m_bindAddress);
                Sequence = 0;
                LastError = "";
                Status = $"IK SUB {m_bindAddress}";
                status = Status;
                return true;
            }
            catch (Exception e)
            {
                Dispose();
                status = $"IK NetMQ bind failed: {e.Message}";
                Status = status;
                LastError = status;
                return false;
            }
        }

        public bool Update(bool applyQpos)
        {
            if (m_socket == null)
            {
                return false;
            }

            string latest = null;
            for (var i = 0; i < MaxFramesPerUpdate &&
                                m_socket.TryReceiveFrameString(TimeSpan.Zero, out var received); i++)
            {
                latest = received;
            }

            if (latest == null)
            {
                return false;
            }

            if (!applyQpos)
            {
                Status = "IK qpos paused: trajectory playing";
                LastError = "";
                return false;
            }

            try
            {
                var message = JsonUtility.FromJson<IkQposMessage>(latest);
                if (message == null || message.schema != ExpectedSchema || message.source_seq < 1)
                {
                    return Fail("IK qpos invalid schema or sequence");
                }

                if (message.source_seq <= Sequence)
                {
                    return false;
                }

                if (message.joint_order == null ||
                    message.qpos == null ||
                    message.joint_order.Length != ExpectedJointOrder.Length ||
                    message.qpos.Length != ExpectedJointOrder.Length)
                {
                    return Fail("IK qpos joint order or positions length mismatch");
                }

                m_qpos.Clear();
                for (var i = 0; i < ExpectedJointOrder.Length; i++)
                {
                    if (message.joint_order[i] != ExpectedJointOrder[i] || !IsFinite(message.qpos[i]))
                    {
                        return Fail($"IK qpos invalid joint/value at index {i}");
                    }

                    m_qpos.Add(ExpectedJointOrder[i], message.qpos[i]);
                }

                if (!m_fk.TryApply(m_qpos, false, out _, out var summary))
                {
                    return Fail($"IK qpos FK failed: {summary}");
                }

                Sequence = message.source_seq;
                LastError = "";
                Status = $"IK qpos applied: seq={Sequence}, solve={message.solve_time_ms:F2} ms";
                return true;
            }
            catch (Exception e)
            {
                return Fail($"IK qpos parse failed: {e.Message}");
            }
        }

        public void Dispose()
        {
            m_socket?.Close();
            m_socket?.Dispose();
            m_socket = null;
        }

        private bool Fail(string error)
        {
            Status = error;
            LastError = error;
            return false;
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) && !float.IsInfinity(value);
        }

        [Serializable]
        private sealed class IkQposMessage
        {
            public string schema = default;
            public long source_seq = default;
            public float solve_time_ms = default;
            public string[] joint_order = default;
            public float[] qpos = default;
        }
    }
}
