using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using NetMQ;
using NetMQ.Sockets;
using PassthroughCameraSamples.RealTrajectorySend;
using UnityEngine;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    internal sealed class PoseOnlyZmqPublisher : IDisposable
    {
        private static readonly PoseValue ControllerRotationOffset = new(
            Vector3.zero,
            Quaternion.AngleAxis(-90f, Vector3.right));

        private readonly Transform m_leftController;
        private readonly Transform m_rightController;
        private readonly IReadOnlyDictionary<string, float> m_seedQpos;
        private readonly string m_bindAddress;
        private readonly float m_publishRateHz;
        private PublisherSocket m_socket;
        private double m_nextPublishRealtime;
        private long m_sequence;
        private string m_lastError = "";

        public bool IsReady => m_socket != null;
        public long Sequence => m_sequence;
        public string LastError => m_lastError;

        public PoseOnlyZmqPublisher(
            Transform leftController,
            Transform rightController,
            IReadOnlyDictionary<string, float> seedQpos,
            string bindAddress,
            float publishRateHz)
        {
            m_leftController = leftController;
            m_rightController = rightController;
            m_seedQpos = seedQpos;
            m_bindAddress = bindAddress;
            m_publishRateHz = publishRateHz;
        }

        public bool Start(out string status)
        {
            Dispose();
            try
            {
                m_socket = new PublisherSocket();
                m_socket.Options.SendHighWatermark = 4;
                m_socket.Options.Linger = TimeSpan.Zero;
                m_socket.Bind(m_bindAddress);
                m_nextPublishRealtime = 0.0;
                m_sequence = 0;
                m_lastError = "";
                status = $"PUB {m_bindAddress}";
                return true;
            }
            catch (Exception e)
            {
                Dispose();
                status = $"NetMQ bind failed: {e.Message}";
                m_lastError = status;
                return false;
            }
        }

        public bool Update(
            PoseValue vrRobotBase,
            PoseValue vrHmd,
            out ControllerPoseVisualization visualization)
        {
            visualization = ControllerPoseVisualization.Empty;
            // Sample every rendered frame so visualization stays live even between ZMQ publish ticks.
            var captureUtc = DateTime.UtcNow;
            var captureMonotonicTicks = Stopwatch.GetTimestamp();
            if (m_leftController == null || m_rightController == null)
            {
                m_lastError = "missing left/right controller transform";
                return false;
            }

            var leftControllerVr = PoseValue.Compose(
                new PoseValue(m_leftController.position, m_leftController.rotation),
                ControllerRotationOffset);
            var rightControllerVr = PoseValue.Compose(
                new PoseValue(m_rightController.position, m_rightController.rotation),
                ControllerRotationOffset);
            visualization = new ControllerPoseVisualization(
                true,
                leftControllerVr,
                true,
                rightControllerVr,
                false,
                PoseValue.Identity,
                false,
                PoseValue.Identity);

            if (m_socket == null)
            {
                return false;
            }

            var now = Time.realtimeSinceStartupAsDouble;
            if (m_publishRateHz > 0f && now < m_nextPublishRealtime)
            {
                return false;
            }

            if (m_publishRateHz > 0f)
            {
                var interval = 1.0 / m_publishRateHz;
                m_nextPublishRealtime = NextScheduledTime(m_nextPublishRealtime, now, interval);
            }

            var unixSeconds = (captureUtc - DateTime.UnixEpoch).TotalSeconds;
            var monotonicNs = (long)(captureMonotonicTicks * (1_000_000_000.0 / Stopwatch.Frequency));
            var robotBaseInverse = PoseValue.Inverse(vrRobotBase);
            var leftControllerRobotBase = PoseValue.Compose(robotBaseInverse, leftControllerVr);
            var rightControllerRobotBase = PoseValue.Compose(robotBaseInverse, rightControllerVr);
            var leftControllerUrdf = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                leftControllerRobotBase);
            var rightControllerUrdf = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                rightControllerRobotBase);
            var robotBaseHeadUnity = PoseValue.Compose(robotBaseInverse, vrHmd);
            var headUrdf = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                robotBaseHeadUnity);
            var nextSequence = m_sequence + 1;
            var json = BuildJson(
                nextSequence,
                unixSeconds,
                monotonicNs,
                leftControllerUrdf,
                rightControllerUrdf,
                headUrdf,
                m_seedQpos);
            try
            {
                if (!m_socket.TrySendFrame(TimeSpan.Zero, Encoding.UTF8.GetBytes(json)))
                {
                    m_lastError = "NetMQ send skipped: would block";
                    return false;
                }

                m_sequence = nextSequence;
                m_lastError = "";
                return true;
            }
            catch (Exception e)
            {
                m_lastError = $"NetMQ send failed: {e.Message}";
                return false;
            }
        }

        public void Dispose()
        {
            m_socket?.Close();
            m_socket?.Dispose();
            m_socket = null;
            NetMQConfig.Cleanup(false);
        }

        private static double NextScheduledTime(double previous, double now, double interval)
        {
            if (previous <= 0.0 || now - previous > interval * 4.0)
            {
                return now + interval;
            }

            var next = previous + interval;
            return next <= now ? now + interval : next;
        }

        private static string BuildJson(
            long sequence,
            double unixSeconds,
            long monotonicNs,
            PoseValue leftController,
            PoseValue rightController,
            PoseValue head,
            IReadOnlyDictionary<string, float> seedQpos)
        {
            return
                "{" +
                "\"schema\":\"igris_ee_pose_v1\"," +
                $"\"seq\":{sequence}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"t_capture_monotonic_ns\":{monotonicNs}," +
                "\"ee_frame\":\"robot_base\"," +
                $"\"left\":{PoseJson(leftController)}," +
                $"\"right\":{PoseJson(rightController)}," +
                $"\"head\":{PoseJson(head)}," +
                $"\"seed_qpos\":{QposJson(seedQpos)}" +
                "}";
        }

        private static string QposJson(IReadOnlyDictionary<string, float> qpos)
        {
            var json = new StringBuilder("{");
            var first = true;
            foreach (var entry in qpos)
            {
                if (!first)
                {
                    json.Append(',');
                }

                json.Append('"');
                json.Append(entry.Key);
                json.Append("\":");
                json.Append(F7(entry.Value));
                first = false;
            }

            json.Append('}');
            return json.ToString();
        }

        private static string PoseJson(PoseValue pose)
        {
            var p = pose.position;
            var q = PoseValue.NormalizeQuaternion(pose.rotation);
            return
                "{" +
                $"\"pos\":[{F6(p.x)},{F6(p.y)},{F6(p.z)}]," +
                $"\"quat\":[{F7(q.x)},{F7(q.y)},{F7(q.z)},{F7(q.w)}]" +
                "}";
        }

        private static string F6(float value) => value.ToString("F6", CultureInfo.InvariantCulture);
        private static string F7(float value) => value.ToString("F7", CultureInfo.InvariantCulture);
    }
}
