using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using NetMQ;
using NetMQ.Sockets;
using PassthroughCameraSamples.RealTrajectorySend;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    internal sealed class PoseOnlyZmqPublisher : IDisposable
    {
        private readonly IReadOnlyDictionary<string, float> m_seedQpos;
        private readonly string m_bindAddress;
        private readonly float m_publishRateHz;
        private PublisherSocket m_socket;
        private double m_nextPublishRealtime;
        private long m_sequence;
        private string m_lastError = "";
        private PoseValue? m_lastLeftEe;
        private PoseValue? m_lastRightEe;

        public bool IsReady => m_socket != null;
        public long Sequence => m_sequence;
        public string LastError => m_lastError;
        public bool HoldingLeftEe { get; private set; }
        public bool HoldingRightEe { get; private set; }

        public PoseOnlyZmqPublisher(
            IReadOnlyDictionary<string, float> seedQpos,
            string bindAddress,
            float publishRateHz)
        {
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
            Pose? leftEeWorld,
            Pose? rightEeWorld)
        {
            var captureUtc = DateTime.UtcNow;
            var captureMonotonicTicks = Stopwatch.GetTimestamp();
            if (m_socket == null)
            {
                if (string.IsNullOrEmpty(m_lastError)) m_lastError = "NetMQ publisher is not bound";
                return false;
            }

            var robotBaseInverse = PoseValue.Inverse(vrRobotBase);
            // Hold the transmitted robot-base targets so placement changes cannot move a missing hand.
            if (leftEeWorld.HasValue)
                m_lastLeftEe = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                    PoseValue.Compose(robotBaseInverse, new PoseValue(leftEeWorld.Value.position, leftEeWorld.Value.rotation)));
            if (rightEeWorld.HasValue)
                m_lastRightEe = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                    PoseValue.Compose(robotBaseInverse, new PoseValue(rightEeWorld.Value.position, rightEeWorld.Value.rotation)));
            HoldingLeftEe = !leftEeWorld.HasValue && m_lastLeftEe.HasValue;
            HoldingRightEe = !rightEeWorld.HasValue && m_lastRightEe.HasValue;
            if (!m_lastLeftEe.HasValue || !m_lastRightEe.HasValue)
            {
                m_lastError = "waiting for first LeftUMI and RightUMI EE poses";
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
            var robotBaseHeadUnity = PoseValue.Compose(robotBaseInverse, vrHmd);
            var headUrdf = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                robotBaseHeadUnity);
            var nextSequence = m_sequence + 1;
            var json = BuildJson(
                nextSequence,
                unixSeconds,
                monotonicNs,
                m_lastLeftEe.Value,
                m_lastRightEe.Value,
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

        public void ClearEeHistory()
        {
            m_lastLeftEe = null;
            m_lastRightEe = null;
            HoldingLeftEe = false;
            HoldingRightEe = false;
        }

        public void Dispose()
        {
            ClearEeHistory();
            m_socket?.Close();
            m_socket?.Dispose();
            m_socket = null;
            NetMQConfig.Cleanup(true);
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
            PoseValue leftEe,
            PoseValue rightEe,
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
                $"\"left\":{PoseJson(leftEe)}," +
                $"\"right\":{PoseJson(rightEe)}," +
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
