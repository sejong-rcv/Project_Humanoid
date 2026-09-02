using System;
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
        private readonly RealTrajectorySendControllerPoseService m_poseService;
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
            RealTrajectorySendControllerPoseService poseService,
            string bindAddress,
            float publishRateHz)
        {
            m_poseService = poseService;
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
            PoseValue vrRobotHead,
            out ControllerPoseVisualization visualization)
        {
            visualization = ControllerPoseVisualization.Empty;
            // Sample every rendered frame so visualization stays live even between ZMQ publish ticks.
            var captureUtc = DateTime.UtcNow;
            var captureMonotonicTicks = Stopwatch.GetTimestamp();
            if (!m_poseService.TryReadRobotBaseTcpForZmq(
                    false,
                    0.0,
                    true,
                    PoseValue.Identity,
                    vrRobotBase,
                    out var leftTcpUrdf,
                    out var rightTcpUrdf,
                    out _,
                    out visualization))
            {
                m_lastError = "missing UMI-calibrated left/right TCP pose";
                return false;
            }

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
            var robotBaseHeadUnity = PoseValue.Compose(PoseValue.Inverse(vrRobotBase), vrRobotHead);
            var headUrdf = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                robotBaseHeadUnity);
            var nextSequence = m_sequence + 1;
            var json = BuildJson(
                nextSequence,
                unixSeconds,
                monotonicNs,
                leftTcpUrdf,
                rightTcpUrdf,
                headUrdf);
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
            PoseValue leftTcp,
            PoseValue rightTcp,
            PoseValue head)
        {
            return
                "{" +
                $"\"seq\":{sequence}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"t_capture_monotonic_ns\":{monotonicNs}," +
                "\"ee_frame\":\"robot_base\"," +
                $"\"left\":{PoseJson(leftTcp)}," +
                $"\"right\":{PoseJson(rightTcp)}," +
                $"\"head\":{PoseJson(head)}" +
                "}";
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
