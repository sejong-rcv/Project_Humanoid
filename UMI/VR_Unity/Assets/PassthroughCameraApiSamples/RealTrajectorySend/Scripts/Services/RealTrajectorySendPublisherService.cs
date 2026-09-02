// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Globalization;
using System.Text;
using NetMQ;
using NetMQ.Sockets;
using UnityEngine;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    internal sealed class RealTrajectorySendPublisherService
    {
        private readonly RealTrajectorySendCameraService m_cameraService;
        private readonly RealTrajectorySendPlacementService m_placementService;
        private readonly RealTrajectorySendControllerPoseService m_controllerPoseService;
        private readonly string m_zmqBindAddress;
        private readonly float m_zmqPublishRateHz;
        private readonly bool m_zmqSendImage;
        private readonly bool m_zmqSendRgb;
        private readonly bool m_zmqImageFlipV;

        private long m_zmqSequence;
        private RealtimeZmqPublisher m_zmqPublisher;
        private string m_zmqStatus = "off";
        private float m_nextZmqPublishTime;
        private float m_zmqStatsWindowStartRealtime;
        private int m_zmqWindowEePoseCount;
        private int m_zmqWindowPayloadCount;
        private int m_zmqWindowFreshCameraFrameCount;
        private float m_zmqEePoseHz;
        private float m_zmqPayloadHz;
        private float m_zmqFreshCameraHz;
        private float m_zmqEeRotationDifferenceDeg;
        private bool m_hasZmqEeRotationDifference;
        private byte[] m_zmqCachedImageBytes;
        private int m_zmqCachedImageWidth;
        private int m_zmqCachedImageHeight;
        private int m_zmqCachedImageChannels;
        private DateTime m_zmqCachedCameraTimestampUtc;
        private long m_zmqLastObservedCameraTimestampNsMonotonic;
        private PoseValue m_zmqCachedLeftTcp;
        private PoseValue m_zmqCachedRightTcp;
        private PoseValue m_zmqCachedHead;
        private bool m_zmqHasPendingCameraBundle;
        private string m_zmqLastError = "";
        public RealTrajectorySendPublisherService(
            RealTrajectorySendCameraService cameraService,
            RealTrajectorySendPlacementService placementService,
            RealTrajectorySendControllerPoseService controllerPoseService,
            string zmqBindAddress,
            float zmqPublishRateHz,
            bool zmqSendImage,
            bool zmqSendRgb,
            bool zmqImageFlipV)
        {
            m_cameraService = cameraService;
            m_placementService = placementService;
            m_controllerPoseService = controllerPoseService;
            m_zmqBindAddress = zmqBindAddress;
            m_zmqPublishRateHz = zmqPublishRateHz;
            m_zmqSendImage = zmqSendImage;
            m_zmqSendRgb = zmqSendRgb;
            m_zmqImageFlipV = zmqImageFlipV;
        }

        public void Start()
        {
            Stop();
            m_zmqHasPendingCameraBundle = false;
            m_zmqLastObservedCameraTimestampNsMonotonic = 0;
            m_hasZmqEeRotationDifference = false;
            m_zmqPublisher = new RealtimeZmqPublisher();
            if (m_zmqPublisher.TryBind(m_zmqBindAddress, out var status))
            {
                m_zmqStatus = status;
                Debug.Log($"RealTrajectorySend ZMQ publisher ready: {status}");
                return;
            }

            m_zmqStatus = status;
            Debug.LogWarning($"RealTrajectorySend ZMQ publisher unavailable: {status}");
        }

        public void Stop()
        {
            m_zmqPublisher?.Dispose();
            m_zmqPublisher = null;
        }

        public PublisherUpdateResult Update()
        {
            var hasVisualization = false;
            var visualization = ControllerPoseVisualization.Empty;

            // Camera freshness must be observed before the scheduler gate. This
            // intentionally allows a fresh frame to replace an unsent bundle.
            UpdateZmqCameraCache(ref hasVisualization, ref visualization);
            var now = Time.unscaledTime;
            if (m_zmqPublishRateHz <= 0f)
            {
                PublishRealtimeZmqFrame(ref hasVisualization, ref visualization);
                UpdateRealtimeZmqStats();
                return new PublisherUpdateResult(
                    hasVisualization,
                    visualization,
                    true,
                    BuildStatus());
            }

            if (now < m_nextZmqPublishTime)
            {
                return new PublisherUpdateResult(
                    hasVisualization,
                    visualization,
                    false,
                    null);
            }

            var interval = 1f / m_zmqPublishRateHz;
            m_nextZmqPublishTime = NextScheduledTime(m_nextZmqPublishTime, now, interval);
            PublishRealtimeZmqFrame(ref hasVisualization, ref visualization);
            UpdateRealtimeZmqStats();
            return new PublisherUpdateResult(
                hasVisualization,
                visualization,
                true,
                BuildStatus());
        }

        public string BuildStatus()
        {
            var ready = m_zmqPublisher != null && m_zmqPublisher.IsReady ? "sending" : "not sending";
            var placement = m_placementService.HasCurrentPlacementPose ? "ok" : "missing placement";
            var cameraReady = m_cameraService != null && m_cameraService.IsReady();
            var camera = cameraReady ? "ok" : "waiting";
            var error = string.IsNullOrEmpty(m_zmqLastError) ? "none" : m_zmqLastError;
            var image = m_zmqSendImage ? $"on, camera {camera}" : "off";
            var eeRotationDifference = m_hasZmqEeRotationDifference
                ? $"{m_zmqEeRotationDifferenceDeg:F1} deg"
                : "--";
            var status =
                $"zmq/seq: {ready} ({m_zmqSequence})\n" +
                $"image/ee/payload: {m_zmqFreshCameraHz:F1}/{m_zmqEePoseHz:F1}/{m_zmqPayloadHz:F1} Hz " +
                $"(target {m_zmqPublishRateHz:F1})\n" +
                $"ee rotation diff: {eeRotationDifference} (0 = parallel)\n" +
                BuildRobotPoseDistanceStatus();
            var hasIssue = !m_placementService.HasCurrentPlacementPose ||
                           (m_zmqSendImage && !cameraReady) ||
                           !string.IsNullOrEmpty(m_zmqLastError);
            if (hasIssue)
            {
                status +=
                    $"\nee frame: {ZmqEePoseFrameName()}\n" +
                    $"placement/image: {placement}/{image}\n" +
                    $"{m_placementService.PlacementLoadStatus}\n" +
                    $"error: {error}";
            }

            return status;
        }

        private void UpdateZmqCameraCache(
            ref bool hasVisualization,
            ref ControllerPoseVisualization visualization)
        {
            if (!m_zmqSendImage || m_cameraService == null || !m_cameraService.IsReady())
            {
                return;
            }

            if (!m_cameraService.Camera.IsUpdatedThisFrame)
            {
                return;
            }

            if (!m_cameraService.TryGetMonotonicTimestampNs(out var cameraTimestampNsMonotonic) ||
                cameraTimestampNsMonotonic <= 0)
            {
                m_zmqLastError = "camera monotonic timestamp unavailable";
                return;
            }

            if (cameraTimestampNsMonotonic == m_zmqLastObservedCameraTimestampNsMonotonic)
            {
                return;
            }

            m_zmqLastObservedCameraTimestampNsMonotonic = cameraTimestampNsMonotonic;
            m_zmqWindowFreshCameraFrameCount++;
            var cameraTimestampUtc = m_cameraService.Camera.Timestamp.ToUniversalTime();
            if (!m_cameraService.TryCopyFrame(
                    m_zmqSendRgb,
                    out var imageBytes,
                    out var width,
                    out var height,
                    out var channels))
            {
                return;
            }

            var cameraTimestampSeconds = cameraTimestampNsMonotonic * 1e-9;
            if (!TryReadRobotBaseTcpForZmq(
                    true,
                    cameraTimestampSeconds,
                    out var leftTcp,
                    out var rightTcp,
                    out var head,
                    ref hasVisualization,
                    ref visualization))
            {
                m_zmqLastError = "missing timestamp-aligned left/right TCP or head pose";
                return;
            }

            m_zmqCachedImageBytes = imageBytes;
            m_zmqCachedImageWidth = width;
            m_zmqCachedImageHeight = height;
            m_zmqCachedImageChannels = channels;
            m_zmqCachedCameraTimestampUtc = cameraTimestampUtc;
            m_zmqCachedLeftTcp = leftTcp;
            m_zmqCachedRightTcp = rightTcp;
            m_zmqCachedHead = head;
            m_zmqHasPendingCameraBundle = true;
            m_zmqWindowEePoseCount++;
        }

        private static float NextScheduledTime(float previousNextTime, float now, float interval)
        {
            if (previousNextTime <= 0f || now - previousNextTime > interval * 4f)
            {
                return now + interval;
            }

            var nextTime = previousNextTime + interval;
            return nextTime <= now ? now + interval : nextTime;
        }

        private void PublishRealtimeZmqFrame(
            ref bool hasVisualization,
            ref ControllerPoseVisualization visualization)
        {
            if (m_zmqPublisher == null || !m_zmqPublisher.IsReady)
            {
                m_zmqLastError = m_zmqStatus;
                return;
            }

            var unixSeconds = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds() / 1000.0;
            var hasCameraTimestamp = false;
            byte[] imageBytes = null;
            string json;
            PoseValue leftTcp;
            PoseValue rightTcp;
            PoseValue head;
            if (m_zmqSendImage)
            {
                if (!m_zmqHasPendingCameraBundle)
                {
                    return;
                }

                imageBytes = m_zmqCachedImageBytes;
                hasCameraTimestamp = true;
                unixSeconds = (m_zmqCachedCameraTimestampUtc.ToUniversalTime() - DateTime.UnixEpoch).TotalSeconds;
                leftTcp = m_zmqCachedLeftTcp;
                rightTcp = m_zmqCachedRightTcp;
                head = m_zmqCachedHead;
            }
            else if (!TryReadRobotBaseTcpForZmq(
                         false,
                         0.0,
                         out leftTcp,
                         out rightTcp,
                         out head,
                         ref hasVisualization,
                         ref visualization))
            {
                m_zmqLastError = "missing left/right TCP or head pose";
                return;
            }

            var seq = m_zmqSequence + 1;
            if (m_zmqSendImage)
            {
                json = BuildZmqJson(
                    seq,
                    unixSeconds,
                    m_zmqCachedImageWidth,
                    m_zmqCachedImageHeight,
                    m_zmqCachedImageChannels,
                    leftTcp,
                    rightTcp,
                    head);
            }
            else
            {
                json = BuildZmqPoseOnlyJson(seq, unixSeconds, leftTcp, rightTcp, head);
            }

            // JSON and controller buttons are intentionally rebuilt on retries.
            var jsonBytes = Encoding.UTF8.GetBytes(json);
            if (!m_zmqSendImage)
            {
                m_zmqWindowEePoseCount++;
            }

            if (m_zmqPublisher.TrySend(jsonBytes, imageBytes, out var status))
            {
                m_zmqSequence = seq;
                m_zmqStatus = status;
                m_zmqLastError = "";
                m_zmqWindowPayloadCount++;
                m_zmqEeRotationDifferenceDeg = Quaternion.Angle(
                    NormalizeQuaternion(leftTcp.rotation),
                    NormalizeQuaternion(rightTcp.rotation));
                m_hasZmqEeRotationDifference = true;
                if (hasCameraTimestamp)
                {
                    m_zmqHasPendingCameraBundle = false;
                }
            }
            else
            {
                m_zmqStatus = status;
                m_zmqLastError = status;
            }
        }

        private void UpdateRealtimeZmqStats()
        {
            if (m_zmqStatsWindowStartRealtime <= 0f)
            {
                m_zmqStatsWindowStartRealtime = Time.realtimeSinceStartup;
                return;
            }

            var now = Time.realtimeSinceStartup;
            var duration = now - m_zmqStatsWindowStartRealtime;
            if (duration < 1f)
            {
                return;
            }

            m_zmqEePoseHz = m_zmqWindowEePoseCount / duration;
            m_zmqPayloadHz = m_zmqWindowPayloadCount / duration;
            m_zmqFreshCameraHz = m_zmqWindowFreshCameraFrameCount / duration;
            m_zmqWindowEePoseCount = 0;
            m_zmqWindowPayloadCount = 0;
            m_zmqWindowFreshCameraFrameCount = 0;
            m_zmqStatsWindowStartRealtime = now;
        }

        private bool TryReadRobotBaseTcpForZmq(
            bool useControllerTimestamp,
            double controllerTimestampSeconds,
            out PoseValue leftTcpUrdf,
            out PoseValue rightTcpUrdf,
            out PoseValue headUrdf,
            ref bool hasVisualization,
            ref ControllerPoseVisualization visualization)
        {
            var success = m_controllerPoseService.TryReadRobotBaseTcpForZmq(
                useControllerTimestamp,
                controllerTimestampSeconds,
                m_placementService.HasCurrentPlacementPose,
                m_placementService.CurrentVrTableMarker,
                m_placementService.CurrentVrRobotBase,
                out leftTcpUrdf,
                out rightTcpUrdf,
                out headUrdf,
                out visualization);
            hasVisualization = true;
            return success;
        }

        private string BuildZmqJson(
            long seq,
            double unixSeconds,
            int width,
            int height,
            int channels,
            PoseValue leftTcpUrdf,
            PoseValue rightTcpUrdf,
            PoseValue head)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"ee_frame\":\"{ZmqEePoseFrameName()}\"," +
                $"\"buttons\":{BuildControllerButtonsJson()}," +
                $"\"image\":{{\"h\":{height},\"w\":{width},\"c\":{channels},\"order\":\"{(channels == 3 ? "RGB" : "RGBA")}\",\"flip_v\":{(m_zmqImageFlipV ? "true" : "false")}}}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}," +
                $"\"head\":{PoseToZmqJson(head)}" +
                "}";
        }

        private string BuildZmqPoseOnlyJson(
            long seq,
            double unixSeconds,
            PoseValue leftTcpUrdf,
            PoseValue rightTcpUrdf,
            PoseValue head)
        {
            return
                "{" +
                $"\"seq\":{seq}," +
                $"\"t_capture\":{unixSeconds.ToString("F6", CultureInfo.InvariantCulture)}," +
                $"\"ee_frame\":\"{ZmqEePoseFrameName()}\"," +
                $"\"buttons\":{BuildControllerButtonsJson()}," +
                $"\"left\":{PoseToZmqJson(leftTcpUrdf)}," +
                $"\"right\":{PoseToZmqJson(rightTcpUrdf)}," +
                $"\"head\":{PoseToZmqJson(head)}" +
                "}";
        }

        private static string ZmqEePoseFrameName()
        {
            return "robot_base";
        }

        private static string BuildControllerButtonsJson()
        {
            var leftThumbstick = OVRInput.Get(OVRInput.RawAxis2D.LThumbstick);
            var rightThumbstick = OVRInput.Get(OVRInput.RawAxis2D.RThumbstick);
            return
                "{" +
                "\"left\":{" +
                $"\"a\":{BoolJson(OVRInput.Get(OVRInput.RawButton.A))}," +
                $"\"b\":{BoolJson(OVRInput.Get(OVRInput.RawButton.B))}," +
                $"\"index_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RIndexTrigger))}," +
                $"\"hand_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RHandTrigger))}," +
                $"\"thumbstick_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.RThumbstick))}," +
                $"\"index_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.RIndexTrigger))}," +
                $"\"hand_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.RHandTrigger))}," +
                $"\"thumbstick\":[{FloatJson(rightThumbstick.x)},{FloatJson(rightThumbstick.y)}]" +
                "}," +
                "\"right\":{" +
                $"\"x\":{BoolJson(OVRInput.Get(OVRInput.RawButton.X))}," +
                $"\"y\":{BoolJson(OVRInput.Get(OVRInput.RawButton.Y))}," +
                $"\"menu\":{BoolJson(OVRInput.Get(OVRInput.RawButton.Start))}," +
                $"\"index_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LIndexTrigger))}," +
                $"\"hand_trigger_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LHandTrigger))}," +
                $"\"thumbstick_pressed\":{BoolJson(OVRInput.Get(OVRInput.RawButton.LThumbstick))}," +
                $"\"index_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.LIndexTrigger))}," +
                $"\"hand_trigger\":{FloatJson(OVRInput.Get(OVRInput.RawAxis1D.LHandTrigger))}," +
                $"\"thumbstick\":[{FloatJson(leftThumbstick.x)},{FloatJson(leftThumbstick.y)}]" +
                "}" +
                "}";
        }

        private static string BoolJson(bool value)
        {
            return value ? "true" : "false";
        }

        private static string FloatJson(float value)
        {
            return value.ToString("F4", CultureInfo.InvariantCulture);
        }

        private static string PoseToZmqJson(PoseValue pose)
        {
            var rotation = NormalizeQuaternion(pose.rotation);
            return
                "{" +
                $"\"pos\":[{pose.position.x.ToString("F6", CultureInfo.InvariantCulture)},{pose.position.y.ToString("F6", CultureInfo.InvariantCulture)},{pose.position.z.ToString("F6", CultureInfo.InvariantCulture)}]," +
                $"\"quat\":[{rotation.x.ToString("F7", CultureInfo.InvariantCulture)},{rotation.y.ToString("F7", CultureInfo.InvariantCulture)},{rotation.z.ToString("F7", CultureInfo.InvariantCulture)},{rotation.w.ToString("F7", CultureInfo.InvariantCulture)}]" +
                "}";
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(
                rotation.x * rotation.x +
                rotation.y * rotation.y +
                rotation.z * rotation.z +
                rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(
                rotation.x / length,
                rotation.y / length,
                rotation.z / length,
                rotation.w / length);
        }

        private string BuildRobotPoseDistanceStatus()
        {
            var leftTcp = m_placementService.LeftEeTransform;
            var rightTcp = m_placementService.RightEeTransform;
            var robotHead = m_placementService.RobotHeadTransform;
            var leftDistance = m_controllerPoseService.HasLatestLeftTcpVr && rightTcp != null
                ? Vector3.Distance(m_controllerPoseService.LatestLeftTcpVr.position, rightTcp.position)
                    .ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var rightDistance = m_controllerPoseService.HasLatestRightTcpVr && leftTcp != null
                ? Vector3.Distance(m_controllerPoseService.LatestRightTcpVr.position, leftTcp.position)
                    .ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var headDistance = m_controllerPoseService.HasLatestHeadVr && robotHead != null
                ? Vector3.Distance(m_controllerPoseService.LatestHeadVr.position, robotHead.position)
                    .ToString("F3", CultureInfo.InvariantCulture)
                : "--";
            var headHeightDifferenceCm = m_controllerPoseService.HasLatestHeadVr && robotHead != null
                ? (Mathf.Abs(m_controllerPoseService.LatestHeadVr.position.y - robotHead.position.y) * 100f)
                    .ToString("F1", CultureInfo.InvariantCulture)
                : "--";
            var headRotationDifference = m_controllerPoseService.HasLatestHeadVr && robotHead != null
                ? Quaternion.Angle(
                        NormalizeQuaternion(m_controllerPoseService.LatestHeadVr.rotation),
                        NormalizeQuaternion(robotHead.rotation))
                    .ToString("F1", CultureInfo.InvariantCulture)
                : "--";
            return
                $"distance l_ee/r_ee/head: {leftDistance}/{rightDistance}/{headDistance} m " +
                $"head_h: {headHeightDifferenceCm} cm\n" +
                $"head quat diff: {headRotationDifference} deg";
        }

        private sealed class RealtimeZmqPublisher : IDisposable
        {
            private PublisherSocket m_socket;

            public bool IsReady { get; private set; }

            public bool TryBind(string bindAddress, out string status)
            {
                try
                {
                    m_socket = new PublisherSocket();
                    m_socket.Options.SendHighWatermark = 4;
                    m_socket.Options.Linger = TimeSpan.Zero;
                    m_socket.Bind(bindAddress);
                    IsReady = true;
                    status = $"PUB {bindAddress}";
                    return true;
                }
                catch (Exception e)
                {
                    Dispose();
                    status = $"NetMQ bind failed: {e.Message}";
                    return false;
                }
            }

            public bool TrySend(byte[] jsonBytes, byte[] imageBytes, out string status)
            {
                if (!IsReady || m_socket == null)
                {
                    status = "NetMQ not ready";
                    return false;
                }

                try
                {
                    var sent = imageBytes == null || imageBytes.Length == 0
                        ? m_socket.TrySendFrame(TimeSpan.Zero, jsonBytes)
                        : m_socket.TrySendMultipartBytes(TimeSpan.Zero, new[] { jsonBytes, imageBytes });
                    if (!sent)
                    {
                        status = "NetMQ send skipped: would block";
                        return false;
                    }

                    status = "ok";
                    return true;
                }
                catch (Exception e)
                {
                    status = $"NetMQ send failed: {e.Message}";
                    return false;
                }
            }

            public void Dispose()
            {
                IsReady = false;
                m_socket?.Close();
                m_socket?.Dispose();
                m_socket = null;
                NetMQConfig.Cleanup(false);
            }
        }
    }

    internal readonly struct PublisherUpdateResult
    {
        public readonly bool hasVisualization;
        public readonly ControllerPoseVisualization visualization;
        public readonly bool hasStatus;
        public readonly string status;

        public PublisherUpdateResult(
            bool hasVisualization,
            ControllerPoseVisualization visualization,
            bool hasStatus,
            string status)
        {
            this.hasVisualization = hasVisualization;
            this.visualization = visualization;
            this.hasStatus = hasStatus;
            this.status = status;
        }
    }
}
