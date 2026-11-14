using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.Text;
using System.Threading;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json;

namespace PassthroughCameraSamples.DataCollection
{
    public sealed class ViveTrackerStatusReceiver : IDisposable
    {
        private const string Topic = "vive.trackers";
        private readonly object m_gate = new object();
        private readonly string m_endpoint;
        private readonly double m_timeoutSeconds;
        private readonly SortedDictionary<string, string> m_states = new SortedDictionary<string, string>(StringComparer.Ordinal);
        private readonly Dictionary<string, string> m_roles = new Dictionary<string, string>(StringComparer.Ordinal);
        private Thread m_worker;
        private volatile bool m_stop;
        private string m_streamId;
        private string m_origin;
        private long m_sequence = -1;
        private long m_lastReceiveTicks;
        private long m_receivedFrames;
        private long m_rateStarted;
        private int m_rateFrames;
        private double m_receiveHz;
        private int m_rejected;
        private string m_error;
        private ViveTrackerStatusFrame m_latestFrame;

        public ViveTrackerStatusReceiver(string endpoint, double timeoutSeconds)
        {
            m_endpoint = endpoint;
#if UNITY_ANDROID && !UNITY_EDITOR
            using var player = new UnityEngine.AndroidJavaClass("com.unity3d.player.UnityPlayer");
            using var activity = player.GetStatic<UnityEngine.AndroidJavaObject>("currentActivity");
            using var intent = activity.Call<UnityEngine.AndroidJavaObject>("getIntent");
            if (intent.Call<bool>("getBooleanExtra", "vive_tracker_usb", false))
                m_endpoint = "tcp://127.0.0.1:5555";
#endif
            m_timeoutSeconds = Math.Max(0.1d, timeoutSeconds);
        }

        public void Start()
        {
            if (m_worker != null)
            {
                return;
            }
            m_worker = new Thread(Receive) { IsBackground = true, Name = "ViveTrackerStatus" };
            m_worker.Start();
        }

        public long ReceivedFrames { get { lock (m_gate) return m_receivedFrames; } }

        public string GetCalibrationStatusText(string selectedSerial)
        {
            lock (m_gate)
            {
                var stale = m_lastReceiveTicks != 0 &&
                    (Stopwatch.GetTimestamp() - m_lastReceiveTicks) / (double)Stopwatch.Frequency > m_timeoutSeconds;
                var live = !m_stop && m_lastReceiveTicks != 0 && !stale;
                var connection = m_stop ? "STOPPED" : m_lastReceiveTicks == 0 ? "WAITING" : stale ? "STALE" : "LIVE";
                var state = !live ? "unavailable" : selectedSerial != null &&
                    m_roles.TryGetValue(selectedSerial, out var role) && role == "WorldAnker" &&
                    m_states.TryGetValue(selectedSerial, out var trackerState) ? trackerState : "not found";
                return $"VIVE {connection} / WorldAnker: {state}" +
                    (string.IsNullOrEmpty(m_error) ? "" : "\n" + m_error);
            }
        }

        public string GetStatusText(bool rolesOnly = false)
        {
            lock (m_gate)
            {
                var text = new StringBuilder("VIVE ");
                var stale = m_lastReceiveTicks != 0 &&
                    (Stopwatch.GetTimestamp() - m_lastReceiveTicks) / (double)Stopwatch.Frequency > m_timeoutSeconds;
                if (m_lastReceiveTicks == 0)
                {
                    text.Append(m_error == null ? "WAITING " : "ERROR ").Append(m_endpoint);
                }
                else
                {
                    var age = (Stopwatch.GetTimestamp() - m_lastReceiveTicks) / (double)Stopwatch.Frequency;
                    text.Append(m_stop ? "STOPPED" : stale ? "STALE" : "LIVE")
                        .Append(" seq=").Append(m_sequence)
                        .Append(" age=").Append(age.ToString("F2", CultureInfo.InvariantCulture)).Append("s");
                }
                if (m_rejected > 0)
                {
                    text.Append(" rejected=").Append(m_rejected);
                }
                if (rolesOnly)
                {
                    text.Append("\nRX ").Append((m_stop || stale ? 0d : m_receiveHz).ToString("F1", CultureInfo.InvariantCulture))
                        .Append(" Hz  frames=").Append(m_receivedFrames);
                }
                if (!string.IsNullOrEmpty(m_error))
                {
                    text.Append("\n  ").Append(m_error);
                }
                foreach (var tracker in m_states)
                {
                    var label = rolesOnly ? m_roles[tracker.Key] : tracker.Key;
                    text.Append('\n').Append(label).Append(": ")
                        .Append(m_stop ? "STOPPED" : stale ? $"STALE (last: {tracker.Value})" : tracker.Value);
                }
                if (m_lastReceiveTicks != 0 && m_states.Count == 0)
                {
                    text.Append("\n  no trackers");
                }
                return text.ToString();
            }
        }

        public bool TryGetLatestFrame(out ViveTrackerStatusFrame frame)
        {
            return TryGetLatestFrame(out frame, out _);
        }

        public bool TryGetLatestFrame(out ViveTrackerStatusFrame frame, out long receivedTicks)
        {
            lock (m_gate)
            {
                var fresh = !m_stop && m_lastReceiveTicks != 0 &&
                    (Stopwatch.GetTimestamp() - m_lastReceiveTicks) / (double)Stopwatch.Frequency <= m_timeoutSeconds;
                frame = fresh ? m_latestFrame : null;
                receivedTicks = m_lastReceiveTicks;
                return frame != null;
            }
        }

        private void Receive()
        {
            try
            {
                using var socket = new SubscriberSocket();
                socket.Options.Linger = TimeSpan.Zero;
                socket.Options.ReceiveHighWatermark = 100;
                socket.Subscribe(Topic);
                socket.Connect(m_endpoint);
                var decoder = new UTF8Encoding(false, true);
                while (!m_stop)
                {
                    var message = new NetMQMessage();
                    if (!socket.TryReceiveMultipartMessage(TimeSpan.FromMilliseconds(100), ref message))
                    {
                        continue;
                    }
                    try
                    {
                        if (message.FrameCount != 2 || decoder.GetString(message[0].ToByteArray()) != Topic)
                        {
                            throw new FormatException("Expected exact topic and two parts");
                        }
                        var frame = ViveTrackerStatusFrame.Parse(decoder.GetString(message[1].ToByteArray()));
                        lock (m_gate)
                        {
                            if (frame.StreamId != m_streamId || frame.Origin != m_origin)
                            {
                                m_states.Clear();
                                m_roles.Clear();
                                m_rateStarted = 0;
                                m_sequence = -1;
                                m_streamId = frame.StreamId;
                                m_origin = frame.Origin;
                            }
                            if (frame.Sequence <= m_sequence)
                            {
                                continue;
                            }
                            foreach (var serial in new List<string>(m_states.Keys))
                            {
                                m_states[serial] = "MISSING";
                            }
                            foreach (var tracker in frame.Trackers)
                            {
                                m_states[tracker.Key] = tracker.Value;
                                m_roles[tracker.Key] = string.IsNullOrWhiteSpace(frame.Roles[tracker.Key]) ? "Unknown role" : frame.Roles[tracker.Key];
                            }
                            var now = Stopwatch.GetTimestamp();
                            if (m_rateStarted == 0 || (now - m_lastReceiveTicks) / (double)Stopwatch.Frequency > m_timeoutSeconds)
                            {
                                m_rateStarted = now;
                                m_rateFrames = 0;
                                m_receiveHz = 0;
                            }
                            m_receivedFrames++;
                            m_rateFrames++;
                            var elapsed = (now - m_rateStarted) / (double)Stopwatch.Frequency;
                            if (elapsed >= 1d)
                            {
                                m_receiveHz = m_rateFrames / elapsed;
                                m_rateStarted = now;
                                m_rateFrames = 0;
                            }
                            m_sequence = frame.Sequence;
                            m_latestFrame = frame;
                            m_lastReceiveTicks = now;
                            m_error = null;
                        }
                    }
                    catch (Exception error) when (error is JsonException || error is FormatException ||
                                                  error is InvalidCastException || error is OverflowException ||
                                                  error is ArgumentException)
                    {
                        lock (m_gate)
                        {
                            m_rejected++;
                            m_error = error is JsonException
                                ? "Rejected: malformed JSON"
                                : "Rejected: invalid topic, frame or pose";
                        }
                    }
                }
            }
            catch (Exception error)
            {
                lock (m_gate)
                {
                    m_error = "Receiver stopped: " + error.Message;
                    m_stop = true;
                }
            }
        }

        public void Dispose()
        {
            m_stop = true;
            // The existing publisher owns process-wide NetMQ cleanup; stop this socket first.
            m_worker?.Join();
        }
    }
}
