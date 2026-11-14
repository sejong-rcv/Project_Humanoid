using System;
using System.Collections.Concurrent;
using System.IO;
using System.Text;
using System.Threading;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiMp4RecordingSession : IDisposable
    {
        private readonly BlockingCollection<UmiRecordedFrame> m_frames = new BlockingCollection<UmiRecordedFrame>(4);
        private readonly Thread m_worker;
        private readonly JObject m_metadata;
        private readonly Vector2Int m_resolution;
        private volatile bool m_ready;
        private volatile bool m_finished;
        private volatile string m_error;
        private int m_written;
        private int m_invalidPoses;
        private int m_invalidCameraPoses;
        private int m_skippedFrames;
        private long m_firstTicks;
        private long m_lastTicks;
        private double m_encoderMilliseconds;
        private double m_encoderMaxMilliseconds;
        public string DirectoryPath { get; }
        public bool IsReady => m_ready;
        public bool IsFinished => m_finished;
        public string Error => m_error;
        public int WrittenFrames => Volatile.Read(ref m_written);

        public UmiMp4RecordingSession(string root, Vector2Int resolution, JObject metadata)
        {
            DirectoryPath = Path.Combine(root, DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") + "_" +
                Guid.NewGuid().ToString("N").Substring(0, 6));
            Directory.CreateDirectory(DirectoryPath);
            m_resolution = resolution;
            m_metadata = metadata;
            m_metadata["schema_version"] = 2;
            m_metadata["created_utc"] = DateTime.UtcNow.ToString("O");
            m_metadata["status"] = "recording";
            m_metadata["video_file"] = "left_rgb.mp4";
            m_metadata["trajectory_file"] = "ee_trajectory.jsonl";
            m_metadata["width"] = resolution.x;
            m_metadata["height"] = resolution.y;
            m_metadata["requested_fps"] = 30;
            m_metadata["codec"] = "H264 / MP4 / camera-derived presentation timestamps / no B frames";
            SaveMetadata();
            m_worker = new Thread(Run) { IsBackground = true, Name = "UmiRgbMp4Writer" };
            m_worker.Start();
        }

        public bool TryWrite(UmiRecordedFrame frame) => m_error == null && !m_frames.IsAddingCompleted &&
            m_frames.TryAdd(frame);

        public void Complete(string error = null, int skippedFrames = 0)
        {
            if (error != null) m_error = m_error ?? error;
            m_skippedFrames = Math.Max(m_skippedFrames, skippedFrames);
            m_frames.CompleteAdding();
        }

        private void Run()
        {
#if UNITY_ANDROID && !UNITY_EDITOR
            AndroidJavaObject encoder = null;
            var attached = false;
            var encodedFrames = 0;
            try
            {
                if (AndroidJNI.AttachCurrentThread() != 0) throw new InvalidOperationException("JNI thread attach failed");
                attached = true;
                encoder = new AndroidJavaObject("com.samples.umi.UmiRgbMp4",
                    Path.Combine(DirectoryPath, "left_rgb.mp4"), m_resolution.x, m_resolution.y);
                using var output = new StreamWriter(Path.Combine(DirectoryPath, "ee_trajectory.jsonl"),
                    false, new UTF8Encoding(false));
                m_ready = true;
                foreach (var frame in m_frames.GetConsumingEnumerable())
                {
                    if (frame.Index != m_written) throw new InvalidDataException("Recording frame order changed");
                    if (m_written == 0) m_firstTicks = frame.CameraUtcTicks;
                    var started = System.Diagnostics.Stopwatch.GetTimestamp();
                    encoder.Call("write", frame.Rgba, (frame.CameraUtcTicks - m_firstTicks) / 10);
                    var elapsed = (System.Diagnostics.Stopwatch.GetTimestamp() - started) * 1000d /
                        System.Diagnostics.Stopwatch.Frequency;
                    output.WriteLine(frame.ToJson(m_firstTicks).ToString(Formatting.None));
                    output.Flush();
                    m_encoderMilliseconds += elapsed;
                    m_encoderMaxMilliseconds = Math.Max(m_encoderMaxMilliseconds, elapsed);
                    if (frame.Poses?.Left.HasValue != true || !frame.Poses.Right.HasValue) m_invalidPoses++;
                    if (!frame.CameraPose.HasValue) m_invalidCameraPoses++;
                    m_lastTicks = frame.CameraUtcTicks;
                    Interlocked.Increment(ref m_written);
                }
            }
            catch (Exception error)
            {
                m_error = error.ToString();
            }
            finally
            {
                if (encoder != null)
                {
                    try { encodedFrames = encoder.Call<int>("finish"); }
                    catch (Exception error) { m_error = m_error ?? error.ToString(); }
                    encoder.Dispose();
                }
                if (attached) AndroidJNI.DetachCurrentThread();
                if (m_error == null && encodedFrames != m_written)
                    m_error = $"Video/trajectory count mismatch: {encodedFrames}/{m_written}";
                FinishMetadata(encodedFrames);
            }
#else
            m_error = "RGB MP4 recording requires a Quest Android build";
            FinishMetadata(0);
#endif
        }

        private void FinishMetadata(int encodedFrames)
        {
            try
            {
                m_metadata["status"] = m_error == null ? "complete" : "failed";
                m_metadata["completed_utc"] = DateTime.UtcNow.ToString("O");
                m_metadata["trajectory_frames"] = m_written;
                m_metadata["video_frames"] = encodedFrames;
                m_metadata["frames_with_invalid_pose"] = m_invalidPoses;
                m_metadata["frames_with_invalid_camera_pose"] = m_invalidCameraPoses;
                m_metadata["camera_frames_skipped_backpressure"] = m_skippedFrames;
                m_metadata["encoder_write_mean_ms"] = m_written > 0 ? m_encoderMilliseconds / m_written : 0d;
                m_metadata["encoder_write_max_ms"] = m_encoderMaxMilliseconds;
                m_metadata["measured_capture_hz"] = m_written > 1
                    ? (m_written - 1) * (double)TimeSpan.TicksPerSecond / (m_lastTicks - m_firstTicks) : 0d;
                m_metadata["error"] = m_error;
                SaveMetadata();
            }
            catch (Exception error)
            {
                m_error = m_error ?? error.ToString();
            }
            finally { m_finished = true; }
        }

        private void SaveMetadata()
        {
            var path = Path.Combine(DirectoryPath, "session.json");
            File.WriteAllText(path + ".tmp", m_metadata.ToString(Formatting.Indented));
            File.Copy(path + ".tmp", path, true);
            File.Delete(path + ".tmp");
        }

        public void Dispose()
        {
            Complete();
            m_worker.Join();
            m_frames.Dispose();
        }
    }
}
