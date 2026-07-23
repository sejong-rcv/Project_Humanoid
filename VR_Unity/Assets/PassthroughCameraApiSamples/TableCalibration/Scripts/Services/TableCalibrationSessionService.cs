// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Meta.XR;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

namespace PassthroughCameraSamples.TableCalibration
{
    internal sealed class TableCalibrationSessionService
    {
        private const string DefaultCaptureDirectoryName = "TableCalibrationCaptures";
        private const string DefaultOutputFileName = "T_VR_TableMarker.json";

        private readonly string m_sessionDirectory;
        private readonly string m_outputFileName;
        private readonly int m_markerId;
        private readonly float m_markerSizeMeters;
        private readonly SessionMetadata m_sessionMetadata;
        private int m_nextSampleIndex;
        private string m_lastJsonSaveStatus;

        public string SessionDirectory => m_sessionDirectory;
        public int SampleCount => m_sessionMetadata.samples.Count;

        public TableCalibrationSessionService(
            string persistentDataPath,
            string captureDirectoryName,
            string outputFileName,
            ArucoDictionary dictionary,
            int markerId,
            float markerSizeMeters)
        {
            var sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            var resolvedCaptureDirectoryName = string.IsNullOrEmpty(captureDirectoryName)
                ? DefaultCaptureDirectoryName
                : captureDirectoryName;
            m_outputFileName = string.IsNullOrEmpty(outputFileName)
                ? DefaultOutputFileName
                : outputFileName;
            m_sessionDirectory = Path.Combine(persistentDataPath, resolvedCaptureDirectoryName, sessionId);
            Directory.CreateDirectory(m_sessionDirectory);
            m_markerId = markerId;
            m_markerSizeMeters = markerSizeMeters;
            m_sessionMetadata = new SessionMetadata
            {
                session_id = sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                dictionary = dictionary.ToString(),
                marker_id = markerId,
                marker_size_m = markerSizeMeters,
                samples = new List<CalibrationSampleMetadata>()
            };
            Debug.Log($"Base calibration output will be saved to: {m_sessionDirectory}");
        }

        public TableCalibrationSaveResult SaveCurrentSample(
            TableCalibrationMarkerObservation observation)
        {
            if (observation == null)
            {
                return new TableCalibrationSaveResult(
                    false,
                    m_sessionDirectory,
                    m_sessionMetadata.samples.Count,
                    "No marker to save");
            }

            var previousSampleCount = m_sessionMetadata.samples.Count;
            var previousNextSampleIndex = m_nextSampleIndex;
            var previousSummary = m_sessionMetadata.summary;
            var previousOutputPath =
                m_sessionMetadata.mean_vr_table_marker_output_path;
            var previousJsonSaveStatus = m_lastJsonSaveStatus;
            var sample = new CalibrationSampleMetadata
            {
                sample_index = m_nextSampleIndex,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = observation.cameraTimestamp,
                marker_id = m_markerId,
                marker_size_m = m_markerSizeMeters,
                resolution = SerializableVector2Int.From(observation.resolution),
                camera_matrix = CameraMatrixMetadata.From(observation.cameraMatrix),
                camera_pose = PoseMetadata.From(observation.cameraPosition, observation.cameraRotation),
                unity_camera_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = observation.cameraMarkerRvec,
                    tvec = observation.cameraMarkerTvec
                },
                unity_camera_marker_position = SerializableVector3.From(observation.unityCameraMarkerPosition),
                unity_camera_marker_rotation_xyzw = SerializableQuaternion.From(observation.unityCameraMarkerRotation),
                vr_table_marker = PoseMetadata.From(observation.vrTableMarker),
                marker_corners = observation.markerCorners,
                axis_points = observation.axisPoints
            };
            try
            {
                m_nextSampleIndex++;
                m_sessionMetadata.samples.Add(sample);
                UpdateSummaryAndPreview();
                Debug.Log(
                    $"Saved TableCalibration sample #{sample.sample_index:D3}: " +
                    m_sessionDirectory);
                return new TableCalibrationSaveResult(
                    true,
                    m_sessionDirectory,
                    m_sessionMetadata.samples.Count,
                    $"Saved sample {sample.sample_index:D3}\n" +
                    $"Samples: {m_sessionMetadata.samples.Count}\n" +
                    m_lastJsonSaveStatus);
            }
            catch (Exception exception)
            {
                if (m_sessionMetadata.samples.Count > previousSampleCount)
                {
                    m_sessionMetadata.samples.RemoveRange(
                        previousSampleCount,
                        m_sessionMetadata.samples.Count - previousSampleCount);
                }

                m_nextSampleIndex = previousNextSampleIndex;
                m_sessionMetadata.summary = previousSummary;
                m_sessionMetadata.mean_vr_table_marker_output_path =
                    previousOutputPath;
                m_lastJsonSaveStatus = previousJsonSaveStatus;
                var status = $"Save failed: {exception.GetType().Name}";
                Debug.LogError(
                    $"TableCalibration {status}: {exception.Message}");
                return new TableCalibrationSaveResult(
                    false,
                    m_sessionDirectory,
                    m_sessionMetadata.samples.Count,
                    status);
            }
        }

        public TableCalibrationRemoveResult RemoveRecentSample()
        {
            if (m_sessionMetadata.samples.Count == 0)
            {
                return new TableCalibrationRemoveResult(
                    false,
                    m_sessionDirectory,
                    0,
                    "No sample to remove");
            }

            var previousSampleCount = m_sessionMetadata.samples.Count;
            var previousNextSampleIndex = m_nextSampleIndex;
            var previousSummary = m_sessionMetadata.summary;
            var previousOutputPath =
                m_sessionMetadata.mean_vr_table_marker_output_path;
            var previousJsonSaveStatus = m_lastJsonSaveStatus;
            var removed = m_sessionMetadata.samples[previousSampleCount - 1];
            try
            {
                m_sessionMetadata.samples.RemoveAt(previousSampleCount - 1);
                m_nextSampleIndex = m_sessionMetadata.samples.Count == 0
                    ? 0
                    : m_sessionMetadata.samples[m_sessionMetadata.samples.Count - 1].sample_index + 1;
                UpdateSummaryAndPreview();
                Debug.Log(
                    $"Removed TableCalibration sample #{removed.sample_index:D3}: " +
                    m_sessionDirectory);
                return new TableCalibrationRemoveResult(
                    true,
                    m_sessionDirectory,
                    m_sessionMetadata.samples.Count,
                    $"Removed sample {removed.sample_index:D3}\n" +
                    $"Samples: {m_sessionMetadata.samples.Count}");
            }
            catch (Exception exception)
            {
                if (m_sessionMetadata.samples.Count < previousSampleCount)
                {
                    m_sessionMetadata.samples.Add(removed);
                }

                m_nextSampleIndex = previousNextSampleIndex;
                m_sessionMetadata.summary = previousSummary;
                m_sessionMetadata.mean_vr_table_marker_output_path =
                    previousOutputPath;
                m_lastJsonSaveStatus = previousJsonSaveStatus;
                var status = $"Remove failed: {exception.GetType().Name}";
                Debug.LogError(
                    $"TableCalibration {status}: {exception.Message}");
                return new TableCalibrationRemoveResult(
                    false,
                    m_sessionDirectory,
                    m_sessionMetadata.samples.Count,
                    status);
            }
        }

        private void UpdateSummaryAndPreview()
        {
            if (m_sessionMetadata.samples.Count == 0)
            {
                m_sessionMetadata.summary = new CalibrationSummaryMetadata
                {
                    sample_count = 0
                };
                m_sessionMetadata.mean_vr_table_marker_output_path = string.Empty;
                DeleteSessionOutput(m_outputFileName);
                return;
            }

            var vrTablePoses = new List<TableCalibrationPose>();
            foreach (var sample in m_sessionMetadata.samples)
            {
                vrTablePoses.Add(sample.vr_table_marker.ToPose());
            }

            var meanVrTable = AveragePoses(vrTablePoses);
            m_sessionMetadata.summary = new CalibrationSummaryMetadata
            {
                sample_count = m_sessionMetadata.samples.Count,
                mean_vr_table_marker = PoseMetadata.From(meanVrTable)
            };
            WriteSessionPoseOutput(
                m_outputFileName,
                meanVrTable,
                path => m_sessionMetadata.mean_vr_table_marker_output_path = path);
        }

        private void DeleteSessionOutput(string fileName)
        {
            var path = Path.Combine(m_sessionDirectory, fileName);
            if (File.Exists(path))
            {
                File.Delete(path);
                Debug.Log($"Deleted TableCalibration session output: {path}");
            }
        }

        private void WriteSessionPoseOutput(string fileName, TableCalibrationPose pose, Action<string> setPath)
        {
            var path = Path.Combine(m_sessionDirectory, fileName);
            var json = JsonUtility.ToJson(PoseMetadata.From(pose), true);
            var fileLength = WriteTextTransactionally(path, json);
            setPath?.Invoke(path);
            m_lastJsonSaveStatus = $"json saved: {fileName} {fileLength} bytes @ {DateTime.Now:HH:mm:ss}";
            Debug.Log($"TableCalibration JSON save complete: {path}, bytes={fileLength}");
        }

        private static long WriteTextTransactionally(
            string path,
            string contents)
        {
            var directory = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            var fileName = Path.GetFileName(path);
            var transactionId = Guid.NewGuid().ToString("N");
            var temporaryPath = Path.Combine(
                directory ?? string.Empty,
                $".{fileName}.{transactionId}.tmp");
            var backupPath = Path.Combine(
                directory ?? string.Empty,
                $".{fileName}.{transactionId}.bak");
            var hadDestination = File.Exists(path);
            var committed = false;
            try
            {
                File.WriteAllText(temporaryPath, contents);
                if (hadDestination)
                {
                    ReplaceExistingFile(
                        temporaryPath,
                        path,
                        backupPath);
                }
                else
                {
                    File.Move(temporaryPath, path);
                }

                committed = true;
                var fileLength = new FileInfo(path).Length;
                if (File.Exists(backupPath))
                {
                    File.Delete(backupPath);
                }

                return fileLength;
            }
            catch
            {
                try
                {
                    if (File.Exists(backupPath))
                    {
                        if (File.Exists(path))
                        {
                            File.Delete(path);
                        }

                        File.Move(backupPath, path);
                    }
                    else if (committed &&
                             !hadDestination &&
                             File.Exists(path))
                    {
                        File.Delete(path);
                    }
                }
                catch (Exception rollbackException)
                {
                    Debug.LogError(
                        $"TableCalibration output rollback failed: " +
                        $"{rollbackException.GetType().Name}: " +
                        $"{rollbackException.Message}");
                }

                throw;
            }
            finally
            {
                TryDeleteTransactionFile(temporaryPath);
            }
        }

        private static void ReplaceExistingFile(
            string temporaryPath,
            string path,
            string backupPath)
        {
            try
            {
                File.Replace(temporaryPath, path, backupPath);
            }
            catch (PlatformNotSupportedException)
            {
                File.Move(path, backupPath);
                File.Move(temporaryPath, path);
            }
        }

        private static void TryDeleteTransactionFile(string path)
        {
            try
            {
                if (File.Exists(path))
                {
                    File.Delete(path);
                }
            }
            catch (Exception exception)
            {
                Debug.LogError(
                    $"TableCalibration transaction cleanup failed: " +
                    $"{exception.GetType().Name}: {exception.Message}");
            }
        }

        private static TableCalibrationPose AveragePoses(List<TableCalibrationPose> poses)
        {
            if (poses == null || poses.Count == 0)
            {
                return new TableCalibrationPose(Vector3.zero, Quaternion.identity);
            }

            var position = Vector3.zero;
            var quaternionSum = Vector4.zero;
            var reference = poses[0].rotation;
            foreach (var pose in poses)
            {
                position += pose.position;
                var rotation = pose.rotation;
                if (Quaternion.Dot(reference, rotation) < 0f)
                {
                    rotation = new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w);
                }
                quaternionSum += new Vector4(rotation.x, rotation.y, rotation.z, rotation.w);
            }

            position /= poses.Count;
            quaternionSum /= poses.Count;
            var averagedRotation = TableCalibrationPose.NormalizeQuaternion(
                new Quaternion(quaternionSum.x, quaternionSum.y, quaternionSum.z, quaternionSum.w));
            return new TableCalibrationPose(position, averagedRotation);
        }

        [Serializable]
        private sealed class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public string dictionary;
            public int marker_id;
            public float marker_size_m;
            public string mean_vr_table_marker_output_path;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples;
        }

        [Serializable]
        private sealed class CalibrationSummaryMetadata
        {
            public int sample_count;
            public PoseMetadata mean_vr_table_marker;
        }

        [Serializable]
        private sealed class CalibrationSampleMetadata
        {
            public int sample_index;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public string camera_timestamp;
            public int marker_id;
            public float marker_size_m;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata camera_pose;
            public CameraMarkerPoseMetadata unity_camera_marker_pose;
            public SerializableVector3 unity_camera_marker_position;
            public SerializableQuaternion unity_camera_marker_rotation_xyzw;
            public PoseMetadata vr_table_marker;
            public float[] marker_corners;
            public float[] axis_points;
        }

        [Serializable]
        private sealed class CameraMarkerPoseMetadata
        {
            public float[] rvec;
            public float[] tvec;
        }

        [Serializable]
        private struct CameraMatrixMetadata
        {
            public float fx;
            public float fy;
            public float cx;
            public float cy;

            public static CameraMatrixMetadata From(TableCalibrationCameraMatrix value) => new()
            {
                fx = value.fx,
                fy = value.fy,
                cx = value.cx,
                cy = value.cy
            };
        }

        [Serializable]
        private struct PoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(TableCalibrationPose value) => From(value.position, value.rotation);

            public static PoseMetadata From(Vector3 position, Quaternion rotation) => new()
            {
                position = SerializableVector3.From(position),
                rotation_xyzw = SerializableQuaternion.From(rotation)
            };

            public TableCalibrationPose ToPose() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector2Int
        {
            public int x;
            public int y;

            public static SerializableVector2Int From(Vector2Int value) => new() { x = value.x, y = value.y };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new() { x = value.x, y = value.y, z = value.z };

            public Vector3 ToVector3() => new(x, y, z);
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };

            public Quaternion ToQuaternion() => new(x, y, z, w);
        }
    }

    internal readonly struct TableCalibrationSaveResult
    {
        public readonly bool saved;
        public readonly string sessionDirectory;
        public readonly int sampleCount;
        public readonly string status;

        public TableCalibrationSaveResult(
            bool saved,
            string sessionDirectory,
            int sampleCount,
            string status)
        {
            this.saved = saved;
            this.sessionDirectory = sessionDirectory;
            this.sampleCount = sampleCount;
            this.status = status;
        }
    }

    internal readonly struct TableCalibrationRemoveResult
    {
        public readonly bool removed;
        public readonly string sessionDirectory;
        public readonly int sampleCount;
        public readonly string status;

        public TableCalibrationRemoveResult(
            bool removed,
            string sessionDirectory,
            int sampleCount,
            string status)
        {
            this.removed = removed;
            this.sessionDirectory = sessionDirectory;
            this.sampleCount = sampleCount;
            this.status = status;
        }
    }
}
