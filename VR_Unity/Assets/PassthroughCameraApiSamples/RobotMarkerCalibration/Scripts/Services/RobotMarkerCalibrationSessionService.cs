// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    internal sealed class RobotMarkerCalibrationSessionService
    {
        private readonly string m_outputFileName;
        private readonly SessionMetadata m_metadata;
        private int m_nextSampleIndex;
        private bool m_hasRobotBaseToRobotMarker;
        private RobotMarkerCalibrationPose m_robotBaseToRobotMarker =
            new(Vector3.zero, Quaternion.identity);
        private RobotMarkerCalibrationPose m_meanTableMarkerToRobotMarker =
            new(Vector3.zero, Quaternion.identity);
        private string m_lastJsonSaveStatus;

        public string SessionDirectory { get; }
        public int SampleCount => m_metadata.samples.Count;
        public bool HasMeanTableMarkerToRobotMarker => m_metadata.samples.Count > 0;
        public RobotMarkerCalibrationPose MeanTableMarkerToRobotMarker => m_meanTableMarkerToRobotMarker;
        public string LastJsonSaveStatusSuffix =>
            string.IsNullOrEmpty(m_lastJsonSaveStatus) ? string.Empty : $"\n{m_lastJsonSaveStatus}";

        public RobotMarkerCalibrationSessionService(
            string persistentDataPath,
            string captureDirectoryName,
            string outputFileName,
            ArucoDictionary dictionary,
            int robotMarkerId,
            float robotMarkerSizeMeters,
            int tableMarkerId,
            float tableMarkerSizeMeters)
        {
            var sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            SessionDirectory = Path.Combine(persistentDataPath, captureDirectoryName, sessionId);
            Directory.CreateDirectory(SessionDirectory);
            m_outputFileName = outputFileName;
            m_metadata = new SessionMetadata
            {
                session_id = sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                dictionary = dictionary.ToString(),
                robot_marker_id = robotMarkerId,
                robot_marker_size_m = robotMarkerSizeMeters,
                table_marker_id = tableMarkerId,
                table_marker_size_m = tableMarkerSizeMeters,
                table_marker_to_robot_marker_output_path = Path.Combine(SessionDirectory, m_outputFileName),
                samples = new List<CalibrationSampleMetadata>()
            };
            Debug.Log($"Robot marker calibration output will be saved to: {SessionDirectory}");
        }

        public void ApplyKinematicsResult(RobotMarkerCalibrationKinematicsResult result)
        {
            m_metadata.robot_base_to_robot_marker_path = result.outputPath;
            if (result.succeeded)
            {
                m_robotBaseToRobotMarker = result.robotBaseToDetectedMarker;
                m_hasRobotBaseToRobotMarker = true;
                m_metadata.robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker);
                m_metadata.robot_base_to_robot_marker_source = result.source;
            }

            m_lastJsonSaveStatus = result.jsonSaveStatus;
        }

        public RobotMarkerCalibrationSaveResult SaveCurrentSample(
            RobotMarkerCalibrationMarkerObservation robotMarker,
            RobotMarkerCalibrationMarkerObservation tableMarker,
            RobotMarkerCalibrationPose tableMarkerToRobotMarker,
            bool hasRobotBaseEstimate,
            RobotMarkerCalibrationPose vrRobotBase)
        {
            if (robotMarker == null || tableMarker == null)
            {
                return new RobotMarkerCalibrationSaveResult(
                    false,
                    -1,
                    false,
                    new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity),
                    SessionDirectory,
                    m_metadata.samples.Count,
                    "Need both markers to save");
            }

            var previousNextSampleIndex = m_nextSampleIndex;
            var previousMean = m_meanTableMarkerToRobotMarker;
            var previousSummary = m_metadata.summary;
            var previousRelation = m_metadata.table_marker_to_robot_marker;
            var previousOutputPath =
                m_metadata.table_marker_to_robot_marker_output_path;
            var previousJsonSaveStatus = m_lastJsonSaveStatus;
            var sample = new CalibrationSampleMetadata
            {
                sample_index = m_nextSampleIndex++,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = tableMarker.cameraTimestamp,
                robot_marker_id = m_metadata.robot_marker_id,
                robot_marker_size_m = m_metadata.robot_marker_size_m,
                table_marker_id = m_metadata.table_marker_id,
                table_marker_size_m = m_metadata.table_marker_size_m,
                resolution = SerializableVector2Int.From(tableMarker.resolution),
                camera_matrix = CameraMatrixMetadata.From(tableMarker.cameraMatrix),
                camera_pose = PoseMetadata.From(tableMarker.cameraPosition, tableMarker.cameraRotation),
                unity_camera_robot_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = robotMarker.cameraMarkerRvec,
                    tvec = robotMarker.cameraMarkerTvec
                },
                unity_camera_table_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = tableMarker.cameraMarkerRvec,
                    tvec = tableMarker.cameraMarkerTvec
                },
                vr_robot_marker = PoseMetadata.From(robotMarker.vrMarker),
                vr_table_marker = PoseMetadata.From(tableMarker.vrMarker),
                vr_robot_base = PoseMetadata.From(vrRobotBase),
                table_marker_to_robot_marker = PoseMetadata.From(tableMarkerToRobotMarker),
                robot_marker_corners = robotMarker.markerCorners,
                robot_axis_points = robotMarker.axisPoints,
                table_marker_corners = tableMarker.markerCorners,
                table_axis_points = tableMarker.axisPoints
            };
            m_metadata.samples.Add(sample);
            try
            {
                UpdateSummaryAndOutput();
            }
            catch (Exception exception)
            {
                m_metadata.samples.RemoveAt(m_metadata.samples.Count - 1);
                RestoreState(
                    previousNextSampleIndex,
                    previousMean,
                    previousSummary,
                    previousRelation,
                    previousOutputPath,
                    previousJsonSaveStatus);
                var failureStatus =
                    $"Save failed: {exception.GetType().Name}";
                Debug.LogError(
                    $"RobotMarkerCalibration {failureStatus}: {exception}");
                return new RobotMarkerCalibrationSaveResult(
                    false,
                    -1,
                    false,
                    new RobotMarkerCalibrationPose(
                        Vector3.zero,
                        Quaternion.identity),
                    SessionDirectory,
                    m_metadata.samples.Count,
                    failureStatus);
            }

            var status = $"Saved sample {sample.sample_index:D3}\nSamples: {m_metadata.samples.Count}{LastJsonSaveStatusSuffix}";
            Debug.Log($"Saved RobotMarkerCalibration sample #{sample.sample_index:D3}: {SessionDirectory}");
            return new RobotMarkerCalibrationSaveResult(
                true,
                sample.sample_index,
                hasRobotBaseEstimate,
                vrRobotBase,
                SessionDirectory,
                m_metadata.samples.Count,
                status);
        }

        public RobotMarkerCalibrationRemoveResult RemoveRecentSample()
        {
            if (m_metadata.samples.Count == 0)
            {
                return new RobotMarkerCalibrationRemoveResult(
                    false,
                    -1,
                    SessionDirectory,
                    0,
                    "No sample to remove");
            }

            var previousNextSampleIndex = m_nextSampleIndex;
            var previousMean = m_meanTableMarkerToRobotMarker;
            var previousSummary = m_metadata.summary;
            var previousRelation = m_metadata.table_marker_to_robot_marker;
            var previousOutputPath =
                m_metadata.table_marker_to_robot_marker_output_path;
            var previousJsonSaveStatus = m_lastJsonSaveStatus;
            var removed = m_metadata.samples[m_metadata.samples.Count - 1];
            m_metadata.samples.RemoveAt(m_metadata.samples.Count - 1);
            m_nextSampleIndex = m_metadata.samples.Count == 0
                ? 0
                : m_metadata.samples[m_metadata.samples.Count - 1].sample_index + 1;
            try
            {
                UpdateSummaryAndOutput();
            }
            catch (Exception exception)
            {
                m_metadata.samples.Add(removed);
                RestoreState(
                    previousNextSampleIndex,
                    previousMean,
                    previousSummary,
                    previousRelation,
                    previousOutputPath,
                    previousJsonSaveStatus);
                var failureStatus =
                    $"Remove failed: {exception.GetType().Name}";
                Debug.LogError(
                    $"RobotMarkerCalibration {failureStatus}: {exception}");
                return new RobotMarkerCalibrationRemoveResult(
                    false,
                    -1,
                    SessionDirectory,
                    m_metadata.samples.Count,
                    failureStatus);
            }

            Debug.Log($"Removed RobotMarkerCalibration sample #{removed.sample_index:D3}: {SessionDirectory}");
            return new RobotMarkerCalibrationRemoveResult(
                true,
                removed.sample_index,
                SessionDirectory,
                m_metadata.samples.Count,
                $"Removed sample {removed.sample_index:D3}\nSamples: {m_metadata.samples.Count}");
        }

        private void RestoreState(
            int nextSampleIndex,
            RobotMarkerCalibrationPose mean,
            CalibrationSummaryMetadata summary,
            PoseMetadata relation,
            string outputPath,
            string jsonSaveStatus)
        {
            m_nextSampleIndex = nextSampleIndex;
            m_meanTableMarkerToRobotMarker = mean;
            m_metadata.summary = summary;
            m_metadata.table_marker_to_robot_marker = relation;
            m_metadata.table_marker_to_robot_marker_output_path = outputPath;
            m_lastJsonSaveStatus = jsonSaveStatus;
        }

        private void UpdateSummaryAndOutput()
        {
            if (m_metadata.samples.Count == 0)
            {
                m_meanTableMarkerToRobotMarker =
                    new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity);
                m_metadata.summary = new CalibrationSummaryMetadata
                {
                    sample_count = 0,
                    has_robot_base_to_robot_marker = m_hasRobotBaseToRobotMarker,
                    robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker)
                };
                m_metadata.table_marker_to_robot_marker = PoseMetadata.From(m_meanTableMarkerToRobotMarker);
                m_metadata.table_marker_to_robot_marker_output_path = string.Empty;
                DeleteSessionOutput();
                return;
            }

            var tableToRobotPoses = new List<RobotMarkerCalibrationPose>();
            foreach (var sample in m_metadata.samples)
            {
                tableToRobotPoses.Add(sample.table_marker_to_robot_marker.ToPose());
            }

            m_meanTableMarkerToRobotMarker = AveragePoses(tableToRobotPoses);
            m_metadata.summary = new CalibrationSummaryMetadata
            {
                sample_count = m_metadata.samples.Count,
                has_robot_base_to_robot_marker = m_hasRobotBaseToRobotMarker,
                robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker),
                table_marker_to_robot_marker = PoseMetadata.From(m_meanTableMarkerToRobotMarker)
            };
            m_metadata.table_marker_to_robot_marker = PoseMetadata.From(m_meanTableMarkerToRobotMarker);
            WriteTableMarkerToRobotMarkerOutput();
        }

        private void WriteTableMarkerToRobotMarkerOutput()
        {
            // The session relation output remains T_TableMarker_RobotMarker.json.
            var path = Path.Combine(SessionDirectory, m_outputFileName);
            var directory = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            var json = JsonUtility.ToJson(PoseMetadata.From(m_meanTableMarkerToRobotMarker), true);
            var fileLength = WriteTextTransactionally(path, json);
            RecordJsonSaveComplete(path, fileLength);
            m_metadata.table_marker_to_robot_marker_output_path = path;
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
                        $"RobotMarkerCalibration output rollback failed: " +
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
                    $"RobotMarkerCalibration transaction cleanup failed: " +
                    $"{exception.GetType().Name}: {exception.Message}");
            }
        }

        private void RecordJsonSaveComplete(
            string path,
            long fileLength)
        {
            m_lastJsonSaveStatus =
                $"json saved: {Path.GetFileName(path)} {fileLength} bytes @ {DateTime.Now:HH:mm:ss}";
            Debug.Log($"RobotMarkerCalibration JSON save complete: {path}, bytes={fileLength}");
        }

        private void DeleteSessionOutput()
        {
            var path = Path.Combine(SessionDirectory, m_outputFileName);
            if (File.Exists(path))
            {
                File.Delete(path);
                Debug.Log($"Deleted RobotMarkerCalibration session output: {path}");
            }
        }

        private static RobotMarkerCalibrationPose AveragePoses(List<RobotMarkerCalibrationPose> poses)
        {
            if (poses == null || poses.Count == 0)
            {
                return new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity);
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
            var averagedRotation = NormalizeQuaternion(
                new Quaternion(quaternionSum.x, quaternionSum.y, quaternionSum.z, quaternionSum.w));
            return new RobotMarkerCalibrationPose(position, averagedRotation);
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

        [Serializable]
        private class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public string dictionary;
            public int robot_marker_id;
            public float robot_marker_size_m;
            public int table_marker_id;
            public float table_marker_size_m;
            public string robot_base_to_robot_marker_path;
            public string robot_base_to_robot_marker_source;
            public PoseMetadata robot_base_to_robot_marker;
            public string table_marker_to_robot_marker_output_path;
            public PoseMetadata table_marker_to_robot_marker;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples;
        }

        [Serializable]
        private class CalibrationSummaryMetadata
        {
            public int sample_count;
            public bool has_robot_base_to_robot_marker;
            public PoseMetadata robot_base_to_robot_marker;
            public PoseMetadata table_marker_to_robot_marker;
        }

        [Serializable]
        private class CalibrationSampleMetadata
        {
            public int sample_index;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public string camera_timestamp;
            public int robot_marker_id;
            public float robot_marker_size_m;
            public int table_marker_id;
            public float table_marker_size_m;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata camera_pose;
            public CameraMarkerPoseMetadata unity_camera_robot_marker_pose;
            public CameraMarkerPoseMetadata unity_camera_table_marker_pose;
            public PoseMetadata vr_robot_marker;
            public PoseMetadata vr_table_marker;
            public PoseMetadata vr_robot_base;
            public PoseMetadata table_marker_to_robot_marker;
            public float[] robot_marker_corners;
            public float[] robot_axis_points;
            public float[] table_marker_corners;
            public float[] table_axis_points;
        }

        [Serializable]
        private class CameraMarkerPoseMetadata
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

            public static CameraMatrixMetadata From(RobotMarkerCalibrationCameraMatrix value) => new()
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

            public static PoseMetadata From(RobotMarkerCalibrationPose value) =>
                From(value.position, value.rotation);

            public static PoseMetadata From(Vector3 position, Quaternion rotation) => new()
            {
                position = SerializableVector3.From(position),
                rotation_xyzw = SerializableQuaternion.From(rotation)
            };

            public RobotMarkerCalibrationPose ToPose() =>
                new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector2Int
        {
            public int x;
            public int y;

            public static SerializableVector2Int From(Vector2Int value) => new()
            {
                x = value.x,
                y = value.y
            };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z
            };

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

    internal readonly struct RobotMarkerCalibrationSaveResult
    {
        public readonly bool saved;
        public readonly int sampleIndex;
        public readonly bool hasRobotBaseEstimate;
        public readonly RobotMarkerCalibrationPose robotBaseEstimate;
        public readonly string sessionDirectory;
        public readonly int sampleCount;
        public readonly string status;

        public RobotMarkerCalibrationSaveResult(
            bool saved,
            int sampleIndex,
            bool hasRobotBaseEstimate,
            RobotMarkerCalibrationPose robotBaseEstimate,
            string sessionDirectory,
            int sampleCount,
            string status)
        {
            this.saved = saved;
            this.sampleIndex = sampleIndex;
            this.hasRobotBaseEstimate = hasRobotBaseEstimate;
            this.robotBaseEstimate = robotBaseEstimate;
            this.sessionDirectory = sessionDirectory;
            this.sampleCount = sampleCount;
            this.status = status;
        }
    }

    internal readonly struct RobotMarkerCalibrationRemoveResult
    {
        public readonly bool removed;
        public readonly int removedSampleIndex;
        public readonly string sessionDirectory;
        public readonly int sampleCount;
        public readonly string status;

        public RobotMarkerCalibrationRemoveResult(
            bool removed,
            int removedSampleIndex,
            string sessionDirectory,
            int sampleCount,
            string status)
        {
            this.removed = removed;
            this.removedSampleIndex = removedSampleIndex;
            this.sessionDirectory = sessionDirectory;
            this.sampleCount = sampleCount;
            this.status = status;
        }
    }
}
