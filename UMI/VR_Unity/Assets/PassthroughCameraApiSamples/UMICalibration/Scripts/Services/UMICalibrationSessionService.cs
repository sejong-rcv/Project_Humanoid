// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration
{
    internal sealed class UMICalibrationSessionService
    {
        private readonly string m_sessionId;
        private readonly ArucoDictionary m_arucoDictionary;
        private readonly int m_markerId;
        private readonly float m_markerSizeMeters;

        private TargetState m_leftState;
        private TargetState m_rightState;

        public string SessionDirectory { get; }

        public UMICalibrationSessionService(
            string sessionId,
            string persistentDataPath,
            string captureDirectoryName,
            ArucoDictionary arucoDictionary,
            int markerId,
            float markerSizeMeters,
            UMICalibrationManager.TargetController initialTarget)
        {
            m_sessionId = sessionId;
            m_arucoDictionary = arucoDictionary;
            m_markerId = markerId;
            m_markerSizeMeters = markerSizeMeters;
            SessionDirectory = Path.Combine(persistentDataPath, captureDirectoryName);
            Directory.CreateDirectory(SessionDirectory);
            GetOrCreateState(initialTarget);
        }

        public int NextCaptureIndex(UMICalibrationManager.TargetController targetController)
        {
            var state = GetOrCreateState(targetController);
            return state.nextCaptureIndex++;
        }

        public int SampleCount(UMICalibrationManager.TargetController targetController)
        {
            return GetOrCreateState(targetController).output.samples.Count;
        }

        public void SelectTarget(UMICalibrationManager.TargetController targetController)
        {
            GetOrCreateState(targetController);
        }

        public void AppendSample(
            UMICalibrationManager.TargetController targetController,
            int captureIndex,
            string cameraLabel,
            UMICalibrationPose controllerPose,
            UMICalibrationMarkerObservation observation,
            string cameraTimestamp)
        {
            var state = GetOrCreateState(targetController);
            var controllerMarker = UMICalibrationPose.Compose(
                UMICalibrationPose.Inverse(controllerPose),
                observation.worldMarker);
            var worldDelta = observation.worldMarker.position - controllerPose.position;
            var sample = new CalibrationSampleMetadata
            {
                capture_index = captureIndex,
                capture_id = $"{m_sessionId}_{captureIndex:D3}_{cameraLabel}",
                camera = cameraLabel,
                target_controller = TargetControllerName(targetController),
                marker_id = m_markerId,
                marker_center_px = MarkerCenterPx(observation.markerCorners),
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = cameraTimestamp,
                resolution = SerializableVector2Int.From(observation.resolution),
                camera_matrix = CameraMatrixMetadata.From(observation.cameraMatrix),
                world_controller = PoseMetadata.From(controllerPose),
                world_marker = PoseMetadata.From(observation.worldMarker),
                world_marker_minus_controller_m = SerializableVector3.From(worldDelta),
                world_distance_m = worldDelta.magnitude,
                camera_marker = PoseMetadata.From(observation.cameraMarker),
                controller_marker = PoseMetadata.From(controllerMarker),
                marker_controller = PoseMetadata.From(UMICalibrationPose.Inverse(controllerMarker)),
                corners_px = CopyFloatArray(observation.markerCorners)
            };

            state.output.samples.Add(sample);
            if (cameraLabel == "left")
            {
                state.leftCameraCount++;
            }
            else
            {
                state.rightCameraCount++;
            }
        }

        public void WriteOutput(UMICalibrationManager.TargetController targetController)
        {
            var state = GetOrCreateState(targetController);
            UpdateSummary(state);
            File.WriteAllText(OutputPath(targetController), JsonUtility.ToJson(state.output, true));
        }

        public string OutputPath(UMICalibrationManager.TargetController targetController)
        {
            return Path.Combine(
                SessionDirectory,
                $"controller_marker_calibration_{TargetControllerName(targetController)}.json");
        }

        public static string TargetControllerName(UMICalibrationManager.TargetController targetController)
        {
            return targetController == UMICalibrationManager.TargetController.Left
                ? "left_controller"
                : "right_controller";
        }

        private TargetState GetOrCreateState(UMICalibrationManager.TargetController targetController)
        {
            if (targetController == UMICalibrationManager.TargetController.Left)
            {
                return m_leftState ??= CreateState(targetController);
            }

            return m_rightState ??= CreateState(targetController);
        }

        private TargetState CreateState(UMICalibrationManager.TargetController targetController)
        {
            var output = new UMICalibrationOutput
            {
                session_id = m_sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                target_controller = TargetControllerName(targetController),
                cameras = new[] { "left", "right" },
                dictionary = m_arucoDictionary.ToString(),
                marker_id = m_markerId,
                marker_size_m = m_markerSizeMeters,
                output_path = OutputPath(targetController),
                sample_count = 0,
                per_camera_counts = new CameraCounts(),
                summary = new CalibrationSummaryMetadata { sample_count = 0 },
                notes = new[]
                {
                    "controller_marker means T_controller_marker = inverse(T_world_controller) * T_world_marker.",
                    "world_controller and world_marker are in the Quest/Unity world coordinate frame.",
                    "This scene performs online ArUco detection and normally saves only this calibration JSON.",
                    "Both left and right camera detections are combined for the selected target controller.",
                    "Button mapping: left-controller Y saves right_controller calibration; right-controller B saves left_controller calibration.",
                    "Distortion coefficients are assumed to be zero."
                }
            };
            return new TargetState(output);
        }

        private static void UpdateSummary(TargetState state)
        {
            state.output.sample_count = state.output.samples.Count;
            state.output.per_camera_counts = new CameraCounts
            {
                left = state.leftCameraCount,
                right = state.rightCameraCount
            };
            state.output.summary = CalibrationSummaryMetadata.From(state.output.samples);
        }

        private static SerializableVector2 MarkerCenterPx(float[] corners)
        {
            return new SerializableVector2
            {
                x = (corners[0] + corners[2] + corners[4] + corners[6]) * 0.25f,
                y = (corners[1] + corners[3] + corners[5] + corners[7]) * 0.25f
            };
        }

        private static float[] CopyFloatArray(float[] source)
        {
            var copy = new float[source.Length];
            Array.Copy(source, copy, source.Length);
            return copy;
        }

        private sealed class TargetState
        {
            public readonly UMICalibrationOutput output;
            public int leftCameraCount;
            public int rightCameraCount;
            public int nextCaptureIndex = 1;

            public TargetState(UMICalibrationOutput output)
            {
                this.output = output;
            }
        }

        [Serializable]
        private class UMICalibrationOutput
        {
            public string session_id;
            public string started_utc;
            public string target_controller;
            public string[] cameras;
            public string dictionary;
            public int marker_id;
            public float marker_size_m;
            public string output_path;
            public int sample_count;
            public CameraCounts per_camera_counts;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples = new();
            public string[] notes;
        }

        [Serializable]
        private struct CameraCounts
        {
            public int left;
            public int right;
        }

        [Serializable]
        private class CalibrationSummaryMetadata
        {
            public int sample_count;
            public PoseMetadata mean_controller_marker;
            public SerializableVector3 std_position_m;
            public float rms_position_error_m;
            public float max_position_error_m;
            public float rms_rotation_error_deg;
            public float max_rotation_error_deg;

            public static CalibrationSummaryMetadata From(List<CalibrationSampleMetadata> samples)
            {
                var summary = new CalibrationSummaryMetadata { sample_count = samples.Count };
                if (samples.Count == 0)
                {
                    return summary;
                }

                var meanPosition = Vector3.zero;
                var rotations = new List<Quaternion>();
                foreach (var sample in samples)
                {
                    var pose = sample.controller_marker.ToPoseValue();
                    meanPosition += pose.position;
                    rotations.Add(pose.rotation);
                }

                meanPosition /= samples.Count;
                var meanRotation = AverageQuaternions(rotations);
                summary.mean_controller_marker = PoseMetadata.From(new UMICalibrationPose(meanPosition, meanRotation));

                var variance = Vector3.zero;
                var squaredPositionError = 0f;
                var maxPositionError = 0f;
                var squaredRotationError = 0f;
                var maxRotationError = 0f;
                foreach (var sample in samples)
                {
                    var pose = sample.controller_marker.ToPoseValue();
                    var delta = pose.position - meanPosition;
                    variance += new Vector3(delta.x * delta.x, delta.y * delta.y, delta.z * delta.z);
                    var positionError = delta.magnitude;
                    squaredPositionError += positionError * positionError;
                    maxPositionError = Mathf.Max(maxPositionError, positionError);
                    var rotationError = Quaternion.Angle(pose.rotation, meanRotation);
                    squaredRotationError += rotationError * rotationError;
                    maxRotationError = Mathf.Max(maxRotationError, rotationError);
                }

                variance /= samples.Count;
                summary.std_position_m = SerializableVector3.From(
                    new Vector3(Mathf.Sqrt(variance.x), Mathf.Sqrt(variance.y), Mathf.Sqrt(variance.z)));
                summary.rms_position_error_m = Mathf.Sqrt(squaredPositionError / samples.Count);
                summary.max_position_error_m = maxPositionError;
                summary.rms_rotation_error_deg = Mathf.Sqrt(squaredRotationError / samples.Count);
                summary.max_rotation_error_deg = maxRotationError;
                return summary;
            }

            private static Quaternion AverageQuaternions(List<Quaternion> rotations)
            {
                var reference = rotations[0];
                var sum = new Vector4(reference.x, reference.y, reference.z, reference.w);
                for (var i = 1; i < rotations.Count; i++)
                {
                    var current = rotations[i];
                    if (Quaternion.Dot(reference, current) < 0f)
                    {
                        current = new Quaternion(-current.x, -current.y, -current.z, -current.w);
                    }
                    sum += new Vector4(current.x, current.y, current.z, current.w);
                }

                var length = Mathf.Sqrt(Vector4.Dot(sum, sum));
                if (length < 1e-6f)
                {
                    return Quaternion.identity;
                }

                return UMICalibrationPose.NormalizeQuaternion(
                    new Quaternion(sum.x / length, sum.y / length, sum.z / length, sum.w / length));
            }
        }

        [Serializable]
        private class CalibrationSampleMetadata
        {
            public int capture_index;
            public string capture_id;
            public string camera;
            public string target_controller;
            public int marker_id;
            public SerializableVector2 marker_center_px;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public string camera_timestamp;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata world_controller;
            public PoseMetadata world_marker;
            public SerializableVector3 world_marker_minus_controller_m;
            public float world_distance_m;
            public PoseMetadata camera_marker;
            public PoseMetadata controller_marker;
            public PoseMetadata marker_controller;
            public float[] corners_px;
        }

        [Serializable]
        private struct CameraMatrixMetadata
        {
            public float fx;
            public float fy;
            public float cx;
            public float cy;

            public static CameraMatrixMetadata From(UMICalibrationCameraMatrix value) => new()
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
            public bool valid;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(UMICalibrationPose value) => new()
            {
                valid = true,
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

            public UMICalibrationPose ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector2
        {
            public float x;
            public float y;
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

            public static SerializableQuaternion From(Quaternion value)
            {
                value = UMICalibrationPose.NormalizeQuaternion(value);
                return new SerializableQuaternion
                {
                    x = value.x,
                    y = value.y,
                    z = value.z,
                    w = value.w
                };
            }

            public Quaternion ToQuaternion()
            {
                return UMICalibrationPose.NormalizeQuaternion(new Quaternion(x, y, z, w));
            }
        }
    }
}
