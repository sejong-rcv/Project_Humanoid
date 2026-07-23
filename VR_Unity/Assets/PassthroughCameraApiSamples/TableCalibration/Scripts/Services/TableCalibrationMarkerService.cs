// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Globalization;
using Meta.XR;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using Stopwatch = System.Diagnostics.Stopwatch;

namespace PassthroughCameraSamples.TableCalibration
{
    internal sealed class TableCalibrationMarkerService
    {
        private readonly ArucoDictionary m_dictionary;
        private readonly int m_markerId;
        private readonly float m_markerSizeMeters;
        private readonly float m_axisLengthMeters;
        private readonly float m_performanceLogIntervalSeconds;
        private readonly float[] m_markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
        private readonly float[] m_axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
        private readonly float[] m_markerPose = new float[ArucoNative.PoseFloatsPerMarker];
        private string m_lastNativeDiagnostic;
        private float m_nextPerformanceLogTime;
        private Color32[] m_normalPixels;
        private Color32[] m_savePixels;

        public ArucoDictionary Dictionary => m_dictionary;

        public TableCalibrationMarkerService(
            ArucoDictionary dictionary,
            int markerId,
            float markerSizeMeters,
            float axisLengthMeters,
            float performanceLogIntervalSeconds)
        {
            m_dictionary = dictionary;
            m_markerId = markerId;
            m_markerSizeMeters = markerSizeMeters;
            m_axisLengthMeters = axisLengthMeters;
            m_performanceLogIntervalSeconds = performanceLogIntervalSeconds;
        }

        public bool TryCapture(
            PassthroughCameraAccess camera,
            bool forSave,
            out TableCalibrationDetectionInput input,
            out string error)
        {
            var frameStartedAt = Time.realtimeSinceStartupAsDouble;
            var resolution = camera.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var timestampBefore = camera.Timestamp;
            var colors = camera.GetColors();
            var readbackFinishedAt = Time.realtimeSinceStartupAsDouble;
            var pixels = forSave
                ? CopyPixels(colors, pixelCount, ref m_savePixels)
                : CopyPixels(colors, pixelCount, ref m_normalPixels);
            var copyFinishedAt = Time.realtimeSinceStartupAsDouble;
            var timestampAfter = camera.Timestamp;
            if (!ArucoDetectionCapture.IsTimestampStable(timestampBefore, timestampAfter))
            {
                input = default;
                error = "Camera timestamp changed during pixel capture";
                return false;
            }

            var cameraPose = camera.GetCameraPose();
            input = new TableCalibrationDetectionInput(
                pixels,
                resolution,
                CameraMatrixFromIntrinsics(camera, resolution),
                timestampAfter.ToString("O", CultureInfo.InvariantCulture),
                new TableCalibrationPose(cameraPose.position, cameraPose.rotation),
                readbackFinishedAt - frameStartedAt,
                copyFinishedAt - readbackFinishedAt);
            error = null;
            return true;
        }

        public TableCalibrationDetectionResult Detect(TableCalibrationDetectionInput input)
        {
            var detectionStartedAt = Stopwatch.GetTimestamp();
            var succeeded = ArucoNative.TryDetectMarkerPose(
                input.pixels,
                input.resolution.x,
                input.resolution.y,
                m_dictionary,
                m_markerId,
                m_markerSizeMeters,
                input.cameraMatrix.fx,
                input.cameraMatrix.fy,
                input.cameraMatrix.cx,
                input.cameraMatrix.cy,
                m_axisLengthMeters,
                m_markerCorners,
                m_axisPoints,
                m_markerPose);
            var opencvSeconds =
                (Stopwatch.GetTimestamp() - detectionStartedAt) / (double)Stopwatch.Frequency;
            var observation = succeeded ? CreateObservation(input) : null;

            return new TableCalibrationDetectionResult(
                succeeded,
                observation,
                input.resolution,
                input.resolution,
                input.pixels.Length,
                input.readbackSeconds,
                input.copySeconds,
                0.0,
                opencvSeconds,
                0.0,
                input.readbackSeconds + input.copySeconds + opencvSeconds);
        }

        public string BuildFailureStatus(int sampleCount)
        {
            if (!string.IsNullOrEmpty(ArucoNative.LastErrorMessage))
            {
                return $"OpenCV error\n{ArucoNative.LastErrorMessage}\nSamples: {sampleCount}";
            }

            return $"Table marker {m_markerId} not found\n{m_dictionary}\nSamples: {sampleCount}";
        }

        public void LogDetectionPerformance(TableCalibrationDetectionResult result)
        {
            if (Time.unscaledTime < m_nextPerformanceLogTime)
            {
                return;
            }

            m_nextPerformanceLogTime = Time.unscaledTime + Mathf.Max(0.1f, m_performanceLogIntervalSeconds);
            Debug.Log(
                $"TableCalibration performance: success={result.succeeded} " +
                $"source={result.sourceResolution.x}x{result.sourceResolution.y} " +
                $"detection={result.detectionResolution.x}x{result.detectionResolution.y} " +
                $"readbackMs={Milliseconds(result.readbackSeconds)} copyMs={Milliseconds(result.copySeconds)} " +
                $"downsampleMs={Milliseconds(result.downsampleSeconds)} opencvMs={Milliseconds(result.opencvSeconds)} " +
                $"postMs={Milliseconds(result.postSeconds)} totalMs={Milliseconds(result.totalSeconds)}");
        }

        public void LogDetectionDiagnostic(
            PassthroughCameraAccess camera,
            TableCalibrationDetectionResult result)
        {
            var nativeDiagnostic = ArucoNative.GetLastDiagnostic();
            if (m_lastNativeDiagnostic == nativeDiagnostic)
            {
                return;
            }

            Debug.Log(
                $"TableCalibration OpenCV diagnostic: success={result.succeeded} " +
                $"camera={camera.CameraPosition} " +
                $"resolution={result.detectionResolution.x}x{result.detectionResolution.y} " +
                $"pixels={result.pixelCount} updatedThisFrame={camera.IsUpdatedThisFrame} " +
                $"timestamp={camera.Timestamp.ToString("O", CultureInfo.InvariantCulture)} " +
                $"native='{nativeDiagnostic}'");
            m_lastNativeDiagnostic = nativeDiagnostic;
        }

        private TableCalibrationMarkerObservation CreateObservation(
            TableCalibrationDetectionInput input)
        {
            var cameraMarkerPosition = new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]);
            var cameraMarkerRotation = RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]);
            var cameraMarker = new TableCalibrationPose(cameraMarkerPosition, cameraMarkerRotation);
            return new TableCalibrationMarkerObservation
            {
                resolution = input.resolution,
                cameraMatrix = input.cameraMatrix,
                cameraTimestamp = input.cameraTimestamp,
                cameraPosition = input.worldCamera.position,
                cameraRotation = input.worldCamera.rotation,
                markerCorners = CopyFloatArray(m_markerCorners),
                axisPoints = CopyFloatArray(m_axisPoints),
                cameraMarkerRvec = new[] { m_markerPose[0], m_markerPose[1], m_markerPose[2] },
                cameraMarkerTvec = new[] { m_markerPose[3], m_markerPose[4], m_markerPose[5] },
                unityCameraMarkerPosition = cameraMarkerPosition,
                unityCameraMarkerRotation = cameraMarkerRotation,
                vrTableMarker = TableCalibrationPose.Compose(input.worldCamera, cameraMarker)
            };
        }

        private static Color32[] CopyPixels(
            NativeArray<Color32> source,
            int pixelCount,
            ref Color32[] destination)
        {
            if (destination == null || destination.Length != pixelCount)
            {
                destination = new Color32[pixelCount];
            }

            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var index = 0; index < copyCount; index++)
            {
                destination[index] = source[index];
            }

            return destination;
        }

        private static TableCalibrationCameraMatrix CameraMatrixFromIntrinsics(
            PassthroughCameraAccess camera,
            Vector2Int resolution)
        {
            var intrinsics = camera.Intrinsics;
            var width = Mathf.Max(1f, resolution.x);
            var height = Mathf.Max(1f, resolution.y);
            var sensorWidth = Mathf.Max(1f, intrinsics.SensorResolution.x);
            var sensorHeight = Mathf.Max(1f, intrinsics.SensorResolution.y);
            var scaleX = width / sensorWidth;
            var scaleY = height / sensorHeight;
            var cropScale = Mathf.Max(scaleX, scaleY);
            var scaledSensorWidth = sensorWidth * cropScale;
            var scaledSensorHeight = sensorHeight * cropScale;
            var cropX = (scaledSensorWidth - width) * 0.5f;
            var cropY = (scaledSensorHeight - height) * 0.5f;
            return new TableCalibrationCameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                intrinsics.PrincipalPoint.y * cropScale - cropY);
        }

        private static float[] CopyFloatArray(float[] values)
        {
            var copy = new float[values.Length];
            Array.Copy(values, copy, values.Length);
            return copy;
        }

        private static Quaternion RotationFromRvec(float rx, float ry, float rz)
        {
            var rotationVector = new Vector3(rx, ry, rz);
            var angle = rotationVector.magnitude;
            if (angle < 1e-6f)
            {
                return Quaternion.identity;
            }

            return Quaternion.AngleAxis(angle * Mathf.Rad2Deg, rotationVector / angle);
        }

        private static string Milliseconds(double seconds)
        {
            return (seconds * 1000.0).ToString("F2", CultureInfo.InvariantCulture);
        }
    }

    internal readonly struct TableCalibrationDetectionInput
    {
        public readonly Color32[] pixels;
        public readonly Vector2Int resolution;
        public readonly TableCalibrationCameraMatrix cameraMatrix;
        public readonly string cameraTimestamp;
        public readonly TableCalibrationPose worldCamera;
        public readonly double readbackSeconds;
        public readonly double copySeconds;

        public TableCalibrationDetectionInput(
            Color32[] pixels,
            Vector2Int resolution,
            TableCalibrationCameraMatrix cameraMatrix,
            string cameraTimestamp,
            TableCalibrationPose worldCamera,
            double readbackSeconds,
            double copySeconds)
        {
            this.pixels = pixels;
            this.resolution = resolution;
            this.cameraMatrix = cameraMatrix;
            this.cameraTimestamp = cameraTimestamp;
            this.worldCamera = worldCamera;
            this.readbackSeconds = readbackSeconds;
            this.copySeconds = copySeconds;
        }
    }

    internal readonly struct TableCalibrationDetectionResult
    {
        public readonly bool succeeded;
        public readonly TableCalibrationMarkerObservation observation;
        public readonly Vector2Int sourceResolution;
        public readonly Vector2Int detectionResolution;
        public readonly int pixelCount;
        public readonly double readbackSeconds;
        public readonly double copySeconds;
        public readonly double downsampleSeconds;
        public readonly double opencvSeconds;
        public readonly double postSeconds;
        public readonly double totalSeconds;

        public TableCalibrationDetectionResult(
            bool succeeded,
            TableCalibrationMarkerObservation observation,
            Vector2Int sourceResolution,
            Vector2Int detectionResolution,
            int pixelCount,
            double readbackSeconds,
            double copySeconds,
            double downsampleSeconds,
            double opencvSeconds,
            double postSeconds,
            double totalSeconds)
        {
            this.succeeded = succeeded;
            this.observation = observation;
            this.sourceResolution = sourceResolution;
            this.detectionResolution = detectionResolution;
            this.pixelCount = pixelCount;
            this.readbackSeconds = readbackSeconds;
            this.copySeconds = copySeconds;
            this.downsampleSeconds = downsampleSeconds;
            this.opencvSeconds = opencvSeconds;
            this.postSeconds = postSeconds;
            this.totalSeconds = totalSeconds;
        }
    }

    internal sealed class TableCalibrationMarkerObservation
    {
        public Vector2Int resolution;
        public TableCalibrationCameraMatrix cameraMatrix;
        public string cameraTimestamp;
        public Vector3 cameraPosition;
        public Quaternion cameraRotation;
        public float[] markerCorners;
        public float[] axisPoints;
        public float[] cameraMarkerRvec;
        public float[] cameraMarkerTvec;
        public Vector3 unityCameraMarkerPosition;
        public Quaternion unityCameraMarkerRotation;
        public TableCalibrationPose vrTableMarker;
    }

    internal readonly struct TableCalibrationCameraMatrix
    {
        public readonly float fx;
        public readonly float fy;
        public readonly float cx;
        public readonly float cy;

        public TableCalibrationCameraMatrix(float fx, float fy, float cx, float cy)
        {
            this.fx = fx;
            this.fy = fy;
            this.cx = cx;
            this.cy = cy;
        }
    }

    internal readonly struct TableCalibrationPose
    {
        public readonly Vector3 position;
        public readonly Quaternion rotation;

        public TableCalibrationPose(Vector3 position, Quaternion rotation)
        {
            this.position = position;
            this.rotation = NormalizeQuaternion(rotation);
        }

        public static TableCalibrationPose Compose(TableCalibrationPose a, TableCalibrationPose b)
        {
            return new TableCalibrationPose(
                a.position + a.rotation * b.position,
                a.rotation * b.rotation);
        }

        public static Quaternion NormalizeQuaternion(Quaternion rotation)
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
    }
}
