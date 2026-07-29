// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Globalization;
using System.IO;
using Meta.XR;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using Stopwatch = System.Diagnostics.Stopwatch;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    internal sealed class RobotMarkerCalibrationMarkerService
    {
        private readonly ArucoDictionary m_dictionary;
        private readonly int m_robotMarkerId;
        private readonly float m_robotMarkerSizeMeters;
        private readonly int m_tableMarkerId;
        private readonly float m_tableMarkerSizeMeters;
        private readonly float m_axisLengthMeters;
        private readonly float m_performanceLogIntervalSeconds;
        private readonly int m_debugImageSaveCount;
        private readonly float m_debugImageSaveIntervalSeconds;
        private readonly string m_sessionDirectory;
        private readonly float[] m_robotMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
        private readonly float[] m_robotAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
        private readonly float[] m_robotMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
        private readonly float[] m_tableMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
        private readonly float[] m_tableAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
        private readonly float[] m_tableMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
        private string m_lastNativeDiagnostic;
        private int m_savedDebugImageCount;
        private float m_nextDebugImageSaveTime;
        private float m_nextPerformanceLogTime;
        private Color32[] m_normalPixels;
        private Color32[] m_savePixels;

        public ArucoDictionary Dictionary => m_dictionary;

        public RobotMarkerCalibrationMarkerService(
            ArucoDictionary dictionary,
            int robotMarkerId,
            float robotMarkerSizeMeters,
            int tableMarkerId,
            float tableMarkerSizeMeters,
            float axisLengthMeters,
            float performanceLogIntervalSeconds,
            int debugImageSaveCount,
            float debugImageSaveIntervalSeconds,
            string sessionDirectory)
        {
            m_dictionary = dictionary;
            m_robotMarkerId = robotMarkerId;
            m_robotMarkerSizeMeters = robotMarkerSizeMeters;
            m_tableMarkerId = tableMarkerId;
            m_tableMarkerSizeMeters = tableMarkerSizeMeters;
            m_axisLengthMeters = axisLengthMeters;
            m_performanceLogIntervalSeconds = performanceLogIntervalSeconds;
            m_debugImageSaveCount = debugImageSaveCount;
            m_debugImageSaveIntervalSeconds = debugImageSaveIntervalSeconds;
            m_sessionDirectory = sessionDirectory;
        }

        public bool TryCapture(
            PassthroughCameraAccess camera,
            bool forSave,
            out RobotMarkerCalibrationDetectionInput input,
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
            input = new RobotMarkerCalibrationDetectionInput(
                pixels,
                resolution,
                CameraMatrixFromIntrinsics(camera, resolution),
                timestampAfter.ToString("O", CultureInfo.InvariantCulture),
                new RobotMarkerCalibrationPose(cameraPose.position, cameraPose.rotation),
                readbackFinishedAt - frameStartedAt,
                copyFinishedAt - readbackFinishedAt);
            error = null;
            return true;
        }

        public RobotMarkerCalibrationDetectionResult Detect(
            RobotMarkerCalibrationDetectionInput input)
        {
            var detectionStartedAt = Stopwatch.GetTimestamp();
            var robotSucceeded = ArucoNative.TryDetectMarkerPose(
                input.pixels,
                input.resolution.x,
                input.resolution.y,
                m_dictionary,
                m_robotMarkerId,
                m_robotMarkerSizeMeters,
                input.cameraMatrix.fx,
                input.cameraMatrix.fy,
                input.cameraMatrix.cx,
                input.cameraMatrix.cy,
                m_axisLengthMeters,
                m_robotMarkerCorners,
                m_robotAxisPoints,
                m_robotMarkerPose);
            var tableSucceeded = ArucoNative.TryDetectMarkerPose(
                input.pixels,
                input.resolution.x,
                input.resolution.y,
                m_dictionary,
                m_tableMarkerId,
                m_tableMarkerSizeMeters,
                input.cameraMatrix.fx,
                input.cameraMatrix.fy,
                input.cameraMatrix.cx,
                input.cameraMatrix.cy,
                m_axisLengthMeters,
                m_tableMarkerCorners,
                m_tableAxisPoints,
                m_tableMarkerPose);
            var opencvSeconds =
                (Stopwatch.GetTimestamp() - detectionStartedAt) / (double)Stopwatch.Frequency;
            var robotObservation = robotSucceeded
                ? CreateObservation(
                    input,
                    m_robotMarkerCorners,
                    m_robotAxisPoints,
                    m_robotMarkerPose)
                : null;
            var tableObservation = tableSucceeded
                ? CreateObservation(
                    input,
                    m_tableMarkerCorners,
                    m_tableAxisPoints,
                    m_tableMarkerPose)
                : null;

            return new RobotMarkerCalibrationDetectionResult(
                robotSucceeded,
                tableSucceeded,
                robotObservation,
                tableObservation,
                input.pixels,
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

            return $"Need robot {m_robotMarkerId} + table {m_tableMarkerId}\n{m_dictionary}\nSamples: {sampleCount}";
        }

        public void LogDetectionPerformance(RobotMarkerCalibrationDetectionResult result)
        {
            if (Time.unscaledTime < m_nextPerformanceLogTime)
            {
                return;
            }

            m_nextPerformanceLogTime = Time.unscaledTime + Mathf.Max(0.1f, m_performanceLogIntervalSeconds);
            Debug.Log(
                $"RobotMarkerCalibration performance: success={result.succeeded} " +
                $"source={result.sourceResolution.x}x{result.sourceResolution.y} " +
                $"detection={result.detectionResolution.x}x{result.detectionResolution.y} " +
                $"readbackMs={Milliseconds(result.readbackSeconds)} copyMs={Milliseconds(result.copySeconds)} " +
                $"downsampleMs={Milliseconds(result.downsampleSeconds)} opencvMs={Milliseconds(result.opencvSeconds)} " +
                $"postMs={Milliseconds(result.postSeconds)} totalMs={Milliseconds(result.totalSeconds)}");
        }

        public void LogDetectionDiagnostic(
            PassthroughCameraAccess camera,
            RobotMarkerCalibrationDetectionResult result)
        {
            var nativeDiagnostic = ArucoNative.GetLastDiagnostic();
            if (m_lastNativeDiagnostic == nativeDiagnostic)
            {
                return;
            }

            Debug.Log(
                $"RobotMarkerCalibration OpenCV diagnostic: success={result.succeeded} " +
                $"camera={camera.CameraPosition} " +
                $"resolution={result.detectionResolution.x}x{result.detectionResolution.y} " +
                $"pixels={result.pixelCount} updatedThisFrame={camera.IsUpdatedThisFrame} " +
                $"timestamp={camera.Timestamp.ToString("O", CultureInfo.InvariantCulture)} " +
                $"native='{nativeDiagnostic}'");
            m_lastNativeDiagnostic = nativeDiagnostic;
        }

        public void SaveDebugCameraImage(RobotMarkerCalibrationDetectionResult result)
        {
            if (m_savedDebugImageCount >= Mathf.Max(0, m_debugImageSaveCount) ||
                Time.unscaledTime < m_nextDebugImageSaveTime ||
                result.pixels == null ||
                result.pixels.Length < result.sourceResolution.x * result.sourceResolution.y)
            {
                return;
            }

            m_nextDebugImageSaveTime = Time.unscaledTime + Mathf.Max(0.1f, m_debugImageSaveIntervalSeconds);
            var debugDirectory = Path.Combine(m_sessionDirectory, "debug_frames");
            Directory.CreateDirectory(debugDirectory);
            var suffix = result.succeeded ? "detected" : "not_found";
            var imagePath = Path.Combine(debugDirectory, $"raw_left_{m_savedDebugImageCount:D3}_{suffix}.png");
            var texture = new Texture2D(
                result.sourceResolution.x,
                result.sourceResolution.y,
                TextureFormat.RGBA32,
                false);
            try
            {
                texture.SetPixels32(result.pixels);
                texture.Apply(false);
                File.WriteAllBytes(imagePath, texture.EncodeToPNG());
                Debug.Log($"RobotMarkerCalibration saved raw OpenCV input image: {imagePath}");
                m_savedDebugImageCount++;
            }
            finally
            {
                UnityEngine.Object.Destroy(texture);
            }
        }

        private static RobotMarkerCalibrationMarkerObservation CreateObservation(
            RobotMarkerCalibrationDetectionInput input,
            float[] markerCorners,
            float[] axisPoints,
            float[] markerPose)
        {
            var cameraMarkerPosition = new Vector3(markerPose[3], markerPose[4], markerPose[5]);
            var cameraMarkerRotation = RotationFromRvec(markerPose[0], markerPose[1], markerPose[2]);
            var cameraMarker = new RobotMarkerCalibrationPose(cameraMarkerPosition, cameraMarkerRotation);
            return new RobotMarkerCalibrationMarkerObservation
            {
                resolution = input.resolution,
                cameraMatrix = input.cameraMatrix,
                cameraTimestamp = input.cameraTimestamp,
                cameraPosition = input.worldCamera.position,
                cameraRotation = input.worldCamera.rotation,
                markerCorners = CopyFloatArray(markerCorners),
                axisPoints = CopyFloatArray(axisPoints),
                cameraMarkerRvec = new[] { markerPose[0], markerPose[1], markerPose[2] },
                cameraMarkerTvec = new[] { markerPose[3], markerPose[4], markerPose[5] },
                vrMarker = RobotMarkerCalibrationPose.Compose(input.worldCamera, cameraMarker)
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

        private static RobotMarkerCalibrationCameraMatrix CameraMatrixFromIntrinsics(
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
            var unityCx = intrinsics.PrincipalPoint.x * cropScale - cropX;
            var unityCy = intrinsics.PrincipalPoint.y * cropScale - cropY;
            return new RobotMarkerCalibrationCameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                unityCx,
                height - 1f - unityCy);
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

    internal readonly struct RobotMarkerCalibrationDetectionInput
    {
        public readonly Color32[] pixels;
        public readonly Vector2Int resolution;
        public readonly RobotMarkerCalibrationCameraMatrix cameraMatrix;
        public readonly string cameraTimestamp;
        public readonly RobotMarkerCalibrationPose worldCamera;
        public readonly double readbackSeconds;
        public readonly double copySeconds;

        public RobotMarkerCalibrationDetectionInput(
            Color32[] pixels,
            Vector2Int resolution,
            RobotMarkerCalibrationCameraMatrix cameraMatrix,
            string cameraTimestamp,
            RobotMarkerCalibrationPose worldCamera,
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

    internal readonly struct RobotMarkerCalibrationDetectionResult
    {
        public readonly bool robotSucceeded;
        public readonly bool tableSucceeded;
        public readonly RobotMarkerCalibrationMarkerObservation robotObservation;
        public readonly RobotMarkerCalibrationMarkerObservation tableObservation;
        public readonly Color32[] pixels;
        public readonly Vector2Int sourceResolution;
        public readonly Vector2Int detectionResolution;
        public readonly int pixelCount;
        public readonly double readbackSeconds;
        public readonly double copySeconds;
        public readonly double downsampleSeconds;
        public readonly double opencvSeconds;
        public readonly double postSeconds;
        public readonly double totalSeconds;

        public bool succeeded => robotSucceeded && tableSucceeded;

        public RobotMarkerCalibrationDetectionResult(
            bool robotSucceeded,
            bool tableSucceeded,
            RobotMarkerCalibrationMarkerObservation robotObservation,
            RobotMarkerCalibrationMarkerObservation tableObservation,
            Color32[] pixels,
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
            this.robotSucceeded = robotSucceeded;
            this.tableSucceeded = tableSucceeded;
            this.robotObservation = robotObservation;
            this.tableObservation = tableObservation;
            this.pixels = pixels;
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

    internal sealed class RobotMarkerCalibrationMarkerObservation
    {
        public Vector2Int resolution;
        public RobotMarkerCalibrationCameraMatrix cameraMatrix;
        public string cameraTimestamp;
        public Vector3 cameraPosition;
        public Quaternion cameraRotation;
        public float[] markerCorners;
        public float[] axisPoints;
        public float[] cameraMarkerRvec;
        public float[] cameraMarkerTvec;
        public RobotMarkerCalibrationPose vrMarker;
    }

    internal readonly struct RobotMarkerCalibrationCameraMatrix
    {
        public readonly float fx;
        public readonly float fy;
        public readonly float cx;
        public readonly float cy;

        public RobotMarkerCalibrationCameraMatrix(float fx, float fy, float cx, float cy)
        {
            this.fx = fx;
            this.fy = fy;
            this.cx = cx;
            this.cy = cy;
        }
    }

    internal readonly struct RobotMarkerCalibrationPose
    {
        public readonly Vector3 position;
        public readonly Quaternion rotation;

        public RobotMarkerCalibrationPose(Vector3 position, Quaternion rotation)
        {
            this.position = position;
            this.rotation = NormalizeQuaternion(rotation);
        }

        public static RobotMarkerCalibrationPose Compose(
            RobotMarkerCalibrationPose parent,
            RobotMarkerCalibrationPose child)
        {
            return new RobotMarkerCalibrationPose(
                parent.position + parent.rotation * child.position,
                parent.rotation * child.rotation);
        }

        public static RobotMarkerCalibrationPose Inverse(RobotMarkerCalibrationPose pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new RobotMarkerCalibrationPose(
                inverseRotation * -pose.position,
                inverseRotation);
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
    }
}
