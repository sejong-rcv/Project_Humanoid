// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Globalization;
using Meta.XR;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public sealed class MarkerBoardCalibrationCamera : IDisposable
    {
        private const float MarkerSizeMeters = MarkerBoardCalibrationStore.MarkerSizeMeters;
        private const float AxisLengthMeters = 0.05f;
        private const double FreshnessSeconds = 0.5;
        private const double MaximumCameraSampleGapSeconds = 0.2;
        private readonly ArucoDetectionWorker<DetectionInput, DetectionResult> m_worker;
        private readonly PassthroughCameraAccess m_camera;
        private readonly bool m_ownsCamera;
        private readonly bool m_allowMotionDuringDetection;
        private readonly bool m_processDetections;
        private bool m_disposed;
        private bool m_hasCameraTimestamp;
        private DateTime m_lastCameraTimestamp;
        private bool m_hasLatest;
        private bool m_hasInFlightCapture;
        private bool m_inFlightCameraMoved;
        private bool m_inFlightCameraSamplingGap;
        private bool m_hasMaximumResolution;
        private bool m_loggedMaximumResolution;
        private long m_epoch;
        private long m_inFlightEpoch;
        private long m_inFlightSequence;
        private long m_sequence;
        private double m_inFlightLastCameraSampleAt;
        private Pose m_inFlightCamera;
        private MarkerBoardCalibrationObservation m_latest;

        public string Status { get; private set; } = "Starting tracker marker camera";

        public Texture PreviewTexture => !m_disposed && m_camera != null && m_camera.enabled && m_camera.IsPlaying
            ? m_camera.GetTexture()
            : null;

        public Vector2Int CurrentResolution => !m_disposed && m_camera != null && m_camera.IsPlaying
            ? m_camera.CurrentResolution
            : Vector2Int.zero;

        public MarkerBoardCalibrationCamera(Transform owner, bool allowMotionDuringDetection = false,
            bool processDetections = true)
        {
            if (owner == null)
            {
                throw new ArgumentNullException(nameof(owner));
            }

            m_camera = FindOrCreateCameraAccess(owner, out m_ownsCamera);
            m_allowMotionDuringDetection = allowMotionDuringDetection;
            m_processDetections = processDetections;
            m_worker = new ArucoDetectionWorker<DetectionInput, DetectionResult>(Detect);
        }

        public void Update()
        {
            if (m_disposed)
            {
                return;
            }

            if (!UseMaximumSupportedResolution())
            {
                Status = "Tracker marker camera is not ready";
                return;
            }

            if (!m_processDetections)
            {
                Status = $"Raw camera [{CurrentResolution.x} x {CurrentResolution.y}]";
                return;
            }

            TrackInFlightCameraMotion();
            ApplyCompletedDetections();
            if (m_worker.IsBusy)
            {
                return;
            }

            SubmitLatestCameraFrame();
        }

        public bool TryGetLatest(double now, out MarkerBoardCalibrationObservation observation)
        {
            if (m_hasLatest && now - m_latest.ReceivedAt <= FreshnessSeconds)
            {
                observation = m_latest;
                return true;
            }

            observation = default;
            return false;
        }

        public bool TryGetProjection(out MarkerBoardCalibrationCameraProjection projection)
        {
            projection = default;
            if (m_disposed || m_camera == null || !m_camera.enabled || !m_camera.IsPlaying)
            {
                return false;
            }

            var resolution = m_camera.CurrentResolution;
            if (resolution.x <= 0 || resolution.y <= 0)
            {
                return false;
            }

            var matrix = CameraMatrixFromIntrinsics(m_camera, resolution);
            var cameraPose = m_camera.GetCameraPose();
            projection = new MarkerBoardCalibrationCameraProjection(
                new Pose(cameraPose.position, cameraPose.rotation), resolution,
                matrix.Fx, matrix.Fy, matrix.Cx, matrix.Cy);
            return MarkerBoardCalibrationPoseUtility.Finite(projection.WorldCamera) &&
                !float.IsNaN(matrix.Fx) && !float.IsInfinity(matrix.Fx) &&
                !float.IsNaN(matrix.Fy) && !float.IsInfinity(matrix.Fy) && matrix.Fx > 0f && matrix.Fy > 0f;
        }

        public void Invalidate()
        {
            if (m_disposed)
            {
                return;
            }

            m_epoch++;
            m_hasLatest = false;
            m_hasInFlightCapture = false;
            Status = "Tracker marker observation invalidated";
        }

        public void Dispose()
        {
            if (m_disposed)
            {
                return;
            }

            m_disposed = true;
            m_epoch++;
            m_hasLatest = false;
            m_hasInFlightCapture = false;
            m_worker.Dispose();
            if (m_ownsCamera && m_camera != null)
            {
                UnityEngine.Object.Destroy(m_camera.gameObject);
            }
        }

        private void ApplyCompletedDetections()
        {
            while (m_worker.TryTakeCompleted(out var completed))
            {
                if (!completed.Succeeded)
                {
                    m_hasInFlightCapture = false;
                    Status = $"Tracker marker detection failed: {completed.Error.Message}";
                    continue;
                }

                var result = completed.Result;
                var cameraMoved = m_hasInFlightCapture &&
                                  result.Epoch == m_inFlightEpoch &&
                                  result.Sequence == m_inFlightSequence &&
                                  m_inFlightCameraMoved;
                var cameraSamplingGap = m_hasInFlightCapture &&
                                        result.Epoch == m_inFlightEpoch &&
                                        result.Sequence == m_inFlightSequence &&
                                        m_inFlightCameraSamplingGap;
                if (m_hasInFlightCapture &&
                    result.Epoch == m_inFlightEpoch &&
                    result.Sequence == m_inFlightSequence)
                {
                    m_hasInFlightCapture = false;
                }

                if (result.Epoch != m_epoch)
                {
                    continue;
                }

                if ((!m_allowMotionDuringDetection && cameraMoved) || cameraSamplingGap)
                {
                    m_hasLatest = false;
                    Status = cameraSamplingGap
                        ? "Tracker marker camera sampling gap before detection completed"
                        : "Tracker marker camera moved before detection completed";
                    continue;
                }

                if (!result.Found)
                {
                    m_hasLatest = false;
                    Status = $"Tracker marker 0 not found [{CurrentResolution.x} x {CurrentResolution.y}]";
                    continue;
                }

                var worldMarker = Compose(result.WorldCamera, result.CameraMarker);
                m_latest = new MarkerBoardCalibrationObservation(
                    worldMarker,
                    result.WorldCamera,
                    result.Sequence,
                    result.ReceivedAt,
                    result.CameraTimestamp);
                m_hasLatest = true;
                Status = $"Tracker marker 0 detected [{CurrentResolution.x} x {CurrentResolution.y}]";
            }
        }

        private void SubmitLatestCameraFrame()
        {
            if (m_camera == null || !m_camera.enabled || !m_camera.IsPlaying)
            {
                Status = "Tracker marker camera is not ready";
                return;
            }

            var resolution = m_camera.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var timestampBefore = m_camera.Timestamp;
            var receivedAt = Time.realtimeSinceStartupAsDouble;
            var colors = m_camera.GetColors();
            var timestampAfter = m_camera.Timestamp;
            if (!ArucoDetectionCapture.IsTimestampStable(timestampBefore, timestampAfter))
            {
                Status = "Tracker marker camera timestamp changed during capture";
                return;
            }

            if (m_hasCameraTimestamp && timestampAfter == m_lastCameraTimestamp)
            {
                return;
            }

            if (!colors.IsCreated || colors.Length < pixelCount)
            {
                Status = "Tracker marker camera pixel buffer is incomplete";
                return;
            }

            var pixels = CopyPixels(colors, pixelCount);
            var worldCamera = m_camera.GetCameraPose();
            var input = new DetectionInput(
                m_epoch,
                ++m_sequence,
                receivedAt,
                timestampAfter.ToString("O", CultureInfo.InvariantCulture),
                new Pose(worldCamera.position, worldCamera.rotation),
                pixels,
                resolution,
                CameraMatrixFromIntrinsics(m_camera, resolution));
            if (m_worker.TrySubmitNormal(input))
            {
                m_hasCameraTimestamp = true;
                m_lastCameraTimestamp = timestampAfter;
                m_hasInFlightCapture = true;
                m_inFlightCameraMoved = false;
                m_inFlightCameraSamplingGap = false;
                m_inFlightEpoch = input.Epoch;
                m_inFlightSequence = input.Sequence;
                m_inFlightCamera = input.WorldCamera;
                m_inFlightLastCameraSampleAt = input.ReceivedAt;
            }
        }

        private void TrackInFlightCameraMotion()
        {
            if (!m_hasInFlightCapture)
            {
                return;
            }

            var now = Time.realtimeSinceStartupAsDouble;
            if (now - m_inFlightLastCameraSampleAt > MaximumCameraSampleGapSeconds)
            {
                m_inFlightCameraSamplingGap = true;
            }

            m_inFlightLastCameraSampleAt = now;
            if (m_camera == null)
            {
                return;
            }

            var cameraPose = m_camera.GetCameraPose();
            if (CameraMoved(m_inFlightCamera, new Pose(cameraPose.position, cameraPose.rotation)))
            {
                m_inFlightCameraMoved = true;
            }
        }

        private static DetectionResult Detect(DetectionInput input)
        {
            var markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            var axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            var markerPose = new float[ArucoNative.PoseFloatsPerMarker];
            var found = ArucoNative.TryDetectMarkerPose(
                input.Pixels,
                input.Resolution.x,
                input.Resolution.y,
                ArucoDictionary.Dict6X6_100,
                0,
                MarkerSizeMeters,
                input.CameraMatrix.Fx,
                input.CameraMatrix.Fy,
                input.CameraMatrix.Cx,
                input.CameraMatrix.Cy,
                AxisLengthMeters,
                markerCorners,
                axisPoints,
                markerPose);
            var cameraMarker = found
                ? new Pose(
                    new Vector3(markerPose[3], markerPose[4], markerPose[5]),
                    RotationFromRvec(markerPose[0], markerPose[1], markerPose[2]))
                : default;
            return new DetectionResult(
                input.Epoch,
                input.Sequence,
                input.ReceivedAt,
                input.CameraTimestamp,
                input.WorldCamera,
                found,
                cameraMarker);
        }

        private static PassthroughCameraAccess FindOrCreateCameraAccess(
            Transform owner,
            out bool ownsCamera)
        {
            var configured = owner.GetComponentInChildren<PassthroughCameraAccess>(true);
            if (configured != null)
            {
                ConfigureCameraAccess(configured, configured.RequestedResolution);
                ownsCamera = false;
                return configured;
            }

            foreach (var cameraAccess in UnityEngine.Object.FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == PassthroughCameraAccess.CameraPositionType.Left)
                {
                    ConfigureCameraAccess(cameraAccess, cameraAccess.RequestedResolution);
                    ownsCamera = false;
                    return cameraAccess;
                }
            }

            var cameraObject = new GameObject("MarkerBoardCalibrationCameraAccess");
            cameraObject.transform.SetParent(owner, false);
            cameraObject.SetActive(false);
            var created = cameraObject.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created, created.RequestedResolution);
            created.enabled = true;
            cameraObject.SetActive(true);
            ownsCamera = true;
            return created;
        }

        private bool UseMaximumSupportedResolution()
        {
            if (m_camera == null || !m_camera.enabled || !m_camera.IsPlaying)
            {
                m_hasMaximumResolution = false;
                m_loggedMaximumResolution = false;
                return false;
            }

            if (m_hasMaximumResolution)
            {
                return true;
            }

            var maximumResolution = SelectLargestResolution(PassthroughCameraAccess.GetSupportedResolutions(
                PassthroughCameraAccess.CameraPositionType.Left));
            if (maximumResolution == Vector2Int.zero)
            {
                return false;
            }

            if (m_camera.RequestedResolution != maximumResolution)
            {
                ConfigureCameraAccess(m_camera, maximumResolution);
                m_epoch++;
                m_hasLatest = false;
                m_hasInFlightCapture = false;
                m_hasCameraTimestamp = false;
                return false;
            }

            m_hasMaximumResolution = true;
            if (!m_loggedMaximumResolution)
            {
                Debug.Log($"Tracker marker camera maximum resolution ready: requested {m_camera.RequestedResolution}, actual {m_camera.CurrentResolution}.");
                m_loggedMaximumResolution = true;
            }
            return true;
        }

        private static Vector2Int SelectLargestResolution(Vector2Int[] resolutions)
        {
            var maximumResolution = Vector2Int.zero;
            var maximumPixels = 0L;
            foreach (var resolution in resolutions)
            {
                var pixels = (long)resolution.x * resolution.y;
                if (resolution.x <= 0 || resolution.y <= 0 || pixels <= maximumPixels)
                {
                    continue;
                }

                maximumResolution = resolution;
                maximumPixels = pixels;
            }

            return maximumResolution;
        }

        private static void ConfigureCameraAccess(
            PassthroughCameraAccess cameraAccess,
            Vector2Int requestedResolution)
        {
            var wasEnabled = cameraAccess.enabled;
            var requiresRestart = wasEnabled &&
                                  (cameraAccess.CameraPosition != PassthroughCameraAccess.CameraPositionType.Left ||
                                   cameraAccess.RequestedResolution != requestedResolution ||
                                   cameraAccess.MaxFramerate != 30);
            if (wasEnabled && !requiresRestart)
            {
                return;
            }

            if (wasEnabled)
            {
                cameraAccess.enabled = false;
            }

            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = requestedResolution;
            cameraAccess.MaxFramerate = 30;
            if (wasEnabled)
            {
                cameraAccess.enabled = true;
            }
        }

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount)
        {
            var pixels = new Color32[pixelCount];
            for (var index = 0; index < pixelCount; index++)
            {
                pixels[index] = source[index];
            }

            return pixels;
        }

        private static CameraMatrix CameraMatrixFromIntrinsics(
            PassthroughCameraAccess camera,
            Vector2Int resolution)
        {
            var intrinsics = camera.Intrinsics;
            var width = Mathf.Max(1f, resolution.x);
            var height = Mathf.Max(1f, resolution.y);
            var sensorWidth = Mathf.Max(1f, intrinsics.SensorResolution.x);
            var sensorHeight = Mathf.Max(1f, intrinsics.SensorResolution.y);
            var cropScale = Mathf.Max(width / sensorWidth, height / sensorHeight);
            var cropX = (sensorWidth * cropScale - width) * 0.5f;
            var cropY = (sensorHeight * cropScale - height) * 0.5f;
            var unityCx = intrinsics.PrincipalPoint.x * cropScale - cropX;
            var unityCy = intrinsics.PrincipalPoint.y * cropScale - cropY;
            return new CameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                unityCx,
                height - 1f - unityCy);
        }

        private static Pose Compose(Pose parent, Pose child)
        {
            return new Pose(
                parent.position + parent.rotation * child.position,
                parent.rotation * child.rotation);
        }

        private static bool CameraMoved(Pose captured, Pose current)
        {
            return Vector3.Distance(captured.position, current.position) > 0.006f ||
                   Quaternion.Angle(captured.rotation, current.rotation) > 1f;
        }

        private static Quaternion RotationFromRvec(float x, float y, float z)
        {
            var rotationVector = new Vector3(x, y, z);
            var angle = rotationVector.magnitude;
            return angle < 1e-6f
                ? Quaternion.identity
                : Quaternion.AngleAxis(angle * Mathf.Rad2Deg, rotationVector / angle);
        }

        private readonly struct DetectionInput
        {
            public readonly long Epoch;
            public readonly long Sequence;
            public readonly double ReceivedAt;
            public readonly string CameraTimestamp;
            public readonly Pose WorldCamera;
            public readonly Color32[] Pixels;
            public readonly Vector2Int Resolution;
            public readonly CameraMatrix CameraMatrix;

            public DetectionInput(
                long epoch,
                long sequence,
                double receivedAt,
                string cameraTimestamp,
                Pose worldCamera,
                Color32[] pixels,
                Vector2Int resolution,
                CameraMatrix cameraMatrix)
            {
                Epoch = epoch;
                Sequence = sequence;
                ReceivedAt = receivedAt;
                CameraTimestamp = cameraTimestamp;
                WorldCamera = worldCamera;
                Pixels = pixels;
                Resolution = resolution;
                CameraMatrix = cameraMatrix;
            }
        }

        private readonly struct DetectionResult
        {
            public readonly long Epoch;
            public readonly long Sequence;
            public readonly double ReceivedAt;
            public readonly string CameraTimestamp;
            public readonly Pose WorldCamera;
            public readonly bool Found;
            public readonly Pose CameraMarker;

            public DetectionResult(
                long epoch,
                long sequence,
                double receivedAt,
                string cameraTimestamp,
                Pose worldCamera,
                bool found,
                Pose cameraMarker)
            {
                Epoch = epoch;
                Sequence = sequence;
                ReceivedAt = receivedAt;
                CameraTimestamp = cameraTimestamp;
                WorldCamera = worldCamera;
                Found = found;
                CameraMarker = cameraMarker;
            }
        }

        private readonly struct CameraMatrix
        {
            public readonly float Fx;
            public readonly float Fy;
            public readonly float Cx;
            public readonly float Cy;

            public CameraMatrix(float fx, float fy, float cx, float cy)
            {
                Fx = fx;
                Fy = fy;
                Cx = cx;
                Cy = cy;
            }
        }
    }
}
