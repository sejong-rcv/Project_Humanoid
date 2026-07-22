// Copyright (c) Meta Platforms, Inc. and affiliates.

using Meta.XR;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration
{
    internal sealed class UMICalibrationMarkerService
    {
        private readonly ArucoDictionary m_arucoDictionary;
        private readonly int m_markerId;
        private readonly float m_markerSizeMeters;
        private readonly float m_axisLengthMeters;
        private readonly float[] m_markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
        private readonly float[] m_axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
        private readonly float[] m_markerPose = new float[ArucoNative.PoseFloatsPerMarker];
        private Color32[] m_pixels;

        public UMICalibrationMarkerService(
            ArucoDictionary arucoDictionary,
            int markerId,
            float markerSizeMeters,
            float axisLengthMeters)
        {
            m_arucoDictionary = arucoDictionary;
            m_markerId = markerId;
            m_markerSizeMeters = markerSizeMeters;
            m_axisLengthMeters = axisLengthMeters;
        }

        public bool TryDetect(PassthroughCameraAccess cameraAccess, out UMICalibrationMarkerObservation observation)
        {
            var resolution = cameraAccess.CurrentResolution;
            var pixels = CopyPixels(cameraAccess.GetColors(), resolution.x * resolution.y, ref m_pixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(cameraAccess, resolution);
            if (!ArucoNative.TryDetectMarkerPose(
                    pixels,
                    resolution.x,
                    resolution.y,
                    m_arucoDictionary,
                    m_markerId,
                    m_markerSizeMeters,
                    cameraMatrix.fx,
                    cameraMatrix.fy,
                    cameraMatrix.cx,
                    cameraMatrix.cy,
                    m_axisLengthMeters,
                    m_markerCorners,
                    m_axisPoints,
                    m_markerPose))
            {
                observation = default;
                return false;
            }

            var cameraPose = cameraAccess.GetCameraPose();
            var worldCamera = new UMICalibrationPose(cameraPose.position, cameraPose.rotation);
            var cameraMarker = new UMICalibrationPose(
                new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]),
                RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]));
            observation = new UMICalibrationMarkerObservation(
                resolution,
                cameraMatrix,
                cameraMarker,
                UMICalibrationPose.Compose(worldCamera, cameraMarker),
                m_markerCorners,
                m_axisPoints);
            return true;
        }

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount, ref Color32[] destination)
        {
            if (destination == null || destination.Length != pixelCount)
            {
                destination = new Color32[pixelCount];
            }

            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var i = 0; i < copyCount; i++)
            {
                destination[i] = source[i];
            }

            return destination;
        }

        private static UMICalibrationCameraMatrix CameraMatrixFromIntrinsics(
            PassthroughCameraAccess cameraAccess,
            Vector2Int resolution)
        {
            var intrinsics = cameraAccess.Intrinsics;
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
            return new UMICalibrationCameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                intrinsics.PrincipalPoint.y * cropScale - cropY);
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
    }

    internal readonly struct UMICalibrationMarkerObservation
    {
        public readonly Vector2Int resolution;
        public readonly UMICalibrationCameraMatrix cameraMatrix;
        public readonly UMICalibrationPose cameraMarker;
        public readonly UMICalibrationPose worldMarker;
        public readonly float[] markerCorners;
        public readonly float[] axisPoints;

        public UMICalibrationMarkerObservation(
            Vector2Int resolution,
            UMICalibrationCameraMatrix cameraMatrix,
            UMICalibrationPose cameraMarker,
            UMICalibrationPose worldMarker,
            float[] markerCorners,
            float[] axisPoints)
        {
            this.resolution = resolution;
            this.cameraMatrix = cameraMatrix;
            this.cameraMarker = cameraMarker;
            this.worldMarker = worldMarker;
            this.markerCorners = markerCorners;
            this.axisPoints = axisPoints;
        }
    }

    internal readonly struct UMICalibrationCameraMatrix
    {
        public readonly float fx;
        public readonly float fy;
        public readonly float cx;
        public readonly float cy;

        public UMICalibrationCameraMatrix(float fx, float fy, float cx, float cy)
        {
            this.fx = fx;
            this.fy = fy;
            this.cx = cx;
            this.cy = cy;
        }
    }

    internal readonly struct UMICalibrationPose
    {
        public static readonly UMICalibrationPose Invalid = new(false, Vector3.zero, Quaternion.identity);

        public readonly bool valid;
        public readonly Vector3 position;
        public readonly Quaternion rotation;

        public UMICalibrationPose(Vector3 position, Quaternion rotation)
            : this(true, position, rotation)
        {
        }

        private UMICalibrationPose(bool valid, Vector3 position, Quaternion rotation)
        {
            this.valid = valid;
            this.position = position;
            this.rotation = NormalizeQuaternion(rotation);
        }

        public static UMICalibrationPose Compose(UMICalibrationPose a, UMICalibrationPose b)
        {
            return new UMICalibrationPose(a.position + a.rotation * b.position, a.rotation * b.rotation);
        }

        public static UMICalibrationPose Inverse(UMICalibrationPose pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new UMICalibrationPose(inverseRotation * -pose.position, inverseRotation);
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
