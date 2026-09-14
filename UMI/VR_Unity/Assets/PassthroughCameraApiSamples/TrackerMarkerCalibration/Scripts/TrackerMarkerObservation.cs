using UnityEngine;

namespace PassthroughCameraSamples.TrackerMarkerCalibration
{
    public readonly struct TrackerMarkerCameraProjection
    {
        public readonly Pose WorldCamera;
        public readonly Vector2Int Resolution;
        public readonly float Fx;
        public readonly float Fy;
        public readonly float Cx;
        public readonly float Cy;

        public TrackerMarkerCameraProjection(Pose worldCamera, Vector2Int resolution,
            float fx, float fy, float cx, float cy)
        {
            WorldCamera = worldCamera;
            Resolution = resolution;
            Fx = fx;
            Fy = fy;
            Cx = cx;
            Cy = cy;
        }
    }

    public readonly struct TrackerMarkerObservation
    {
        public readonly Pose WorldMarker;
        public readonly Pose WorldCamera;
        public readonly long Sequence;
        public readonly double ReceivedAt;
        public readonly string CameraTimestamp;

        public TrackerMarkerObservation(Pose worldMarker, Pose worldCamera, long sequence,
            double receivedAt, string cameraTimestamp)
        {
            WorldMarker = worldMarker;
            WorldCamera = worldCamera;
            Sequence = sequence;
            ReceivedAt = receivedAt;
            CameraTimestamp = cameraTimestamp;
        }
    }
}
