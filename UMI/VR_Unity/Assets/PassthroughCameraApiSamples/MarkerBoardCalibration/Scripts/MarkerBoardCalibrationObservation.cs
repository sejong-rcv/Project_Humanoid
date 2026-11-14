using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public readonly struct MarkerBoardCalibrationCameraProjection
    {
        public readonly Pose WorldCamera;
        public readonly Vector2Int Resolution;
        public readonly float Fx;
        public readonly float Fy;
        public readonly float Cx;
        public readonly float Cy;

        public MarkerBoardCalibrationCameraProjection(Pose worldCamera, Vector2Int resolution,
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

    public readonly struct MarkerBoardCalibrationObservation
    {
        public readonly Pose WorldMarker;
        public readonly Pose WorldCamera;
        public readonly long Sequence;
        public readonly double ReceivedAt;
        public readonly string CameraTimestamp;

        public MarkerBoardCalibrationObservation(Pose worldMarker, Pose worldCamera, long sequence,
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
