using System;
using System.Collections.Generic;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.TrackerMarkerCalibration
{
    public readonly struct TrackerMarkerPosePair
    {
        public readonly Pose Marker;
        public readonly Pose WorldAnker;
        public readonly long CameraSequence;
        public readonly long TrackerSequence;
        public readonly string CameraTimestamp;

        public TrackerMarkerPosePair(Pose marker, Pose worldAnker, long cameraSequence,
            long trackerSequence, string cameraTimestamp)
        {
            Marker = marker;
            WorldAnker = worldAnker;
            CameraSequence = cameraSequence;
            TrackerSequence = trackerSequence;
            CameraTimestamp = cameraTimestamp;
        }
    }

    public sealed class TrackerMarkerCalibrationResult
    {
        public Pose MarkerFromWorldAnker;
        public Pose QuestFromSteamVr;
        public float PositionRmsMeters;
        public float RotationRmsDegrees;
        public float MaxPositionErrorMeters;
        public float MaxRotationErrorDegrees;
        public double ExcitationRatio;

        internal static TrackerMarkerCalibrationResult From(HmdViveCalibrationResult value) => new TrackerMarkerCalibrationResult
        {
            MarkerFromWorldAnker = value.HeadFromTracker,
            QuestFromSteamVr = value.QuestFromSteamVr,
            PositionRmsMeters = value.PositionRmsMeters,
            RotationRmsDegrees = value.RotationRmsDegrees,
            MaxPositionErrorMeters = value.MaxPositionErrorMeters,
            MaxRotationErrorDegrees = value.MaxRotationErrorDegrees,
            ExcitationRatio = value.ExcitationRatio
        };
    }

    public sealed class TrackerMarkerMountRecord
    {
        public string FilePath;
        public string MountId;
        public string TrackerSerial;
        public string StreamId;
        public string Origin;
        public Pose MarkerFromWorldAnker;
        public TrackerMarkerCalibrationResult Result;
    }

    public sealed class TrackerMarkerFixedMarkerRecord
    {
        public string FilePath;
        public string RegistrationId;
        public string MountId;
        public string TrackerSerial;
        public string StreamId;
        public string Origin;
        public Pose SteamVrFromMarker;
    }
}
