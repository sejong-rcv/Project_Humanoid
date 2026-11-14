using System;
using System.Collections.Generic;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public readonly struct MarkerBoardCalibrationPosePair
    {
        public readonly Pose Marker;
        public readonly Pose WorldAnker;
        public readonly long CameraSequence;
        public readonly long TrackerSequence;
        public readonly string CameraTimestamp;

        public MarkerBoardCalibrationPosePair(Pose marker, Pose worldAnker, long cameraSequence,
            long trackerSequence, string cameraTimestamp)
        {
            Marker = marker;
            WorldAnker = worldAnker;
            CameraSequence = cameraSequence;
            TrackerSequence = trackerSequence;
            CameraTimestamp = cameraTimestamp;
        }
    }

    public sealed class MarkerBoardCalibrationResult
    {
        public Pose MarkerFromWorldAnker;
        public Pose QuestFromSteamVr;
        public float PositionRmsMeters;
        public float RotationRmsDegrees;
        public float MaxPositionErrorMeters;
        public float MaxRotationErrorDegrees;
        public double ExcitationRatio;

        internal static MarkerBoardCalibrationResult From(HmdViveCalibrationResult value) => new MarkerBoardCalibrationResult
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

    public sealed class MarkerBoardCalibrationRecord
    {
        public string FilePath;
        public string MountId;
        public string TrackerSerial;
        public string StreamId;
        public string Origin;
        public Pose MarkerFromWorldAnker;
        public MarkerBoardCalibrationResult Result;
    }

    public sealed class CoordinateCalibrationRegistrationRecord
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
