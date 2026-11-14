using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMIMarkerCalibration
{
    public static class UmiTrackerEeAxisCorrection
    {
        public static UmiMarkerCalibrationRecord Apply(UmiMarkerCalibrationRecord source)
        {
            if (source == null ||
                !UmiMarkerCalibrationStore.IsSupportedRole(source.TrackerRole) ||
                !MarkerBoardCalibrationPoseUtility.Finite(source.TrackerFromMarker))
            {
                return null;
            }

            var up = source.TrackerRole == UmiMarkerCalibrationStore.RightRole
                ? Vector3.right
                : Vector3.left;
            var eeAxes = new Pose(Vector3.zero, Quaternion.LookRotation(Vector3.down, up));
            var trackerFromEe = HmdViveHandEyeSolver.Compose(source.TrackerFromMarker, eeAxes);
            return new UmiMarkerCalibrationRecord
            {
                FilePath = source.FilePath,
                TrackerRole = source.TrackerRole,
                TrackerSerial = source.TrackerSerial,
                StreamId = source.StreamId,
                Origin = source.Origin,
                MarkerFromTracker = HmdViveHandEyeSolver.Inverse(trackerFromEe),
                TrackerFromMarker = trackerFromEe,
                Result = source.Result,
                SampleCount = source.SampleCount
            };
        }
    }

    public static class UmiMarkerCalibrationPoseResolver
    {
        public static bool TryResolveWorldTrackerFromEe(
            Pose worldEe,
            UmiMarkerCalibrationRecord calibration,
            out Pose worldTracker)
        {
            worldTracker = default;
            if (calibration == null ||
                !UmiMarkerCalibrationStore.IsSupportedRole(calibration.TrackerRole) ||
                !MarkerBoardCalibrationPoseUtility.Finite(worldEe) ||
                !MarkerBoardCalibrationPoseUtility.Finite(calibration.MarkerFromTracker))
            {
                return false;
            }

            worldTracker = HmdViveHandEyeSolver.Compose(worldEe, calibration.MarkerFromTracker);
            return MarkerBoardCalibrationPoseUtility.Finite(worldTracker);
        }

        public static bool TryResolveWorldEe(
            ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment,
            UmiMarkerCalibrationRecord calibration,
            out Pose worldEe)
        {
            worldEe = default;
            return alignment != null && frame != null && frame.StreamId == alignment.StreamId &&
                frame.Origin == alignment.Origin &&
                TryResolveWorldEeWithWorldFromSteamVr(frame, alignment.WorldFromSteamVr, calibration, out worldEe);
        }

        public static bool TryResolveWorldEeWithWorldFromSteamVr(
            ViveTrackerStatusFrame frame,
            Pose worldFromSteamVr,
            UmiMarkerCalibrationRecord calibration,
            out Pose worldEe)
        {
            worldEe = default;
            if (frame == null || calibration == null ||
                !UmiMarkerCalibrationStore.IsSupportedRole(calibration.TrackerRole) ||
                string.IsNullOrWhiteSpace(calibration.TrackerSerial) ||
                !frame.Roles.TryGetValue(calibration.TrackerSerial, out var role) ||
                role != calibration.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(calibration.TrackerSerial, out var rawTracker) ||
                !MarkerBoardCalibrationPoseUtility.Finite(worldFromSteamVr) ||
                !MarkerBoardCalibrationPoseUtility.Finite(calibration.TrackerFromMarker))
            {
                return false;
            }

            var steamVrTracker = ViveTrackerStatusFrame.ToUnityPose(rawTracker);
            if (!MarkerBoardCalibrationPoseUtility.Finite(steamVrTracker))
            {
                return false;
            }

            var worldTracker = HmdViveHandEyeSolver.Compose(worldFromSteamVr, steamVrTracker);
            worldEe = HmdViveHandEyeSolver.Compose(worldTracker, calibration.TrackerFromMarker);
            return MarkerBoardCalibrationPoseUtility.Finite(worldEe);
        }
    }
}
