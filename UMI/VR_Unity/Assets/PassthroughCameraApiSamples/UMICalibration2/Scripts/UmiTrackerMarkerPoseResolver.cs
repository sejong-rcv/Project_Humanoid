using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration2
{
    public static class UmiTrackerMarkerPoseResolver
    {
        public static bool TryResolveWorldTrackerFromEe(
            Pose worldEe,
            UmiTrackerMarkerCalibrationRecord calibration,
            out Pose worldTracker)
        {
            worldTracker = default;
            if (calibration == null ||
                !UmiTrackerMarkerCalibrationStore.IsSupportedRole(calibration.TrackerRole) ||
                !TrackerMarkerPoseUtility.Finite(worldEe) ||
                !TrackerMarkerPoseUtility.Finite(calibration.MarkerFromTracker))
            {
                return false;
            }

            worldTracker = HmdViveHandEyeSolver.Compose(worldEe, calibration.MarkerFromTracker);
            return TrackerMarkerPoseUtility.Finite(worldTracker);
        }

        public static bool TryResolveWorldEe(
            ViveTrackerStatusFrame frame,
            TrackerMarkerRuntimeAlignment.Snapshot alignment,
            UmiTrackerMarkerCalibrationRecord calibration,
            out Pose worldEe)
        {
            worldEe = default;
            if (frame == null || alignment == null || calibration == null ||
                !UmiTrackerMarkerCalibrationStore.IsSupportedRole(calibration.TrackerRole) ||
                string.IsNullOrWhiteSpace(calibration.TrackerSerial) ||
                frame.StreamId != alignment.StreamId || frame.Origin != alignment.Origin ||
                !frame.Roles.TryGetValue(calibration.TrackerSerial, out var role) ||
                role != calibration.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(calibration.TrackerSerial, out var rawTracker) ||
                !TrackerMarkerPoseUtility.Finite(calibration.TrackerFromMarker))
            {
                return false;
            }

            var steamVrTracker = ViveTrackerStatusFrame.ToUnityPose(rawTracker);
            if (!TrackerMarkerPoseUtility.Finite(steamVrTracker))
            {
                return false;
            }

            var worldTracker = HmdViveHandEyeSolver.Compose(alignment.WorldFromSteamVr, steamVrTracker);
            worldEe = HmdViveHandEyeSolver.Compose(worldTracker, calibration.TrackerFromMarker);
            return TrackerMarkerPoseUtility.Finite(worldEe);
        }
    }
}
