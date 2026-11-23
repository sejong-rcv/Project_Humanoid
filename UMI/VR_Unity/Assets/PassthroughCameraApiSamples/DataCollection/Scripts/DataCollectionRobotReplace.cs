using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    internal sealed class DataCollectionRobotReplace
    {
        private readonly string m_placementRoot;
        public bool IsEnabled { get; private set; }
        public bool HasGoal { get; private set; }

        public DataCollectionRobotReplace(string placementRoot)
        {
            m_placementRoot = placementRoot;
        }

        public void Start()
        {
            IsEnabled = true;
            ClearGoal();
        }

        public void ClearGoal() => HasGoal = false;

        public bool TryFollow(ViveTrackerStatusFrame frame,
            CoordinateCalibrationRuntimeAlignment.Snapshot alignment, Pose worldFromSteamVr, out Pose goal)
        {
            goal = default;
            ClearGoal();
            if (!IsEnabled || frame == null || alignment == null ||
                frame.StreamId != alignment.StreamId || frame.Origin != alignment.Origin ||
                !TryGetGoalPose(frame, out var raw)) return false;
            goal = HmdViveHandEyeSolver.Compose(worldFromSteamVr, ViveTrackerStatusFrame.ToUnityPose(raw));
            HasGoal = MarkerBoardCalibrationPoseUtility.Finite(goal);
            return HasGoal;
        }

        public static bool TryGetGoalPose(ViveTrackerStatusFrame frame, out Pose steamVrGoal)
        {
            steamVrGoal = default;
            if (frame == null) return false;
            string serial = null;
            foreach (var entry in frame.Roles)
            {
                if (entry.Value != "Goal") continue;
                if (serial != null) return false;
                serial = entry.Key;
            }
            return serial != null && frame.SteamVrPoses.TryGetValue(serial, out steamVrGoal);
        }

        public void SaveAndStop(Pose worldMarker, Pose worldPelvis, float pelvisHeightTrimMeters)
        {
            var markerFromPelvis = HmdViveHandEyeSolver.Compose(
                HmdViveHandEyeSolver.Inverse(worldMarker), worldPelvis);
            DataCollectionRobotPlacementStore.Save(m_placementRoot, markerFromPelvis, pelvisHeightTrimMeters);
            IsEnabled = false;
            ClearGoal();
        }
    }
}
