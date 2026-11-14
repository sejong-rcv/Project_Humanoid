using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public static class UmiRecordingCameraPose
    {
        public static Pose? InMarker(Pose worldCamera, Pose worldMarker)
        {
            if (!MarkerBoardCalibrationPoseUtility.Finite(worldCamera) ||
                !MarkerBoardCalibrationPoseUtility.Finite(worldMarker)) return null;
            return HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(worldMarker), worldCamera);
        }
    }
}
