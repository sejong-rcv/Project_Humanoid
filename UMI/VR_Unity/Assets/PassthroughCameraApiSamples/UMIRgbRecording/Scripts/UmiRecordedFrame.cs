using System;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.RealTrajectorySend;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordedFrame
    {
        public int Index { get; }
        public long CameraUtcTicks { get; }
        public long ObservedUtcTicks { get; }
        public sbyte[] Rgba { get; }
        public UmiEePoseMatch Poses { get; }
        public Pose? CameraPose { get; }

        public UmiRecordedFrame(int index, long cameraUtcTicks, long observedUtcTicks,
            sbyte[] rgba, UmiEePoseMatch poses, Pose? cameraPose = null)
        {
            Index = index;
            CameraUtcTicks = cameraUtcTicks;
            ObservedUtcTicks = observedUtcTicks;
            Rgba = rgba;
            Poses = poses;
            CameraPose = cameraPose;
        }

        public JObject ToJson(long firstCameraUtcTicks) => new JObject
        {
            ["frame_index"] = Index,
            ["video_pts_us"] = (CameraUtcTicks - firstCameraUtcTicks) / 10,
            ["camera_timestamp_unix_us"] = (CameraUtcTicks - DateTime.UnixEpoch.Ticks) / 10,
            ["observed_timestamp_unix_us"] = (ObservedUtcTicks - DateTime.UnixEpoch.Ticks) / 10,
            ["pose_valid"] = Poses?.Left.HasValue == true && Poses.Right.HasValue,
            ["left_ee"] = WritePose(Poses?.Left),
            ["right_ee"] = WritePose(Poses?.Right),
            ["camera_pose_valid"] = CameraPose.HasValue,
            ["camera_pose"] = WritePose(CameraPose),
            ["pose_before_unix_us"] = Poses == null ? JValue.CreateNull() : new JValue((Poses.BeforeTicks - DateTime.UnixEpoch.Ticks) / 10),
            ["pose_after_unix_us"] = Poses == null ? JValue.CreateNull() : new JValue((Poses.AfterTicks - DateTime.UnixEpoch.Ticks) / 10),
            ["pose_before_sequence"] = Poses == null ? JValue.CreateNull() : new JValue(Poses.BeforeSequence),
            ["pose_after_sequence"] = Poses == null ? JValue.CreateNull() : new JValue(Poses.AfterSequence),
            ["pose_interpolation_fraction"] = Poses == null ? JValue.CreateNull() : new JValue(Poses.Fraction)
        };

        private static JToken WritePose(Pose? pose)
        {
            if (!pose.HasValue) return JValue.CreateNull();
            var value = pose.Value;
            var converted = RealTrajectorySendControllerPoseService.UnityRobotBasePoseToUrdfPose(
                new PoseValue(value.position, value.rotation));
            var p = converted.position;
            var q = converted.rotation;
            return new JObject
            {
                ["position_m"] = new JArray(p.x, p.y, p.z),
                ["quaternion_xyzw"] = new JArray(q.x, q.y, q.z, q.w)
            };
        }
    }
}
