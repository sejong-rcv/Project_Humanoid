using System;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.UMIRgbRecording;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckRgbCameraPose()
    {
        var marker = new Pose(new Vector3(10f, -4f, 3f), Quaternion.Euler(0f, 90f, 0f));
        var worldCamera = new Pose(marker.position + marker.rotation * new Vector3(1f, 2f, 3f),
            marker.rotation * Quaternion.Euler(0f, 90f, 0f));
        var captured = UmiRecordingCameraPose.InMarker(worldCamera, marker);
        Require(captured.HasValue && Vector3.Distance(captured.Value.position, new Vector3(1f, 2f, 3f)) < 1e-5f &&
                Quaternion.Angle(captured.Value.rotation, Quaternion.Euler(0f, 90f, 0f)) < 0.001f,
            "Image-time camera pose uses the inverse translated/rotated marker transform");
        var at = DateTime.UnixEpoch.Ticks + TimeSpan.TicksPerSecond;
        var frame = new UmiRecordedFrame(12, at, at + 100, new sbyte[4], null, captured);
        worldCamera = Pose.identity;
        var row = frame.ToJson(at - 333330);
        System.IO.File.WriteAllText("UmiRgbRecordingEvidence/frame-camera-synthetic.json", row.ToString());
        var camera = row["camera_pose"];
        var position = camera["position_m"];
        Require((bool)row["camera_pose_valid"] && !(bool)row["pose_valid"] &&
                (int)row["frame_index"] == 12 && (long)row["video_pts_us"] == 33333 &&
                Vector3.Distance(new Vector3((float)position[0], (float)position[1], (float)position[2]),
                    new Vector3(3f, -1f, 2f)) < 1e-5f &&
                Math.Abs((float)camera["quaternion_xyzw"][2] + Mathf.Sqrt(0.5f)) < 1e-5f &&
                Math.Abs((float)camera["quaternion_xyzw"][3] - Mathf.Sqrt(0.5f)) < 1e-5f,
            "Camera snapshot stays on its video row in FLU metres/xyzw even when EE tracking is missing");
        foreach (var invalid in new[] { default(Pose), new Pose(new Vector3(float.NaN, 0f, 0f), Quaternion.identity) })
            Require(!UmiRecordingCameraPose.InMarker(invalid, marker).HasValue,
                "Unavailable/non-finite SDK camera pose is rejected instead of becoming an origin measurement");
        var absent = new UmiRecordedFrame(13, at + 333330, at, new sbyte[4], null).ToJson(at);
        Require(!(bool)absent["camera_pose_valid"] && absent["camera_pose"].Type == JTokenType.Null,
            "Unavailable camera pose has explicit null data and validity independent of EE");
    }
}
