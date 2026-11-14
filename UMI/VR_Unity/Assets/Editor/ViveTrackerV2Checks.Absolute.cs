using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

public static partial class ViveTrackerV2Checks
{
    private static void CheckAbsoluteCalibration()
    {
        var expectedPose = new Pose(new Vector3(3.1f, -0.7f, 4.1f), Quaternion.Euler(25, -40, 65));
        var packet = AbsolutePacket(expectedPose, 1);
        var frame = Parse(packet);
        Require(!frame.IsRelative && frame.Origin == "standing" &&
            MarkerBoardCalibrationChecks.PoseNear(ViveTrackerStatusFrame.ToUnityPose(
                frame.SteamVrPoses[ReferenceSerial]), expectedPose),
            "Absolute v2 without relative metadata preserves the original nonidentity SteamVR pose");
        packet["origin"] = "seated";
        Require(Parse(packet).Origin == "seated", "Absolute v2 preserves an explicit tracking origin");

        var mount = new Pose(new Vector3(0.07f, -0.035f, 0.09f), Quaternion.Euler(17, -23, 12));
        var world = new Pose(new Vector3(1.1f, 0.24f, -0.8f), Quaternion.Euler(-5, 38, 7));
        var session = new MarkerBoardCalibrationSession();
        session.Select(ReferenceSerial);
        for (var i = 0; i < 16; i++)
        {
            var marker = MarkerBoardCalibrationChecks.DiversePose(i);
            var tracker = MarkerBoardCalibrationChecks.Compose(
                MarkerBoardCalibrationChecks.Compose(MarkerBoardCalibrationChecks.Inverse(world), marker), mount);
            var now = 1d + i * 0.2d;
            session.Observe(Parse(AbsolutePacket(tracker, 2 * i + 1)), null, now - 0.02d);
            var camera = new Pose(new Vector3(i * 0.01f, 1.5f, -0.3f), Quaternion.Euler(i, -2 * i, 3 * i));
            var observation = new MarkerBoardCalibrationObservation(marker, camera, i, now, "absolute-v2-fixture");
            session.Observe(Parse(AbsolutePacket(tracker, 2 * i + 2)), observation, now);
            session.BeginCapture(now);
        }
        Require(session.SampleCount == 16 && session.Solve(),
            "Marker Board Calibration captures and solves original poses from absolute v2: " + session.Message);
        Require(MarkerBoardCalibrationChecks.PoseNear(session.Result.MarkerFromWorldAnker, mount, 0.0001f, 0.05f),
            "Absolute v2 Marker Board Calibration recovers the known rigid mount");
    }

    private static JObject AbsolutePacket(Pose unityPose, long sequence)
    {
        var packet = Packet();
        packet.Remove("relative_to");
        packet.Remove("relative_reference_serial");
        packet["sequence"] = sequence;
        var p = unityPose.position;
        var q = unityPose.rotation;
        packet["trackers"][ReferenceSerial]["position_m"] = new JArray(p.x, p.y, -p.z);
        packet["trackers"][ReferenceSerial]["quaternion_xyzw"] = new JArray(-q.x, -q.y, q.z, q.w);
        return packet;
    }
}
