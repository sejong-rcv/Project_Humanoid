using PassthroughCameraSamples.CoordinateCalibration;
using System;
using System.IO;
using System.Reflection;
using System.Text;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEditor;
using UnityEngine;

public static partial class ViveTrackerV2Checks
{
    private const string Output = "Temp/ViveTrackerV2Checks";
    private const string ReferenceSerial = "V2-ANKER";
    private static readonly StringBuilder Report = new StringBuilder();

    [InitializeOnLoadMethod]
    private static void RunRequested()
    {
        if (File.Exists(Output + "/run.request")) EditorApplication.delayCall += Run;
    }

    [MenuItem("Tools/Data Collection/Verify VIVE v2")]
    public static void Run()
    {
        Directory.CreateDirectory(Output);
        File.Delete(Output + "/run.request");
        Report.Clear();
        try
        {
            Require(!EditorApplication.isPlayingOrWillChangePlaymode && !EditorUtility.scriptCompilationFailed,
                "Editor compilation outside Play Mode");
            CheckParsing();
            CheckAbsoluteCalibration();
            CheckRelativeCalibration();
            foreach (var name in new[] { "CheckCalibrationSession", "CheckPersistence", "CheckAlignment" })
            {
                typeof(MarkerBoardCalibrationChecks).GetMethod(name,
                    BindingFlags.Static | BindingFlags.NonPublic).Invoke(null, null);
                Report.AppendLine("PASS existing v1 regression: " + name);
            }
            CheckReceiver();
            CheckLiveReceiver();
            Report.AppendLine("PASS ALL; Editor checks only, no APK or physical Quest verification.");
        }
        catch (Exception error)
        {
            Report.AppendLine("FAIL " + error);
            Debug.LogException(error);
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("VIVE v2 checks finished");
            File.WriteAllText(Output + "/results.txt", Report.ToString());
            Debug.Log(Report.ToString());
        }
    }

    private static void CheckParsing()
    {
        var data = Packet();
        var frame = Parse(data);
        Require(frame.SteamVrPoses.Count == 2 && frame.Roles["V2-UMI"] == "RightUMI" &&
            frame.Trackers[ReferenceSerial] == "OK", "v2 state-only payload exposes valid serial-keyed poses");
        var pose = ViveTrackerStatusFrame.ToUnityPose(frame.SteamVrPoses["V2-UMI"]);
        Require(Vector3.Distance(pose.position, new Vector3(0.2f, 0.3f, 0.4f)) < 0.00001f,
            "v2 relative pose uses the same SteamVR-to-Unity basis exactly once");

        data["trackers"]["V2-UMI"] = new JObject { ["role"] = "RightUMI", ["state"] = "DISCONNECTED" };
        frame = Parse(data);
        Require(!frame.SteamVrPoses.ContainsKey("V2-UMI") && frame.Trackers["V2-UMI"] == "DISCONNECTED",
            "Non-OK v2 tracker retains status without exposing a pose");
        data = Packet();
        data["trackers"][ReferenceSerial]["state"] = "INVALID";
        Require(Parse(data).SteamVrPoses.Count == 0, "Unavailable reference hides all relative poses");

        var invalid = new[] { Packet(), Packet(), Packet(), Packet(), Packet() };
        invalid[0]["schema_version"] = 3;
        invalid[1].Remove("relative_to");
        invalid[2]["relative_reference_serial"] = "MISSING";
        invalid[3]["trackers"]["V2-UMI"]["position_m"] = new JArray(0, 1);
        invalid[4]["trackers"]["V2-UMI"]["quaternion_xyzw"] = new JArray(0, 0, 0, 0);
        foreach (var item in invalid)
        {
            var rejected = false;
            try { Parse(item); }
            catch (FormatException) { rejected = true; }
            Require(rejected, "Reject malformed v2 schema, reference or valid-pose data");
        }

        var legacy = new JObject
        {
            ["schema_version"] = 1, ["stream_id"] = "legacy", ["sequence"] = 0,
            ["trackers"] = new JObject { ["V1"] = new JObject
            {
                ["connected"] = true, ["pose_valid"] = true, ["tracking_state"] = "OK",
                ["position_m"] = new JArray(1, 2, 3), ["quaternion_xyzw"] = new JArray(0, 0, 0, 1)
            } }
        };
        Require(Parse(legacy).Origin == "standing" && Parse(legacy).SteamVrPoses["V1"].position.z == 3,
            "v1 remains compatible with existing absolute-pose calibration inputs");

        frame = Parse(Packet());
        Require(CoordinateCalibrationRuntimeAlignment.Publish(Pose.identity, Pose.identity, frame.StreamId, frame.Origin),
            "Publish a relative-frame calibration session");
        var changed = Packet("OTHER-ANKER");
        CoordinateCalibrationRuntimeAlignment.ObserveStream(Parse(changed));
        Require(!CoordinateCalibrationRuntimeAlignment.TryGet(out _),
            "Changing reference serial invalidates calibration within the same stream");
    }

    private static void CheckRelativeCalibration()
    {
        var root = Path.Combine(Output, "mount-" + Guid.NewGuid().ToString("N"));
        try
        {
            var mount = new Pose(new Vector3(0.04f, 0.02f, -0.06f), Quaternion.Euler(12, -8, 17));
            MarkerBoardCalibrationStore.SaveMount(root, new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = mount, QuestFromSteamVr = Pose.identity,
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f,
                MaxPositionErrorMeters = 0.002f, MaxRotationErrorDegrees = 0.2f, ExcitationRatio = 0.3d
            }, ReferenceSerial, "mount-stream", "standing",
                new[] { new MarkerBoardCalibrationPosePair(Pose.identity, Pose.identity, 1, 1, "fixture") });
            var marker = new Pose(new Vector3(0.3f, 1.1f, -0.2f), Quaternion.Euler(25, 42, -19));
            var observation = new MarkerBoardCalibrationObservation(marker, Pose.identity, 1, 1d, "fixture");
            var frame = Parse(Packet());
            var alignment = new CoordinateCalibrationAlignment();
            alignment.LoadLatest(root, root);
            Require(alignment.CaptureRegistrationSample(observation, frame, 1d) && alignment.RegisterAndApply(),
                "Coordinate Calibration registers v2 using an existing rigid mount");
            var expected = new Pose(marker.position + marker.rotation * mount.position, marker.rotation * mount.rotation);
            var actual = alignment.WorldFromSteamVr.Value;
            Require(Vector3.Distance(actual.position, expected.position) < 0.0001f &&
                Quaternion.Angle(actual.rotation, expected.rotation) < 0.05f,
                "WorldAnker-relative calibration preserves full reference tilt instead of forcing gravity alignment");

            var session = new MarkerBoardCalibrationSession();
            session.Select(ReferenceSerial);
            session.Observe(frame, null, 0.95d);
            var next = Packet();
            next["sequence"] = 2;
            session.Observe(Parse(next), observation, 1d);
            session.BeginCapture(1d);
            Require(session.SampleCount == 0,
                "Marker Board Calibration cannot capture its own identity reference as absolute board motion");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static JObject Packet(string reference = ReferenceSerial) => new JObject
    {
        ["schema_version"] = 2, ["stream_id"] = "v2-fixture", ["sequence"] = 1,
        ["relative_to"] = "WorldAnker", ["relative_reference_serial"] = reference,
        ["trackers"] = new JObject
        {
            [reference] = new JObject
            {
                ["role"] = "WorldAnker", ["state"] = "OK", ["position_m"] = new JArray(0, 0, 0),
                ["quaternion_xyzw"] = new JArray(0, 0, 0, 1)
            },
            ["V2-UMI"] = new JObject
            {
                ["role"] = "RightUMI", ["state"] = "OK", ["position_m"] = new JArray(0.2, 0.3, -0.4),
                ["quaternion_xyzw"] = new JArray(0, 0, 0, 1)
            }
        }
    };

    private static ViveTrackerStatusFrame Parse(JObject packet) => ViveTrackerStatusFrame.Parse(packet.ToString());
    private static void Require(bool condition, string description)
    {
        if (!condition) throw new InvalidOperationException(description);
        Report.AppendLine("PASS " + description);
    }
}
