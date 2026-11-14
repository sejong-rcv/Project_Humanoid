using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEditor;
using UnityEngine;

public static class MarkerBoardCalibrationCaptureChecks
{
    private const string Output = "Temp/MarkerBoardCalibrationCaptureChecks";
    private const string Serial = "CAPTURE-BOARD";

    [InitializeOnLoadMethod]
    private static void RunRequested()
    {
        if (File.Exists(Output + "/run.request")) EditorApplication.delayCall += Verify;
    }

    [MenuItem("Tools/MarkerBoard Calibration/Verify capture diagnostics")]
    public static void Verify()
    {
        Directory.CreateDirectory(Output);
        File.Delete(Output + "/run.request");
        var root = Path.Combine(Output, "fixture-" + Guid.NewGuid().ToString("N"));
        try
        {
            var failed = Fixture(false);
            Require(!failed.Solve() && failed.Result == null, "Identical board orientations must remain unsolved");
            var path = MarkerBoardCalibrationStore.SaveCapture(root, Serial, failed.StreamId,
                failed.Origin, failed.Samples, failed.Message);
            var data = JObject.Parse(File.ReadAllText(path));
            var first = data["samples"][0];
            Require((int)data["sample_count"] == 16 && data["samples"].Count() == 16 &&
                (string)data["tracker_serial"] == Serial && (long)first["camera_sequence"] == 0 &&
                (long)first["tracker_sequence"] == 2 && (string)first["camera_timestamp"] == "capture-fixture-0",
                "Unsolved capture retains every pose pair and its acquisition identifiers on disk");
            for (var i = 0; i < failed.SampleCount; i++)
                Require(MarkerBoardCalibrationChecks.PoseNear(ReadPose(data["samples"][i]["T_Quest_Marker"]),
                            failed.Samples[i].Marker) &&
                        MarkerBoardCalibrationChecks.PoseNear(ReadPose(data["samples"][i]["T_SteamVrUnity_WorldAnker"]),
                            failed.Samples[i].WorldAnker), "Every recorded marker and tracker pose round-trips unchanged");
            Require(!MarkerBoardCalibrationStore.LoadLatestMount(root, out _, out _),
                "Diagnostic snapshots cannot be loaded as a valid mount calibration");

            var handheld = Fixture(true);
            Require(handheld.Solve(), "Millimeter / subdegree handheld measurement jitter solves: " + handheld.Message);
            var expected = new Pose(new Vector3(0.07f, -0.035f, 0.09f), Quaternion.Euler(17f, -23f, 12f));
            Require(MarkerBoardCalibrationChecks.PoseNear(handheld.Result.MarkerFromWorldAnker, expected, 0.01f, 1f),
                "Handheld jitter recovers the known rigid mount within 10 mm / 1 degree");
            var mountPath = handheld.Save(root);
            var mountBytes = File.ReadAllBytes(mountPath);
            var secondPath = MarkerBoardCalibrationStore.SaveCapture(root, Serial, handheld.StreamId,
                handheld.Origin, handheld.Samples, handheld.Message);
            Require(path != secondPath && File.Exists(path) &&
                Convert.ToBase64String(File.ReadAllBytes(mountPath)) == Convert.ToBase64String(mountBytes) &&
                MarkerBoardCalibrationStore.LoadLatestMount(root, out var mount, out _) &&
                MarkerBoardCalibrationChecks.PoseNear(mount.MarkerFromWorldAnker, handheld.Result.MarkerFromWorldAnker),
                "Further capture snapshots preserve earlier recordings and the saved mount");
            MarkerBoardCalibrationRobustSolverChecks.Verify();
            File.WriteAllText(Output + "/results.txt",
                "PASS failed-capture persistence, metadata, calibration isolation, handheld jitter, existing mount preservation.\n" +
                "PASS existing robust solver suite. Synthetic Editor verification only.\n");
        }
        catch (Exception error)
        {
            File.WriteAllText(Output + "/results.txt", "FAIL " + error);
            Debug.LogException(error);
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static MarkerBoardCalibrationSession Fixture(bool varied)
    {
        var session = new MarkerBoardCalibrationSession();
        session.Select(Serial);
        var x = new Pose(new Vector3(0.07f, -0.035f, 0.09f), Quaternion.Euler(17f, -23f, 12f));
        var y = new Pose(new Vector3(1.1f, 0.24f, -0.8f), Quaternion.Euler(-5f, 38f, 7f));
        for (var i = 0; i < 16; i++)
        {
            var marker = MarkerBoardCalibrationChecks.DiversePose(varied ? i : 0);
            var tracker = MarkerBoardCalibrationChecks.Compose(
                MarkerBoardCalibrationChecks.Compose(MarkerBoardCalibrationChecks.Inverse(y), marker), x);
            if (varied)
            {
                marker.position += new Vector3(Mathf.Sin(i), Mathf.Cos(i), Mathf.Sin(2 * i)) * 0.003f;
                marker.rotation *= Quaternion.Euler(0.4f * Mathf.Sin(i), 0.4f * Mathf.Cos(i), 0.2f * Mathf.Sin(2 * i));
            }
            var now = 1d + i * 0.2d;
            session.Observe(Frame(tracker, 2 * i + 1), null, now - 0.02d);
            var camera = new Pose(new Vector3(i * 0.03f, 1.5f, -0.3f), Quaternion.Euler(i, -2 * i, 3 * i));
            session.Observe(Frame(tracker, 2 * i + 2),
                new MarkerBoardCalibrationObservation(marker, camera, i, now, "capture-fixture-" + i), now);
            session.BeginCapture(now);
        }
        return session;
    }

    private static ViveTrackerStatusFrame Frame(Pose pose, long sequence)
    {
        var p = pose.position;
        var q = pose.rotation;
        return ViveTrackerStatusFrame.Parse(new JObject
        {
            ["schema_version"] = 2, ["stream_id"] = "capture-check", ["sequence"] = sequence,
            ["trackers"] = new JObject { [Serial] = new JObject
            {
                ["role"] = "WorldAnker", ["state"] = "OK",
                ["position_m"] = new JArray(p.x, p.y, -p.z),
                ["quaternion_xyzw"] = new JArray(-q.x, -q.y, q.z, q.w)
            } }
        }.ToString());
    }

    private static Pose ReadPose(JToken token)
    {
        var p = token["position_m"];
        var q = token["quaternion_xyzw"];
        return new Pose(new Vector3((float)p[0], (float)p[1], (float)p[2]),
            new Quaternion((float)q[0], (float)q[1], (float)q[2], (float)q[3]));
    }

    private static void Require(bool value, string message)
    {
        if (!value) throw new InvalidOperationException(message);
    }
}
