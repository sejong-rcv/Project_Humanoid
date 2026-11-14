using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.UMIRgbRecording;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private const string RgbEvidence = "UmiRgbRecordingEvidence";

    [MenuItem("Tools/UMI RGB Recording/Verify Scene")]
    public static void VerifyUmiRgbRecording()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            Debug.LogError("Stop Play Mode before UMI RGB Recording checks");
            return;
        }
        Directory.CreateDirectory(Output);
        Directory.CreateDirectory(RgbEvidence);
        Report.Clear();
        s_failures = 0;
        Section("new recording scene", UmiRgbRecordingSceneBuilder.PrepareScene);
        Section("3 second countdown and cancellation", CheckRgbCountdown);
        Section("camera frame freshness", CheckRgbFrameClock);
        Section("bounded queue retry and stop drain", CheckRgbQueue);
        Section("camera-time EE interpolation and gaps", CheckRgbPoseHistory);
        Section("frame trajectory contract", CheckRgbFrameRecord);
        Section("image-time camera pose trajectory", CheckRgbCameraPose);
        Section("new scene integration and rendered states", CheckRgbRecordingUi);
        Section("live tracker mesh and EE axes", CheckRgbRecordingVisualization);
        Report.AppendLine(s_failures == 0 ? "PASS ALL; synthetic Editor checks only" : $"FAIL TOTAL {s_failures}");
        File.WriteAllText(RgbEvidence + "/results.txt", Report.ToString());
        foreach (var capture in Directory.GetFiles(Output, "umi_rgb_*.png"))
            File.Copy(capture, Path.Combine(RgbEvidence, Path.GetFileName(capture)), true);
        Debug.Log(Report.ToString());
    }

    [MenuItem("Tools/UMI RGB Recording/Build Android APK")]
    public static void VerifyRgbAndBuild()
    {
        VerifyUmiRgbRecording();
        if (s_failures == 0) BuildApk();
    }

    private static void CheckRgbCountdown()
    {
        var clock = new UmiRecordingCountdown();
        clock.Begin(10d);
        var at = new[] { 10d, 10.99d, 11d, 12d, 12.999d };
        var expected = new[] { 3, 3, 2, 1, 1 };
        for (var i = 0; i < at.Length; i++)
            Require(clock.Remaining(at[i]) == expected[i] && !clock.TakeStart(at[i]),
                $"Countdown at {at[i]} shows {expected[i]} and does not start early");
        Require(clock.TakeStart(13d) && !clock.TakeStart(13d), "Recording starts once at exactly 3 seconds");
        clock.Begin(20d);
        clock.Cancel();
        Require(!clock.IsPending && !clock.TakeStart(30d), "Y cancellation prevents a later delayed start");
    }

    private static void CheckRgbPoseHistory()
    {
        var history = new UmiEePoseHistory();
        var at = DateTime.UnixEpoch.Ticks + TimeSpan.TicksPerSecond;
        history.Add(new UmiEePoseSample(at, 10, new Pose(Vector3.zero, Quaternion.identity),
            new Pose(Vector3.right * 10f, Quaternion.identity)));
        history.Add(new UmiEePoseSample(at + 400000, 12,
            new Pose(Vector3.right * 2f, Quaternion.Euler(0f, 80f, 0f)),
            new Pose(Vector3.right * 14f, Quaternion.identity)));
        var match = history.Match(at + 100000);
        Require(match != null && Vector3.Distance(match.Left.Value.position, Vector3.right * 0.5f) < 1e-5f &&
                Quaternion.Angle(match.Left.Value.rotation, Quaternion.Euler(0f, 20f, 0f)) < 0.001f &&
                Vector3.Distance(match.Right.Value.position, Vector3.right * 11f) < 1e-5f &&
                match.BeforeSequence == 10 && match.AfterSequence == 12 && Math.Abs(match.Fraction - 0.25d) < 1e-8,
            "Camera timestamp interpolates both positions and rotation using bracketing VIVE receive samples");
        Require(history.Match(at - 1) == null && history.Match(at + 400001) == null,
            "Frames outside pose history never reuse a held pose");
        history.Add(new UmiEePoseSample(at + 600000, 13, null, new Pose(Vector3.zero, Quaternion.identity)));
        var missing = history.Match(at + 500000);
        Require(missing.Left == null && missing.Right.HasValue, "Missing left tracker marks only left EE invalid");
        history.Add(new UmiEePoseSample(at + 2000000, 14, new Pose(Vector3.one, Quaternion.identity), null));
        Require(history.Match(at + 1000000) == null, "A sample gap over 100 ms has no synchronized EE pose");
    }

    private static void CheckRgbFrameClock()
    {
        var clock = new UmiRecordingFrameClock(1000, 10d);
        Require(!clock.TryAccept(999, 10.1d) && clock.TryAccept(1000, 10.2d),
            "Only camera exposures at or after recording start are accepted");
        Require(!clock.TryAccept(1000, 11d) && !clock.IsStalled(11.199d) && clock.IsStalled(11.2d),
            "Repeated camera frame cannot hide a 1 second camera stall");
        Require(clock.TryAccept(1001, 11.3d) && !clock.IsStalled(12d),
            "A new camera exposure refreshes the active recording timeout");
    }

    private static void CheckRgbFrameRecord()
    {
        var at = DateTime.UnixEpoch.Ticks + TimeSpan.TicksPerSecond;
        var history = new UmiEePoseHistory();
        history.Add(new UmiEePoseSample(at, 5, new Pose(new Vector3(1f, 2f, 3f), Quaternion.identity),
            new Pose(new Vector3(-1f, -2f, -3f), Quaternion.Euler(0f, 90f, 0f))));
        var frame = new UmiRecordedFrame(7, at, at + 10000, new sbyte[4], history.Match(at));
        var parsed = JObject.Parse(frame.ToJson(at - 333330).ToString());
        Require((int)parsed["frame_index"] == 7 && (long)parsed["video_pts_us"] == 33333 &&
                (long)parsed["camera_timestamp_unix_us"] == 1000000 && (bool)parsed["pose_valid"] &&
                JToken.DeepEquals(parsed["left_ee"]["position_m"], new JArray(3f, -1f, 2f)) &&
                JToken.DeepEquals(parsed["right_ee"]["position_m"], new JArray(-3f, 1f, -2f)),
            "Serialized video PTS and camera timestamp preserve index, FLU meters and hand identity");
        Require(Math.Abs((float)parsed["right_ee"]["quaternion_xyzw"][2] + Mathf.Sqrt(0.5f)) < 1e-5f &&
                Math.Abs((float)parsed["right_ee"]["quaternion_xyzw"][3] - Mathf.Sqrt(0.5f)) < 1e-5f,
            "Saved xyzw rotation converts Unity +Y to FLU -Z");
        var invalid = new UmiRecordedFrame(8, at + 333330, at + 350000, new sbyte[4], null).ToJson(at);
        Require(!(bool)invalid["pose_valid"] && invalid["left_ee"].Type == JTokenType.Null &&
                invalid["right_ee"].Type == JTokenType.Null, "Tracking gaps retain a video row with explicit null EE poses");
    }

    private static void CheckRgbRecordingUi()
    {
        Require(EditorBuildSettings.scenes.Count(entry => entry.enabled && entry.path == UmiRgbRecordingSceneBuilder.ScenePath) == 1,
            "New scene is enabled once and is discoverable in StartScene");
        var scene = EditorSceneManager.OpenScene(UmiRgbRecordingSceneBuilder.ScenePath, OpenSceneMode.Additive);
        try
        {
            var roots = scene.GetRootGameObjects();
            Require(roots.SelectMany(root => root.GetComponentsInChildren<UmiRgbRecordingManager>(true)).Count() == 1 &&
                    !roots.SelectMany(root => root.GetComponentsInChildren<HmdViveCalibrationManager>(true)).Any(),
                "Scene contains its recording manager and no template calibration manager");
            var head = roots.SelectMany(root => root.GetComponentsInChildren<Transform>(true))
                .First(item => item.name == "CenterEyeAnchor");
            var view = new UmiRecordingView(head);
            foreach (var item in Get<GameObject>(view, "m_root").GetComponentsInChildren<Transform>(true))
                item.gameObject.layer = 31;
            foreach (var number in new[] { 3, 2, 1 })
            {
                view.Countdown(number);
                CaptureRecordingUi(head, "umi_rgb_countdown_" + number);
            }
            view.Show("REC  90 frames / 30 Hz target\nBoth calibrated UMI EE poses ready\nLeft Y: stop", new Color(1f, 0.5f, 0.4f));
            CaptureRecordingUi(head, "umi_rgb_recording");
            view.Show("Saved 90 frames\n20261113_120000_000_example\nLeft X: new recording", Color.white);
            CaptureRecordingUi(head, "umi_rgb_saved");
            var states = new[]
            {
                ("ready", "UMI RGB RECORDING\nBoth calibrated UMI EE poses ready\nLeft X: start   Left Y: stop"),
                ("waiting_camera", "UMI RGB RECORDING\nWaiting for left RGB camera\nLeft X: start   Left Y: stop"),
                ("waiting_calibration", "UMI RGB RECORDING\nApply Coordinate Calibration first\nLeft X: start   Left Y: stop"),
                ("cancelled", "Cancelled\nLeft X: start"),
                ("saving", "Saving MP4 and EE trajectory..."),
                ("failed", "Stopped: Left RGB camera stopped or no new frame for 1 second\nCheck camera / trackers. Left X: retry")
            };
            foreach (var state in states)
            {
                view.Show(state.Item2, state.Item1 == "failed" ? new Color(1f, 0.6f, 0.4f) : Color.white);
                CaptureRecordingUi(head, "umi_rgb_" + state.Item1);
            }
        }
        finally { EditorSceneManager.CloseScene(scene, true); }
    }

    private static void CaptureRecordingUi(Transform head, string name)
    {
        var host = new GameObject("UmiRecordingCheckCamera");
        UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(host, head.gameObject.scene);
        var camera = host.AddComponent<Camera>();
        camera.transform.SetPositionAndRotation(head.position, head.rotation);
        camera.cullingMask = 1 << 31;
        camera.fieldOfView = 70f;
        camera.nearClipPlane = 0.01f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.12f, 0.15f, 0.18f, 1f);
        camera.stereoTargetEye = StereoTargetEyeMask.None;
        var texture = new RenderTexture(1920, 1080, 24);
        var pixels = new Texture2D(1920, 1080, TextureFormat.RGB24, false);
        var previous = RenderTexture.active;
        try
        {
            Canvas.ForceUpdateCanvases();
            camera.targetTexture = texture;
            camera.Render();
            RenderTexture.active = texture;
            pixels.ReadPixels(new Rect(0, 0, 1920, 1080), 0, 0);
            pixels.Apply();
            File.WriteAllBytes(Output + "/" + name + ".png", pixels.EncodeToPNG());
        }
        finally
        {
            RenderTexture.active = previous;
            texture.Release();
            UnityEngine.Object.DestroyImmediate(pixels);
            UnityEngine.Object.DestroyImmediate(texture);
            UnityEngine.Object.DestroyImmediate(host);
        }
    }
}
