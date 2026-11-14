using PassthroughCameraSamples.CoordinateCalibration;
using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using System.Threading;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static class ViveTrackerVisualizationChecks
{
    private const string Output = "Temp/ViveVisualizationChecks";
    private const string ScenePath = "Assets/PassthroughCameraApiSamples/DataCollection/Data Collection.unity";
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly StringBuilder Report = new StringBuilder();

    [InitializeOnLoadMethod]
    private static void RunRequestedCheck()
    {
        if (File.Exists(Output + "/run.request")) EditorApplication.delayCall += Run;
    }

    [MenuItem("Tools/Data Collection/Verify VIVE Visualization")]
    public static void Run()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode)
        {
            UnityEngine.Debug.LogError("Run VIVE checks outside Play Mode.");
            return;
        }
        Directory.CreateDirectory(Output);
        if (File.Exists(Output + "/run.request")) File.Delete(Output + "/run.request");
        Report.Clear();
        Report.AppendLine(DateTime.UtcNow.ToString("O") + " Unity " + Application.unityVersion);
        Scene scene = default;
        DataCollectionManager manager = null;
        ViveTrackerStatusReceiver receiver = null;
        ViveTrackerVisualization visual = null;
        PublisherSocket publisher = null;
        try
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("visualization fixture started");
            Check(!EditorUtility.scriptCompilationFailed, "Original project script compilation");
            var shader = Resources.Load<Shader>("ViveTracker/ViveTrackerPreview");
            Check(shader != null && shader.isSupported && !ShaderUtil.ShaderHasError(shader), "Imported shader");
            var model = Resources.Load<GameObject>("ViveTracker/vr_tracker_vive_3_0");
            Check(model != null && model.GetComponentsInChildren<MeshFilter>().Length > 0, "Imported official model");
            foreach (var mesh in model.GetComponentsInChildren<MeshFilter>())
            {
                Report.AppendLine("Model " + mesh.name + " bounds=" + mesh.sharedMesh.bounds);
                Check(mesh.sharedMesh.bounds.size.magnitude > 0.08f && mesh.sharedMesh.bounds.size.magnitude < 0.15f,
                    "Model metre scale");
            }
            var raw = new Pose(new Vector3(1, 2, 3), Quaternion.AngleAxis(37, new Vector3(1, 2, 3).normalized));
            var converted = ViveTrackerStatusFrame.ToUnityPose(raw);
            Check(converted.position == new Vector3(1, 2, -3), "Position basis conversion");
            var point = new Vector3(0.3f, 0.5f, -0.2f);
            var rotated = raw.rotation * point;
            Check(Vector3.Distance(converted.rotation * new Vector3(point.x, point.y, -point.z),
                new Vector3(rotated.x, rotated.y, -rotated.z)) < 0.00001f, "Rotation uses same basis");

            scene = EditorSceneManager.OpenPreviewScene(ScenePath);
            var roots = scene.GetRootGameObjects();
            foreach (var renderer in roots.SelectMany(r => r.GetComponentsInChildren<Renderer>(true))) renderer.enabled = false;
            manager = roots.SelectMany(r => r.GetComponentsInChildren<DataCollectionManager>(true)).Single();
            var head = roots.SelectMany(r => r.GetComponentsInChildren<Transform>(true)).First(t => t.name == "CenterEyeAnchor");
            head.SetPositionAndRotation(new Vector3(0f, 1.6f, 0f), Quaternion.identity);
            Set(manager, "m_head", head);
            Set(manager, "m_viveTrackerEndpoint", "tcp://127.0.0.1:15556");
            Set(manager, "m_viveTrackerTimeoutSeconds", 0.35f);
            Invoke(manager, "CreateHeadLockedUi");
            publisher = new PublisherSocket();
            publisher.Options.Linger = TimeSpan.Zero;
            publisher.Bind("tcp://127.0.0.1:15556");
            Invoke(manager, "StartViveTracking");
            receiver = Get<ViveTrackerStatusReceiver>(manager, "m_viveTrackerReceiver");
            visual = Get<ViveTrackerVisualization>(manager, "m_viveTrackerVisualization");
            Check(Get<object>(manager, "m_publisher") == null, "No robot publisher started");
            var frame = new JObject
            {
                ["schema_version"] = 1, ["stream_id"] = "visual-fixture", ["sequence"] = 1,
                ["origin"] = "standing", ["trackers"] = new JObject
                {
                    ["TEST-A"] = Tracker(-0.25f), ["TEST-B"] = Tracker(0.25f)
                }
            };
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            var origin = manager.transform.Find("ViveTrackingOrigin (unaligned preview)");
            Check(origin != null && !origin.GetComponentsInChildren<LineRenderer>().Any(),
                "Fresh tracker data stays hidden without a CoordinateCalibration session");
            var fixtureAlignment = new Pose(new Vector3(0f, 0.1f, 0.9f), Quaternion.identity);
            Check(CoordinateCalibrationRuntimeAlignment.Publish(fixtureAlignment, Pose.identity, "visual-fixture", "standing"),
                "Synthetic alignment publishes for local ZMQ fixture only");
            Update(manager);
            Check(origin != null && origin.childCount == 2, "Actual scene manager creates serial-keyed visuals");
            var a = origin.Find("ViveTracker TEST-A");
            Check(a.GetComponentsInChildren<LineRenderer>().Length == 3 &&
                a.GetComponentsInChildren<MeshFilter>().Length > 0, "Mesh and three axes coexist");
            Check(Vector3.Distance((a.position + origin.Find("ViveTracker TEST-B").position) / 2f,
                new Vector3(0f, 1.4f, 1.2f)) < 0.001f, "Published fixture transform places both trackers");
            Capture(scene, head, "valid");
            Capture(scene, head, "model_detail", a);
            var before = a.position;
            var rotationBefore = a.rotation;
            frame["sequence"] = 2;
            frame["trackers"]["TEST-A"]["position_m"][0] = -0.13;
            frame["trackers"]["TEST-A"]["quaternion_xyzw"] = QuaternionArray(Quaternion.Euler(70, -20, 15));
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            Check(Vector3.Distance(a.position - before, new Vector3(0.12f, 0f, 0f)) < 0.001f &&
                Quaternion.Angle(a.rotation, rotationBefore) > 10f, "Translation and rotation track new message");
            Capture(scene, head, "moved");
            frame["sequence"] = 3;
            frame["trackers"]["TEST-A"]["pose_valid"] = false;
            frame["trackers"]["TEST-A"]["position_m"] = null;
            frame["trackers"]["TEST-A"]["quaternion_xyzw"] = null;
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            Check(!a.gameObject.activeSelf && origin.Find("ViveTracker TEST-B").gameObject.activeSelf, "Invalid hides mesh and axes");
            Capture(scene, head, "invalid");
            frame["sequence"] = 4;
            ((JObject)frame["trackers"]).Remove("TEST-B");
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            Check(!origin.GetComponentsInChildren<LineRenderer>().Any(), "Missing hides previous pose");
            Capture(scene, head, "missing");
            frame["sequence"] = 5;
            frame["trackers"]["TEST-A"] = Tracker(-0.25f);
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            Thread.Sleep(420);
            Update(manager);
            Check(!receiver.TryGetLatestFrame(out _) && !a.gameObject.activeSelf, "Timeout hides stale geometry");
            Capture(scene, head, "stale");
            frame["stream_id"] = "restarted";
            frame["sequence"] = 0;
            SendAndAwait(publisher, receiver, frame);
            Update(manager);
            Check(!CoordinateCalibrationRuntimeAlignment.TryGet(out _) && !origin.GetComponentsInChildren<LineRenderer>().Any(),
                "Stream restart invalidates session and hides geometry until reapply");
            Check(CoordinateCalibrationRuntimeAlignment.Publish(fixtureAlignment, Pose.identity, "restarted", "standing"),
                "Explicit fixture reapply identifies restarted stream");
            Update(manager);
            Check(origin.childCount == 1 && origin.GetChild(0).gameObject.activeSelf, "Explicit reapply clears cache and resumes");
            Capture(scene, head, "restart");
            receiver.Dispose();
            Check(!receiver.TryGetLatestFrame(out _), "Disposed receiver provides no valid pose");
            CoordinateCalibrationRuntimeAlignment.Invalidate("live LAN requires physical CoordinateCalibration registration");
            receiver = new ViveTrackerStatusReceiver("tcp://223.195.39.197:5555", 1);
            Set(manager, "m_viveTrackerReceiver", receiver);
            receiver.Start();
            var clock = Stopwatch.StartNew();
            while (clock.Elapsed.TotalSeconds < 5 && !receiver.TryGetLatestFrame(out _)) Thread.Sleep(20);
            if (receiver.TryGetLatestFrame(out var live))
            {
                Update(manager);
                Capture(scene, head, "live_sender");
                Report.AppendLine("LIVE " + receiver.GetStatusText());
                Check(live != null && !CoordinateCalibrationRuntimeAlignment.TryGet(out _) &&
                    !origin.GetComponentsInChildren<LineRenderer>().Any(),
                    "LAN data is received but stays hidden without physical CoordinateCalibration registration");
            }
            else Report.AppendLine("NOT VERIFIED: LAN sender unavailable. " + receiver.GetStatusText());
            Report.AppendLine("PASS VIVE visualization; no Play Mode, APK or Quest run.");
            UnityEngine.Debug.Log(Report.ToString());
        }
        catch (Exception error)
        {
            Report.AppendLine("FAIL " + error);
            UnityEngine.Debug.LogException(error);
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("visualization fixture complete");
            receiver?.Dispose();
            visual?.Dispose();
            if (manager != null)
            {
                Set(manager, "m_viveTrackerReceiver", null);
                Set(manager, "m_viveTrackerVisualization", null);
            }
            publisher?.Dispose();
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
            File.WriteAllText(Output + "/results.txt", Report.ToString());
        }
    }

    private static JObject Tracker(float x) => new JObject
    {
        ["connected"] = true, ["pose_valid"] = true, ["tracking_state"] = "OK",
        ["position_m"] = new JArray(x, 1.3f, -0.3f),
        ["quaternion_xyzw"] = QuaternionArray(Quaternion.Euler(20, 30, 10))
    };
    private static JArray QuaternionArray(Quaternion q) => new JArray(q.x, q.y, q.z, q.w);
    private static void SendAndAwait(PublisherSocket publisher, ViveTrackerStatusReceiver receiver, JObject frame)
    {
        var timer = Stopwatch.StartNew();
        while (timer.Elapsed.TotalSeconds < 3)
        {
            publisher.SendMoreFrame("vive.trackers").SendFrame(frame.ToString());
            Thread.Sleep(30);
            if (receiver.TryGetLatestFrame(out var received) && received.Sequence == (long)frame["sequence"] &&
                received.StreamId == (string)frame["stream_id"]) return;
        }
        throw new Exception("Fixture receive timeout: " + receiver.GetStatusText());
    }
    private static void Update(DataCollectionManager manager)
    {
        Get<ViveTrackerStatusReceiver>(manager, "m_viveTrackerReceiver").TryGetLatestFrame(out var frame);
        manager.GetType().GetMethod("ApplyCalibrationFrame", Private).Invoke(manager, new object[] { frame, true });
        Invoke(manager, "UpdateStatusText");
    }
    private static void Check(bool condition, string description)
    {
        if (!condition) throw new Exception(description);
        Report.AppendLine("PASS " + description);
    }
    private static void Invoke(object target, string name) => target.GetType().GetMethod(name, Private).Invoke(target, null);
    private static void Set(object target, string name, object value) => target.GetType().GetField(name, Private).SetValue(target, value);
    private static T Get<T>(object target, string name) => (T)target.GetType().GetField(name, Private).GetValue(target);

    private static void Capture(Scene scene, Transform head, string name, Transform detail = null)
    {
        var go = new GameObject("ViveCheckCamera");
        SceneManager.MoveGameObjectToScene(go, scene);
        var camera = go.AddComponent<Camera>();
        camera.scene = scene;
        camera.transform.SetPositionAndRotation(head.position, head.rotation);
        if (detail != null)
        {
            camera.transform.position = detail.position + new Vector3(0.12f, 0.12f, -0.22f);
            camera.transform.LookAt(detail.position);
        }
        camera.fieldOfView = 70;
        camera.nearClipPlane = 0.01f;
        camera.farClipPlane = 20;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.16f, 0.19f, 0.22f, 1f);
        camera.stereoTargetEye = StereoTargetEyeMask.None;
        var texture = new RenderTexture(1920, 1080, 24);
        var pixels = new Texture2D(1920, 1080, TextureFormat.RGB24, false);
        var previous = RenderTexture.active;
        try
        {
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
            camera.targetTexture = null;
            texture.Release();
            Object.DestroyImmediate(pixels);
            Object.DestroyImmediate(texture);
            Object.DestroyImmediate(go);
        }
    }
}
