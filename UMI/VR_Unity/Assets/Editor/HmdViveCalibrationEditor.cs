using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text;
using Newtonsoft.Json.Linq;
using NetMQ;
using NetMQ.Sockets;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.StartScene;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using Object = UnityEngine.Object;

public static partial class HmdViveCalibrationEditor
{
    public const string ScenePath = "Assets/PassthroughCameraApiSamples/HmdViveCalibration/HmdViveCalibration.unity";
    private const string Output = "Temp/HmdViveCalibrationChecks";
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly StringBuilder Report = new StringBuilder();

    [InitializeOnLoadMethod]
    private static void OnLoad()
    {
        if (File.Exists(Output + "/build.request")) EditorApplication.delayCall += () =>
        {
            File.Delete(Output + "/build.request");
            Verify();
            if (Report.ToString().Contains("PASS ALL")) BuildApk();
        };
        else if (File.Exists(Output + "/verify.request") || File.Exists(Output + "/verify-ui.request")) EditorApplication.delayCall += Verify;
    }

    [MenuItem("Tools/HMD VIVE Calibration/Verify scene and solver")]
    public static void Verify()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode) throw new InvalidOperationException("Stop Play Mode before checks.");
        Directory.CreateDirectory(Output);
        var uiOnly = File.Exists(Output + "/verify-ui.request");
        if (uiOnly) File.Delete(Output + "/verify-ui.request");
        if (File.Exists(Output + "/verify.request")) File.Delete(Output + "/verify.request");
        Report.Clear();
        Report.AppendLine(DateTime.UtcNow.ToString("O") + " Unity " + Application.unityVersion);
        Scene scene = default;
        HmdViveCalibrationView view = null;
        ViveTrackerStatusReceiver receiver = null;
        HmdViveCalibrationManager manager = null;
        try
        {
            Require(!EditorUtility.scriptCompilationFailed, "Original-project script compilation");
            PrepareScene();
            scene = EditorSceneManager.OpenPreviewScene(ScenePath);
            var roots = scene.GetRootGameObjects();
            manager = roots.SelectMany(r => r.GetComponentsInChildren<HmdViveCalibrationManager>(true)).Single();
            var head = roots.SelectMany(r => r.GetComponentsInChildren<Transform>(true)).First(t => t.name == "CenterEyeAnchor");
            head.SetPositionAndRotation(new Vector3(0, 1.6f, 0), Quaternion.identity);
            var session = (HmdViveCalibrationSession)typeof(HmdViveCalibrationManager).GetField("m_session", Private).GetValue(manager);
            receiver = new ViveTrackerStatusReceiver("tcp://223.195.39.197:5555", 0.15f);
            view = new HmdViveCalibrationView(head);
            var status = (TextMesh)typeof(HmdViveCalibrationView).GetField("m_status", Private).GetValue(view);
            Require(Mathf.Abs(status.transform.localScale.x - 0.006f) < 0.00001f && status.fontSize == 40,
                "Status text enlarged 25 percent without changing font raster size");
            Require(Mathf.Abs(status.transform.localPosition.y - 0.35f) < 0.00001f, "Status text moved down 10 cm without changing size");
            Set(manager, "m_head", head);
            Set(manager, "m_view", view);
            Set(manager, "m_receiver", receiver);
            Set(manager, "m_headTracked", true);
            Refresh(manager);
            Capture(scene, head, "initial");
            var x = new Pose(new Vector3(0.05f, 0.12f, -0.04f), Quaternion.Euler(12, -22, 9));
            var y = new Pose(new Vector3(1.4f, -0.2f, 2.1f), Quaternion.Euler(0, 37, 0));
            var pairs = new List<HmdVivePosePair>();
            var now = 0f;
            long sequence = 0;
            session.Select("TEST-HMD");
            for (var i = 0; i < 16; i++)
            {
                var h = new Pose(new Vector3(Mathf.Sin(i * 0.5f) * 0.2f, 1.6f + Mathf.Cos(i * 0.3f) * 0.1f, Mathf.Cos(i * 0.5f) * 0.1f),
                    Quaternion.Euler(Mathf.Sin(i * 0.9f) * 35, Mathf.Cos(i * 0.7f) * 50, Mathf.Sin(i * 1.2f) * 25));
                var t = HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(y), h), x);
                pairs.Add(new HmdVivePosePair(h, t, sequence));
                session.Observe(Frame(t, ++sequence), h, true, now);
                session.BeginCapture(now);
                for (var frame = 0; frame < 29; frame++)
                {
                    now += 1f / 30f;
                    session.Observe(Frame(t, ++sequence), h, true, now);
                    if (i == 0 && frame == 12) { Refresh(manager); Capture(scene, head, "capturing"); }
                }
                now += 0.5f;
            }
            Require(session.SampleCount >= 12, "Stationary-window capture and pose diversity");
            Require(session.Solve(), "Hand-eye solve: " + session.Message);
            var result = session.Result;
            var positionError = Vector3.Distance(x.position, result.HeadFromTracker.position);
            var rotationError = Quaternion.Angle(x.rotation, result.HeadFromTracker.rotation);
            Require(positionError < 0.0001f && rotationError < 0.05f, $"Known mount recovered: {positionError:F7} m / {rotationError:F5} deg");
            Require(Vector3.Distance(y.position, result.QuestFromSteamVr.position) < 0.0001f &&
                Quaternion.Angle(y.rotation, result.QuestFromSteamVr.rotation) < 0.05f, "Independent world origins recovered");
            var saved = session.Save(Output + "/Saved");
            var json = JObject.Parse(File.ReadAllText(saved + "/calibration.json"));
            Require((string)json["tracker_serial"] == "TEST-HMD" && json["T_HMD_Tracker"] != null && json["T_Tracker_HMD"] != null,
                "Saved JSON frame contract and sample file");
            Refresh(manager);
            Capture(scene, head, "solved");
            CheckAlignment(scene, head, manager, session, result, saved);
            var degenerate = Enumerable.Range(0, 16).Select(i =>
            {
                var h = new Pose(new Vector3(0, 1.6f, 0), Quaternion.Euler(0, i * 6, 0));
                return new HmdVivePosePair(h, HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(y), h), x), i);
            }).ToArray();
            Require(!HmdViveHandEyeSolver.TrySolve(degenerate, out _, out _), "Single-axis degeneracy rejected");
            var wrong = pairs.Select((p, i) => new HmdVivePosePair(p.Head,
                new Pose(p.Tracker.position + new Vector3(i % 2, 0, 0), p.Tracker.rotation), i)).ToArray();
            Require(!HmdViveHandEyeSolver.TrySolve(wrong, out _, out _), "Non-rigid/high-residual data rejected");
            session.Observe(null, Pose.identity, false, now);
            Require(session.SampleCount == 0 && session.Result == null, "HMD tracking loss invalidates session");
            Set(manager, "m_headTracked", false);
            Refresh(manager);
            Capture(scene, head, "tracking_lost");
            Set(manager, "m_headTracked", true);
            session.BeginCapture(now);
            session.Observe(null, Pose.identity, true, now + 1);
            Require(session.SampleCount == 0, "Missing tracker cannot be captured");
            Refresh(manager);
            Capture(scene, head, "waiting_tracker");
            session.Observe(Frame(Pose.identity, 1, "restart"), Pose.identity, true, now + 2);
            Require(!session.Capturing && session.SampleCount == 0, "Stream restart cancels old session");
            session.Solve();
            Refresh(manager);
            Capture(scene, head, "insufficient_samples");
            CheckButtons(scene, head, view);
            CheckRoles(scene, head, manager, session);
            CheckControllers(scene, head, view);
            CheckRays(scene, head, view);
            CheckReception(scene, head, manager, view, receiver);
            if (!uiOnly) CheckLive(scene, head, manager, receiver, session);
            else Report.AppendLine("SKIPPED live sender probe: UI-only verification requested.");
            Report.AppendLine("PASS ALL; synthetic captures only. Real rigid-mount accuracy requires the wearer.");
            Debug.Log(Report.ToString());
        }
        catch (Exception error) { Report.AppendLine("FAIL " + error); Debug.LogException(error); }
        finally
        {
            receiver?.Dispose();
            view?.Dispose();
            if (manager != null) { Set(manager, "m_receiver", null); Set(manager, "m_view", null); Set(manager, "m_stopped", true); }
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
            File.WriteAllText(Output + "/results.txt", Report.ToString());
        }
    }

    private static void CheckRoles(Scene scene, Transform head, HmdViveCalibrationManager manager, HmdViveCalibrationSession session)
    {
        session.Select(null);
        var frame = Frame(Pose.identity, 1, "roles", "Unassigned", true);
        Set(manager, "m_frame", frame);
        typeof(HmdViveCalibrationManager).GetMethod("SelectUnassignedTracker", Private).Invoke(manager, null);
        Require(session.Serial == "TEST-HMD" && frame.Roles["A-ASSIGNED"] == "RightHand", "Unassigned selection excludes earlier assigned serial");
        session.Observe(frame, Pose.identity, true, 0);
        typeof(HmdViveCalibrationManager).GetMethod("HandleAction", Private).Invoke(manager, new object[] { 0 });
        Require(session.Serial == "Z-UNASSIGNED", "X cycles only Unassigned serials");
        Refresh(manager);
        Capture(scene, head, "role_selected");
        session.Select("TEST-HMD");
        session.BeginCapture(0);
        session.Observe(Frame(Pose.identity, 2, "roles", "RightHand"), Pose.identity, true, 0.1f);
        Require(session.Serial == null && !session.Capturing && session.SampleCount == 0, "Role change invalidates selection and capture");
        Refresh(manager);
        Capture(scene, head, "role_changed");
        var missing = Frame(Pose.identity, 3, "roles", null);
        Set(manager, "m_frame", missing);
        typeof(HmdViveCalibrationManager).GetMethod("SelectUnassignedTracker", Private).Invoke(manager, null);
        Require(session.Serial == null && !missing.IsUnassigned("TEST-HMD"), "Unknown/missing role is not implicitly Unassigned");
        session.Reset("Waiting for an Unassigned tracker attached to the HMD.");
        Refresh(manager);
        Capture(scene, head, "no_unassigned");
    }

    private static void CheckControllers(Scene scene, Transform head, HmdViveCalibrationView view)
    {
        var left = new GameObject("SyntheticLeftController").transform;
        var right = new GameObject("SyntheticRightController").transform;
        SceneManager.MoveGameObjectToScene(left.gameObject, scene);
        SceneManager.MoveGameObjectToScene(right.gameObject, scene);
        try
        {
            left.position = head.position + new Vector3(-0.43f, -0.17f, 1f);
            right.position = head.position + new Vector3(0.36f, -0.17f, 1f);
            var axes = (Transform[])typeof(HmdViveCalibrationView).GetField("m_controllerAxes", Private).GetValue(view);
            view.UpdateControllers(left, true, right, true);
            Capture(scene, head, "controllers_rest");
            left.SetPositionAndRotation(left.position + new Vector3(0.04f, 0.01f, 0), Quaternion.Euler(25, -20, 10));
            right.rotation = Quaternion.Euler(-15, 35, -10);
            view.UpdateControllers(left, true, right, true);
            Require(Vector3.Distance(axes[0].position, left.position) < 1e-5f && Quaternion.Angle(axes[0].rotation, left.rotation) < 0.05f &&
                Vector3.Distance(axes[1].position, right.position) < 1e-5f && Quaternion.Angle(axes[1].rotation, right.rotation) < 0.05f,
                "Raw physical controller poses preserved without side swap or mount correction");
            foreach (var group in axes)
            {
                var lines = group.GetComponentsInChildren<LineRenderer>();
                Require(lines.Length == 3 && Mathf.Abs(lines[0].GetPosition(1).magnitude - 0.14f) < 1e-5f &&
                    lines[0].startColor == Color.red && lines[1].startColor == Color.green && lines[2].startColor == Color.blue,
                    "Controller RGB axes and 14 cm scale: " + group.name);
            }
            Capture(scene, head, "controllers_moved");
            view.UpdateControllers(left, false, right, true);
            Require(!axes[0].gameObject.activeSelf && axes[1].gameObject.activeSelf, "Lost controller axes hidden independently");
            Capture(scene, head, "controllers_lost");
            view.UpdateControllers(null, false, null, false);
        }
        finally { Object.DestroyImmediate(left.gameObject); Object.DestroyImmediate(right.gameObject); }
    }

    private static void CheckRays(Scene scene, Transform head, HmdViveCalibrationView view)
    {
        var hand = new GameObject("SyntheticVisibleRay").transform;
        var right = new GameObject("SyntheticVisibleRightRay").transform;
        SceneManager.MoveGameObjectToScene(hand.gameObject, scene);
        SceneManager.MoveGameObjectToScene(right.gameObject, scene);
        try
        {
            hand.position = head.position + new Vector3(-0.3f, -0.2f, 0.65f);
            var buttons = (Collider[])typeof(HmdViveCalibrationView).GetField("m_buttons", Private).GetValue(view);
            hand.LookAt(buttons[1].transform.position);
            Physics.SyncTransforms();
            var root = (GameObject)typeof(HmdViveCalibrationView).GetField("m_root", Private).GetValue(view);
            var count = 0;
            for (var attempt = 0; attempt < 2; attempt++)
            {
                view.UpdateControllers(hand, true, null, false);
                view.Poll(hand, null);
                var lines = root.GetComponentsInChildren<LineRenderer>(true);
                count = lines.Count(l => l.name == "LeftControllerRay" || l.name == "RightControllerRay");
                Report.AppendLine($"Ray probe {attempt}: renderers={lines.Length}, pointingRays={count}, hover=" +
                    typeof(HmdViveCalibrationView).GetField("m_hover", Private).GetValue(view));
            }
            Capture(scene, head, "rays_pointing");
            Require(count == 2, "Both controller pointing rays must exist in addition to RGB axes");
            var rays = root.GetComponentsInChildren<LineRenderer>(true).Where(l => l.name.EndsWith("ControllerRay")).ToArray();
            var leftRay = rays.Single(l => l.name == "LeftControllerRay");
            var rightRay = rays.Single(l => l.name == "RightControllerRay");
            Require(leftRay.enabled && !rightRay.enabled && leftRay.useWorldSpace && leftRay.sharedMaterial.shader.isSupported,
                "Tracked left ray visible with supported shader; absent right hidden");
            buttons[1].Raycast(new Ray(hand.position, hand.forward), out var hit, 4f);
            Require(Vector3.Distance(leftRay.GetPosition(0), hand.position) < 1e-5f &&
                Vector3.Distance(leftRay.GetPosition(1), hit.point) < 1e-5f && Mathf.Abs(leftRay.widthMultiplier - 0.004f) < 1e-5f,
                "Visible ray uses exact interaction origin/direction and ends on button, width 4 mm");
            right.position = head.position + new Vector3(0.3f, -0.2f, 0.65f);
            right.LookAt(buttons[2].transform.position);
            view.UpdateControllers(null, false, right, true);
            view.Poll(null, right);
            Require(!leftRay.enabled && rightRay.enabled &&
                (int)typeof(HmdViveCalibrationView).GetField("m_hover", Private).GetValue(view) == 2,
                "Right controller independently points and hovers");
            Capture(scene, head, "rays_right");
            view.UpdateControllers(hand, true, right, true);
            view.Poll(hand, right);
            Require(leftRay.enabled && rightRay.enabled && ((Color32)leftRay.startColor).Equals(new Color32(255, 51, 255, 255)) &&
                ((Color32)rightRay.startColor).Equals(new Color32(26, 217, 255, 255)),
                $"Both rays visible: left={leftRay.enabled}/{leftRay.startColor:F6}, right={rightRay.enabled}/{rightRay.startColor:F6}");
            Capture(scene, head, "rays_both");
            hand.rotation = Quaternion.Euler(-20, -30, 0);
            right.rotation = Quaternion.Euler(-20, 30, 0);
            view.UpdateControllers(hand, true, right, true);
            view.Poll(hand, right);
            Require(Mathf.Abs(Vector3.Distance(leftRay.GetPosition(0), leftRay.GetPosition(1)) - 4f) < 1e-5f &&
                (int)typeof(HmdViveCalibrationView).GetField("m_hover", Private).GetValue(view) == -1,
                "Missed ray reaches 4 m without hover");
            Capture(scene, head, "rays_miss");
            view.UpdateControllers(hand, false, right, true);
            view.Poll(null, right);
            Require(!leftRay.enabled && rightRay.enabled, "Tracking loss hides only affected ray");
            Capture(scene, head, "rays_lost");
            hand.LookAt(buttons[1].transform.position);
            right.LookAt(buttons[2].transform.position);
            view.UpdateControllers(hand, true, right, true);
            view.Poll(hand, right);
            Require(leftRay.enabled && rightRay.enabled, "Reacquired controller ray resumes");
            Capture(scene, head, "rays_reacquired");
            view.UpdateControllers(null, false, null, false);
            view.Poll(null, null);
            Require(!leftRay.enabled && !rightRay.enabled &&
                (int)typeof(HmdViveCalibrationView).GetField("m_hover", Private).GetValue(view) == -1,
                "No tracked controllers hides both rays and cancels hover");
            Capture(scene, head, "rays_hidden");
        }
        finally
        {
            view.Poll(null, null);
            view.UpdateControllers(null, false, null, false);
            Object.DestroyImmediate(hand.gameObject);
            Object.DestroyImmediate(right.gameObject);
        }
    }

    private static void CheckButtons(Scene scene, Transform head, HmdViveCalibrationView view)
    {
        var hand = new GameObject("SyntheticControllerRay");
        SceneManager.MoveGameObjectToScene(hand, scene);
        hand.transform.position = head.position + new Vector3(-0.3f, -0.2f, 0.65f);
        var buttons = (Collider[])typeof(HmdViveCalibrationView).GetField("m_buttons", Private).GetValue(view);
        var clicks = new List<int>();
        view.Clicked += clicks.Add;
        try
        {
            Physics.SyncTransforms();
            for (var i = 0; i < buttons.Length; i++)
            {
                view.Poll(null, null);
                hand.transform.LookAt(buttons[i].transform.position);
                view.UpdateControllers(hand.transform, true, null, false);
                view.Poll(hand.transform, null);
                Require((int)typeof(HmdViveCalibrationView).GetField("m_hover", Private).GetValue(view) == i, "Controller ray hits button " + i);
                Capture(scene, head, "button_" + i + "_rest");
                Set(view, "m_hoverStarted", Time.unscaledTime - 1f);
                view.Poll(hand.transform, null);
                Capture(scene, head, "button_" + i + "_mid");
                Set(view, "m_hoverStarted", Time.unscaledTime - 2.1f);
                view.Poll(hand.transform, null);
                view.Poll(hand.transform, null);
                Require(clicks.Count == i + 1 && clicks[i] == i, "Dwell emits button " + i + " once (simulated elapsed time)");
                Capture(scene, head, "button_" + i + "_settled");
            }
            view.Poll(null, null);
        }
        finally { view.Clicked -= clicks.Add; view.UpdateControllers(null, false, null, false); Object.DestroyImmediate(hand); }
    }

    private static void CheckLive(Scene scene, Transform head, HmdViveCalibrationManager manager,
        ViveTrackerStatusReceiver receiver, HmdViveCalibrationSession session)
    {
        receiver.Start();
        var timer = System.Diagnostics.Stopwatch.StartNew();
        ViveTrackerStatusFrame frame = null;
        while (timer.Elapsed.TotalSeconds < 5 && !receiver.TryGetLatestFrame(out frame)) System.Threading.Thread.Sleep(20);
        if (frame == null)
        {
            Refresh(manager);
            Capture(scene, head, "live_receiver");
            Report.AppendLine("UNVERIFIED live sender: " + receiver.GetStatusText());
            return;
        }
        session.Select(null);
        var initialCount = receiver.ReceivedFrames;
        var firstSequence = frame.Sequence;
        var stalePolls = 0;
        var invalidSelectedPolls = 0;
        var nextProbeLog = 0d;
        timer.Restart();
        while (timer.Elapsed.TotalSeconds < 30)
        {
            if (!receiver.TryGetLatestFrame(out frame)) stalePolls++;
            else if (!frame.SteamVrPoses.Keys.Any(frame.IsUnassigned)) invalidSelectedPolls++;
            if (timer.Elapsed.TotalSeconds >= nextProbeLog)
            {
                nextProbeLog += 5d;
                Report.AppendLine($"LIVE t={timer.Elapsed.TotalSeconds:F1}s " + receiver.GetStatusText(true).Replace('\n', ';'));
            }
            System.Threading.Thread.Sleep(20);
        }
        var count = receiver.ReceivedFrames - initialCount;
        Report.AppendLine($"LIVE 30-second probe: frames={count}, meanHz={count / timer.Elapsed.TotalSeconds:F2}, stalePolls={stalePolls}, invalidUnassignedPolls={invalidSelectedPolls}, firstSequence={firstSequence}, lastSequence={frame?.Sequence}");
        Set(manager, "m_frame", frame);
        typeof(HmdViveCalibrationManager).GetMethod("SelectUnassignedTracker", Private).Invoke(manager, null);
        using var preview = new ViveTrackerVisualization(manager.transform, head);
        preview.Update(frame);
        Refresh(manager);
        Capture(scene, head, "live_receiver");
        Report.AppendLine("Actual ZMQ receiver: " + receiver.GetStatusText(true));
        Require(count > 0 && stalePolls == 0 && invalidSelectedPolls == 0, "Continuous fresh receiver and valid Unassigned pose for 30 seconds");
    }

    private static void CheckReception(Scene scene, Transform head, HmdViveCalibrationManager manager,
        HmdViveCalibrationView view, ViveTrackerStatusReceiver liveReceiver)
    {
        using var publisher = new PublisherSocket();
        publisher.Options.Linger = TimeSpan.Zero;
        publisher.Bind("tcp://127.0.0.1:15558");
        using var receiver = new ViveTrackerStatusReceiver("tcp://127.0.0.1:15558", 0.15);
        receiver.Start();
        Set(manager, "m_receiver", receiver);
        var packet = JObject.Parse("{\"schema_version\":1,\"stream_id\":\"hud-test\",\"sequence\":1,\"origin\":\"standing\",\"trackers\":{}}");
        var trackers = (JObject)packet["trackers"];
        var roles = new[] { "WorldAnker", "RightUMI", "Pelvis", "LeftUMI", "Unassigned" };
        for (var i = 0; i < roles.Length; i++) trackers["HIDDEN-SERIAL-" + i] = new JObject
        {
            ["role"] = roles[i], ["connected"] = true, ["pose_valid"] = true, ["tracking_state"] = "OK",
            ["position_m"] = new JArray(0, 1, 0), ["quaternion_xyzw"] = new JArray(0, 0, 0, 1)
        };
        try
        {
            SendUntilReceived(publisher, receiver, packet);
            var timer = System.Diagnostics.Stopwatch.StartNew();
            while (timer.Elapsed.TotalSeconds < 1.2)
            {
                packet["sequence"] = (long)packet["sequence"] + 1;
                publisher.SendMoreFrame("vive.trackers").SendFrame(packet.ToString());
                System.Threading.Thread.Sleep(10);
            }
            Refresh(manager);
            var status = (TextMesh)typeof(HmdViveCalibrationView).GetField("m_status", Private).GetValue(view);
            Require(roles.All(r => status.text.Contains(r + ": OK")) && !status.text.Contains("HIDDEN-SERIAL"), "All five roles visible without serials");
            Require(receiver.ReceivedFrames > 20 && receiver.GetStatusText(true).Contains(" Hz  frames="), "Receive telemetry counts accepted frames, not render updates");
            Capture(scene, head, "reception_live");
            var count = receiver.ReceivedFrames;
            timer.Restart();
            while (timer.Elapsed.TotalSeconds < 0.3)
            {
                publisher.SendMoreFrame("vive.trackers").SendFrame(packet.ToString());
                publisher.SendMoreFrame("vive.trackers").SendFrame("invalid JSON");
                publisher.SendMoreFrame("vive.trackers.extra").SendFrame(packet.ToString());
                publisher.SendMoreFrame("vive.trackers").SendMoreFrame(packet.ToString()).SendFrame("extra");
                System.Threading.Thread.Sleep(10);
            }
            Require(receiver.ReceivedFrames == count && !receiver.TryGetLatestFrame(out _) &&
                receiver.GetStatusText(true).Contains("STALE") && receiver.GetStatusText(true).Contains("RX 0.0 Hz"),
                "Duplicate/malformed/wrong-topic/three-part traffic cannot keep old poses LIVE");
            Refresh(manager);
            Capture(scene, head, "reception_stale");
            packet["sequence"] = (long)packet["sequence"] + 1;
            trackers["HIDDEN-SERIAL-4"]["pose_valid"] = false;
            trackers["HIDDEN-SERIAL-4"]["position_m"] = null;
            trackers["HIDDEN-SERIAL-4"]["quaternion_xyzw"] = null;
            trackers.Remove("HIDDEN-SERIAL-0");
            SendUntilReceived(publisher, receiver, packet);
            Require(receiver.TryGetLatestFrame(out var invalid) && !invalid.SteamVrPoses.ContainsKey("HIDDEN-SERIAL-4") &&
                receiver.GetStatusText(true).Contains("WorldAnker: MISSING"), "Live messages distinguish invalid and missing poses");
            Refresh(manager);
            Capture(scene, head, "reception_invalid");
            packet["stream_id"] = "hud-restarted";
            packet["sequence"] = 0;
            SendUntilReceived(publisher, receiver, packet);
            Require(!receiver.GetStatusText(true).Contains("WorldAnker"), "Restart clears prior role cache and accepts reset sequence");
            Refresh(manager);
            Capture(scene, head, "reception_restart");
            receiver.Dispose();
            Refresh(manager);
            Capture(scene, head, "reception_stopped");
            Require(!receiver.TryGetLatestFrame(out _), "Stopped receiver has no fresh pose");
        }
        finally { Set(manager, "m_receiver", liveReceiver); }
    }

    private static void SendUntilReceived(PublisherSocket publisher, ViveTrackerStatusReceiver receiver, JObject packet)
    {
        var timer = System.Diagnostics.Stopwatch.StartNew();
        while (timer.Elapsed.TotalSeconds < 3)
        {
            publisher.SendMoreFrame("vive.trackers").SendFrame(packet.ToString());
            System.Threading.Thread.Sleep(10);
            if (receiver.TryGetLatestFrame(out var frame) && frame.StreamId == (string)packet["stream_id"] &&
                frame.Sequence == (long)packet["sequence"]) return;
        }
        throw new Exception("Fixture was not received: " + receiver.GetStatusText());
    }

    private static void PrepareScene()
    {
        var scene = EditorSceneManager.OpenScene(ScenePath, OpenSceneMode.Additive);
        try
        {
            var views = scene.GetRootGameObjects().SelectMany(r => r.GetComponentsInChildren<StartSceneView>(true)).ToArray();
            foreach (var view in views) Object.DestroyImmediate(view.gameObject);
            if (views.Length > 0) EditorSceneManager.SaveScene(scene, ScenePath);
        }
        finally { EditorSceneManager.CloseScene(scene, true); }
    }

    [MenuItem("Tools/HMD VIVE Calibration/Build Android APK")]
    public static void BuildApk()
    {
        Directory.CreateDirectory(Output);
        var path = Path.GetFullPath("Temp/HmdViveCalibration.apk");
        File.WriteAllText(Output + "/build-progress.txt", "Building " + path + " at " + DateTime.UtcNow.ToString("O"));
        try
        {
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = EditorBuildSettings.scenes.Where(s => s.enabled).Select(s => s.path).ToArray(),
                target = BuildTarget.Android, locationPathName = path, options = BuildOptions.None
            });
            var text = $"{report.summary.result} errors={report.summary.totalErrors} warnings={report.summary.totalWarnings}\n" +
                $"bytes={report.summary.totalSize} duration={report.summary.totalTime}\n{path}\n" +
                string.Join("\n", report.steps.SelectMany(s => s.messages).Where(m => m.type == LogType.Error || m.type == LogType.Exception).Select(m => m.content));
            File.WriteAllText(Output + "/build-results.txt", text);
            if (report.summary.result != BuildResult.Succeeded) Debug.LogError(text);
            else Debug.Log(text);
        }
        catch (Exception error) { File.WriteAllText(Output + "/build-results.txt", "FAIL " + error); Debug.LogException(error); }
    }

    private static ViveTrackerStatusFrame Frame(Pose unity, long sequence, string stream = "fixture", string role = "Unassigned", bool alternates = false, Pose? other = null)
    {
        var p = unity.position;
        var q = unity.rotation;
        var trackers = new JObject { ["TEST-HMD"] = new JObject
        {
            ["role"] = role, ["connected"] = true, ["pose_valid"] = true, ["tracking_state"] = "OK",
            ["position_m"] = new JArray(p.x, p.y, -p.z), ["quaternion_xyzw"] = new JArray(-q.x, -q.y, q.z, q.w)
        } };
        if (alternates)
        {
            trackers["A-ASSIGNED"] = trackers["TEST-HMD"].DeepClone();
            trackers["A-ASSIGNED"]["role"] = "RightHand";
            trackers["Z-UNASSIGNED"] = trackers["TEST-HMD"].DeepClone();
            if (other.HasValue)
            {
                var pose = other.Value;
                trackers["A-ASSIGNED"]["position_m"] = new JArray(pose.position.x, pose.position.y, -pose.position.z);
                trackers["A-ASSIGNED"]["quaternion_xyzw"] = new JArray(-pose.rotation.x, -pose.rotation.y, pose.rotation.z, pose.rotation.w);
            }
        }
        return ViveTrackerStatusFrame.Parse(new JObject
        {
            ["schema_version"] = 1, ["stream_id"] = stream, ["sequence"] = sequence, ["origin"] = "standing",
            ["trackers"] = trackers
        }.ToString());
    }
    private static void Set(object target, string name, object value) => target.GetType().GetField(name, Private).SetValue(target, value);
    private static void Refresh(object target) => target.GetType().GetMethod("UpdateStatus", Private).Invoke(target, null);
    private static void Require(bool success, string description)
    {
        if (!success) throw new Exception(description);
        Report.AppendLine("PASS " + description);
    }
    private static void Capture(Scene scene, Transform head, string name)
    {
        var go = new GameObject("CalibrationCaptureCamera");
        SceneManager.MoveGameObjectToScene(go, scene);
        var camera = go.AddComponent<Camera>();
        camera.scene = scene;
        camera.transform.SetPositionAndRotation(head.position, head.rotation);
        camera.fieldOfView = 70;
        camera.nearClipPlane = 0.01f;
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.12f, 0.15f, 0.18f);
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
