using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor;
using UnityEngine;
using Object = UnityEngine.Object;

public static class DataCollectionEeHoldChecks
{
    private const string Output = "DataCollectionEeHoldEvidence";
    private const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly Type Publisher = typeof(DataCollectionManager).Assembly.GetType(
        "PassthroughCameraSamples.DataCollection.PoseOnlyZmqPublisher");
    private static readonly Type PoseValue = typeof(DataCollectionManager).Assembly.GetType(
        "PassthroughCameraSamples.RealTrajectorySend.PoseValue");
    private static readonly List<string> Results = new List<string>();

    [MenuItem("Tools/Data Collection/Verify EE hold")]
    public static void Verify()
    {
        Directory.CreateDirectory(Output);
        Results.Clear();
        try
        {
            CheckTransportAndHud();
            Results.Add("PASS ALL; real local ZMQ transport and synthetic Unity HUD. No physical robot motion.");
        }
        catch (Exception error)
        {
            Results.Add("FAIL " + error);
            throw;
        }
        finally
        {
            File.WriteAllLines(Path.Combine(Output, "results.txt"), Results);
            UnityEngine.Debug.Log(string.Join("\n", Results));
        }
    }

    private static void CheckTransportAndHud()
    {
        var address = "inproc://ee-hold-" + Guid.NewGuid().ToString("N");
        using var publisher = (IDisposable)Activator.CreateInstance(Publisher,
            new Dictionary<string, float>(), address, 0f);
        var start = new object[] { null };
        Check((bool)Publisher.GetMethod("Start").Invoke(publisher, start), "Publisher binds: " + start[0]);
        using var subscriber = new SubscriberSocket();
        subscriber.Options.Linger = TimeSpan.Zero;
        subscriber.Subscribe("");
        subscriber.Connect(address);
        var left = new Pose(new Vector3(-0.2f, 1.1f, 0.5f), Quaternion.Euler(4f, 8f, -2f));
        var right = new Pose(new Vector3(0.3f, 1.2f, 0.6f), Quaternion.Euler(-3f, -9f, 5f));
        var head = new Pose(new Vector3(0.1f, 1.6f, 0.2f), Quaternion.identity);
        var robotBase = Pose.identity;
        Check(!Update(publisher, robotBase, head, null, null), "No target is fabricated before the first EE input");
        CaptureHud(publisher, null, null, "waiting");
        Check(!Update(publisher, robotBase, head, left, null), "A hand never received still blocks the paired message");
        var timer = Stopwatch.StartNew();
        JObject live = null;
        while (timer.ElapsedMilliseconds < 3000 && live == null)
        {
            Update(publisher, robotBase, head, left, right);
            if (subscriber.TryReceiveFrameString(TimeSpan.FromMilliseconds(10), out var json)) live = JObject.Parse(json);
        }
        Check(live != null, "The real subscriber receives both live EE targets");
        CaptureHud(publisher, left, right, "live");

        var movedRight = new Pose(right.position + Vector3.forward * 0.07f, Quaternion.Euler(8f, 12f, 6f));
        var sent = Update(publisher, robotBase, head, null, movedRight);
        CaptureHud(publisher, null, movedRight, "left_missing");
        Check(sent, "A missing left EE keeps the ZMQ publisher sending");
        var leftHeld = Receive(subscriber, publisher);
        Check(JToken.DeepEquals(live["left"], leftHeld["left"]) && !JToken.DeepEquals(live["right"], leftHeld["right"]),
            "Missing left holds its previous target while the right target updates");

        var movedBase = new Pose(Vector3.right * 0.4f, Quaternion.Euler(0f, 35f, 0f));
        var movedHead = new Pose(head.position + Vector3.up * 0.03f, Quaternion.Euler(0f, 15f, 0f));
        Check(Update(publisher, movedBase, movedHead, null, null), "Both missing EE inputs keep ZMQ sending");
        var bothHeld = Receive(subscriber, publisher);
        Check(JToken.DeepEquals(leftHeld["left"], bothHeld["left"]) && JToken.DeepEquals(leftHeld["right"], bothHeld["right"]),
            "Held targets retain the transmitted robot-base values even when placement changes");
        Check((long)bothHeld["seq"] == (long)leftHeld["seq"] + 1 && !JToken.DeepEquals(leftHeld["head"], bothHeld["head"]),
            "Held messages advance sequence and continue updating the head target");
        CaptureHud(publisher, null, null, "both_missing");

        var movedLeft = new Pose(left.position + Vector3.left * 0.05f, Quaternion.Euler(10f, -5f, 7f));
        Check(Update(publisher, robotBase, head, movedLeft, null), "Left recovery with missing right keeps sending");
        var rightHeld = Receive(subscriber, publisher);
        Check(!JToken.DeepEquals(bothHeld["left"], rightHeld["left"]) && JToken.DeepEquals(bothHeld["right"], rightHeld["right"]),
            "Missing right holds its previous target while the left target updates");
        CaptureHud(publisher, movedLeft, null, "right_missing");
        Check(Update(publisher, robotBase, head, left, right), "Both recovered EE inputs resume live sending");
        var recovered = Receive(subscriber, publisher);
        Check(JToken.DeepEquals(live["left"], recovered["left"]) && JToken.DeepEquals(live["right"], recovered["right"]),
            "Recovered inputs replace both held targets");
        CaptureHud(publisher, left, right, "recovered");
        var resetOwner = new GameObject("EeHoldCalibrationResetFixture");
        var resetManager = resetOwner.AddComponent<DataCollectionManager>();
        try
        {
            Set(resetManager, "m_publisher", publisher);
            CoordinateCalibrationRuntimeAlignment.Invalidate("EE hold reset fixture");
            typeof(DataCollectionManager).GetMethod("ApplyCalibrationFrame", Fields)
                .Invoke(resetManager, new object[] { null, true });
        }
        finally
        {
            Set(resetManager, "m_publisher", null);
            Object.DestroyImmediate(resetOwner);
        }
        Check(!Update(publisher, robotBase, head, null, null), "Cleared calibration history cannot resend an old target");
        Check(!Update(publisher, robotBase, head, left, null), "After reset a new left input still waits for the right");
        Check(Update(publisher, robotBase, head, null, right), "Hands first received on separate frames can start paired sending");
        Receive(subscriber, publisher);
        subscriber.Dispose();
        Check((bool)Publisher.GetMethod("Start").Invoke(publisher, new object[] { null }), "Publisher can restart after receiving targets");
        Check(!Update(publisher, robotBase, head, null, null), "Restarted publisher cannot reuse targets from its previous session");
    }

    private static bool Update(object publisher, Pose robotBase, Pose head, Pose? left, Pose? right) =>
        (bool)Publisher.GetMethod("Update").Invoke(publisher, new[]
        {
            Activator.CreateInstance(PoseValue, robotBase.position, robotBase.rotation),
            Activator.CreateInstance(PoseValue, head.position, head.rotation), left, right
        });

    private static JObject Receive(SubscriberSocket subscriber, object publisher)
    {
        var sequence = (long)Publisher.GetProperty("Sequence").GetValue(publisher);
        var timer = Stopwatch.StartNew();
        while (timer.ElapsedMilliseconds < 1000)
            if (subscriber.TryReceiveFrameString(TimeSpan.FromMilliseconds(10), out var json))
            {
                var frame = JObject.Parse(json);
                if ((long)frame["seq"] == sequence) return frame;
            }
        throw new InvalidOperationException("Subscriber did not receive published sequence " + sequence);
    }

    private static void CaptureHud(object publisher, Pose? left, Pose? right, string name)
    {
        var owner = new GameObject("EeHoldHudFixture");
        var manager = owner.AddComponent<DataCollectionManager>();
        var head = new GameObject("Head").transform;
        head.SetParent(owner.transform, false);
        var camera = head.gameObject.AddComponent<Camera>();
        camera.clearFlags = CameraClearFlags.SolidColor;
        camera.backgroundColor = new Color(0.04f, 0.06f, 0.09f);
        camera.fieldOfView = 70f;
        var target = new RenderTexture(1280, 960, 24);
        var image = new Texture2D(1280, 960, TextureFormat.RGB24, false);
        var previous = RenderTexture.active;
        try
        {
            Set(manager, "m_head", head);
            Set(manager, "m_publisher", publisher);
            Set(manager, "m_robotPlaced", true);
            Set(manager, "m_leftUmiEeWorld", left);
            Set(manager, "m_rightUmiEeWorld", right);
            Set(manager, "m_leftViveTrackerWorld", left);
            Set(manager, "m_rightViveTrackerWorld", right);
            var trackers = new JObject();
            foreach (var side in new[] { (role: "LeftUMI", pose: left), (role: "RightUMI", pose: right) })
            {
                var tracker = new JObject { ["role"] = side.role, ["state"] = side.pose.HasValue ? "OK" : "MISSING" };
                if (side.pose.HasValue)
                {
                    var pose = side.pose.Value;
                    tracker["position_m"] = new JArray(pose.position.x, pose.position.y, pose.position.z);
                    tracker["quaternion_xyzw"] = new JArray(pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w);
                }
                trackers[side.role] = tracker;
                Set(manager, side.role == "LeftUMI" ? "m_leftUmiCalibration" : "m_rightUmiCalibration",
                    new UmiMarkerCalibrationRecord { TrackerSerial = side.role, TrackerRole = side.role });
            }
            Set(manager, "m_trackerFrame", ViveTrackerStatusFrame.Parse(new JObject
            {
                ["schema_version"] = 2, ["stream_id"] = "ee-hold", ["sequence"] = 1,
                ["origin"] = "standing", ["trackers"] = trackers
            }.ToString()));
            CoordinateCalibrationRuntimeAlignment.Publish(Pose.identity, Pose.identity, "ee-hold", "standing");
            typeof(DataCollectionManager).GetMethod("CreateHeadLockedUi", Fields).Invoke(manager, null);
            typeof(DataCollectionManager).GetMethod("UpdateStatusText", Fields).Invoke(manager, null);
            var health = (TextMesh)typeof(DataCollectionManager).GetField("m_healthText", Fields).GetValue(manager);
            var status = (TextMesh)typeof(DataCollectionManager).GetField("m_statusText", Fields).GetValue(manager);
            File.WriteAllText(Path.Combine(Output, name + ".txt"), health.text + "\n\n" + status.text);
            camera.targetTexture = target;
            camera.Render();
            RenderTexture.active = target;
            image.ReadPixels(new Rect(0, 0, 1280, 960), 0, 0);
            image.Apply();
            File.WriteAllBytes(Path.Combine(Output, name + ".png"), image.EncodeToPNG());
            if ((long)Publisher.GetProperty("Sequence").GetValue(publisher) > 0)
            {
                Check(health.text.Contains("ZMQ : <color=green>OK (seq="),
                    name + ": HUD reports successful publication while held targets continue sending");
                Check(health.text.Contains("LeftUMI : <color=red>Unavailable") == !left.HasValue &&
                        health.text.Contains("RightUMI : <color=red>Unavailable") == !right.HasValue,
                    name + ": current missing tracker signals remain unavailable while previous EE targets are sent");
            }
        }
        finally
        {
            Set(manager, "m_publisher", null);
            CoordinateCalibrationRuntimeAlignment.Invalidate("EE hold fixture ended");
            camera.targetTexture = null;
            RenderTexture.active = previous;
            Object.DestroyImmediate(image);
            Object.DestroyImmediate(target);
            Object.DestroyImmediate(owner);
        }
    }

    private static void Set(DataCollectionManager manager, string field, object value) =>
        typeof(DataCollectionManager).GetField(field, Fields).SetValue(manager, value);

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
        Results.Add("PASS " + message);
    }
}
