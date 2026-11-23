using System;
using System.IO;
using System.Reflection;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class DataCollectionRobotReplaceChecks
{
    private const BindingFlags Private = BindingFlags.Instance | BindingFlags.NonPublic;
    private static readonly Pose Marker = new(new Vector3(0.5f, 3f, -0.2f), Quaternion.Euler(30f, 25f, -12f));
    private static readonly Pose WorldFromSteamVr = new(new Vector3(2f, 0f, -1f), Quaternion.Euler(0f, 90f, 0f));

    [MenuItem("Tools/Data Collection/Verify Robot Replace")]
    public static void Verify()
    {
        var root = Path.Combine(Path.GetTempPath(), "robot-replace-" + Guid.NewGuid().ToString("N"));
        var scene = EditorSceneManager.NewPreviewScene();
        var owner = new GameObject("RobotReplaceFixture");
        UnityEngine.SceneManagement.SceneManager.MoveGameObjectToScene(owner, scene);
        try
        {
            var manager = owner.AddComponent<DataCollectionManager>();
            var robot = new GameObject("RobotRoot").transform;
            robot.SetParent(owner.transform, false);
            var pelvis = new GameObject("pelvis").transform;
            pelvis.SetParent(robot, false);
            pelvis.localPosition = new Vector3(0.12f, 0.18f, -0.06f);
            pelvis.localRotation = Quaternion.Euler(11f, -9f, 7f);
            Set(manager, "m_robotRoot", robot);
            Set(manager, "m_robotPelvis", pelvis);
            Set(manager, "m_robotBase", pelvis);
            Set(manager, "m_robotLeftWrist", pelvis);
            Set(manager, "m_robotRightWrist", pelvis);
            var relative = typeof(DataCollectionManager).GetMethod("RelativePose", BindingFlags.Static | BindingFlags.NonPublic);
            Set(manager, "m_rootToPelvis", relative.Invoke(null, new object[] { robot, pelvis }));
            Set(manager, "m_pelvisWorldHeightMeters", 1.06f);
            Set(manager, "m_pelvisHeightTrimMeters", 0.025f);
            Set(manager, "m_ready", true);
            var initial = PoseValue(new Pose(new Vector3(-1f, 1.085f, 2f), Quaternion.identity));
            Set(manager, "m_defaultWorldPelvis", PoseValue(new Pose(new Vector3(-1f, 1.06f, 2f), Quaternion.identity)));
            Call(manager, "ApplyPelvisPose", initial);
            var type = typeof(DataCollectionManager).Assembly.GetType("PassthroughCameraSamples.DataCollection.DataCollectionRobotReplace");
            var replace = Activator.CreateInstance(type, root);
            Set(manager, "m_robotReplace", replace);
            var adjustmentType = typeof(DataCollectionManager).Assembly.GetType("PassthroughCameraSamples.RobotPlacement.RobotPlacementAdjustmentService");
            var adjustment = Activator.CreateInstance(adjustmentType, true, 2f, 0.005f, true, true);
            Set(manager, "m_robotPlacementAdjustment", adjustment);
            Require(CoordinateCalibrationRuntimeAlignment.Publish(WorldFromSteamVr, Marker, "replace-test", "standing"), "Fixture alignment accepted");
            var frame = Frame(Tracker("GOAL", "Goal", new Pose(new Vector3(0.3f, 2f, 0.7f), Quaternion.identity)));
            Call(manager, "ApplyCalibrationFrame", frame, true);
            Near(pelvis, new Pose(new Vector3(-1f, 1.085f, 2f), Quaternion.identity), "OFF ignores Goal");
            Call(manager, "ToggleRobotReplace");
            Call(manager, "ApplyCalibrationFrame", frame, true);
            var expected = new Pose(new Vector3(1.3f, 1.085f, -1.3f), Quaternion.Euler(0f, 90f, 0f));
            Near(pelvis, expected, "ON follows Goal XZ/yaw while retaining ground height plus Y trim despite tilted marker");
            var home = Get(manager, "m_robotHomeLeftEePose");
            Require(Vector3.Distance((Vector3)home.GetType().GetField("position").GetValue(home), pelvis.position) < 0.0001f,
                "HOME EE visualization moves with robot placement");
            Call(manager, "ApplyCalibrationFrame", Frame(), true);
            Near(pelvis, expected, "Missing Goal holds last position");
            Require(!(bool)type.GetProperty("HasGoal").GetValue(replace), "Missing Goal is reported unavailable");
            Call(manager, "ToggleRobotReplace");
            Require(!(bool)type.GetProperty("IsEnabled").GetValue(replace), "Successful OFF stops following");
            Require(DataCollectionRobotPlacementStore.TryLoad(root, out var saved, out var savedTrim, out _) &&
                    Mathf.Abs(savedTrim - 0.025f) < 0.000001f, "OFF saves the placement and its Y height trim");
            var restored = new Pose(Marker.position + Marker.rotation * saved.position, Marker.rotation * saved.rotation);
            Require(Vector3.Distance(restored.position, expected.position) < 0.0001f &&
                    Quaternion.Angle(restored.rotation, expected.rotation) < 0.02f, "Saved marker-relative pose reconstructs the stopped robot");
            var placementOriginal = adjustmentType.GetMethod("CurrentPose").GetParameters()[0].ParameterType;
            var original = Activator.CreateInstance(placementOriginal, new Vector3(-1f, 1.06f, 2f), Quaternion.identity);
            var after = adjustmentType.GetMethod("CurrentPose").Invoke(adjustment, new[] { original });
            Require(Vector3.Distance((Vector3)after.GetType().GetField("position").GetValue(after), expected.position) < 0.0001f,
                "Manual adjustment resumes at stopped position without snapping back");
            Call(manager, "ApplyCalibrationFrame", Frame(Tracker("GOAL", "Goal", new Pose(Vector3.one * 5f, Quaternion.identity))), true);
            Near(pelvis, expected, "New Goal data cannot move robot after OFF");
            Call(manager, "ToggleRobotReplace");
            var tiltedRaw = new Pose(new Vector3(-0.2f, -3f, 0.6f), Quaternion.Euler(32f, -40f, 17f));
            Call(manager, "ApplyCalibrationFrame", Frame(Tracker("GOAL", "Goal", tiltedRaw)), true);
            Require(Mathf.Abs(pelvis.position.y - 1.085f) < 0.0001f && Vector3.Distance(pelvis.up, Vector3.up) < 0.0001f &&
                    Vector2.Distance(new Vector2(pelvis.position.x, pelvis.position.z), new Vector2(1.4f, -0.8f)) < 0.0001f,
                "Goal height/pitch/roll never tilt robot or change pelvis ground clearance");
            CheckUnavailableGoals(type, replace);
            CheckHeightTrimPersistence(Path.Combine(root, "height-trim"));
            CheckFailedSave(type, root);
            Directory.CreateDirectory("RobotReplaceEvidence");
            File.WriteAllText("RobotReplaceEvidence/results.txt",
                "PASS synthetic Editor integration\nOFF ignores Goal; ON converted XZ/yaw; ground height and upright pose\n" +
                "Missing/invalid/duplicate Goal and wrong stream/origin rejected\nOFF saves marker-relative pose; manual adjustment has no snap; OFF remains stationary\n" +
                "Failed save retains ON; HOME EE axes follow placement\n" +
                "Y trim persists independently of marker Y/tilt; legacy files use zero trim; invalid trim rejected\n");
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("Robot Replace fixture complete");
            EditorSceneManager.ClosePreviewScene(scene);
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static void CheckHeightTrimPersistence(string root)
    {
        var pose = new Pose(new Vector3(0.2f, -2f, 0.4f), Quaternion.Euler(20f, 40f, 12f));
        foreach (var trim in new[] { 0.025f, -0.017f })
        {
            DataCollectionRobotPlacementStore.Save(root, pose, trim);
            Require(DataCollectionRobotPlacementStore.TryLoad(root, out _, out var restored, out _) &&
                    Mathf.Abs(restored - trim) < 0.000001f, "Saved positive/negative height trim survives selection and reload");
        }
        var path = Path.Combine(root, DataCollectionRobotPlacementStore.FileName);
        var data = JObject.Parse(File.ReadAllText(path));
        data.Remove("pelvis_height_trim_meters");
        File.WriteAllText(path, data.ToString());
        Require(DataCollectionRobotPlacementStore.TryLoad(root, out _, out var legacyTrim, out _, path) &&
                legacyTrim == 0f, "Legacy placement without height trim keeps ground clearance instead of restoring marker Y");
        data["pelvis_height_trim_meters"] = "invalid";
        File.WriteAllText(path, data.ToString());
        Require(!DataCollectionRobotPlacementStore.TryLoad(root, out _, out _, out _, path),
            "A placement with invalid height trim cannot be applied");
    }

    private static void CheckUnavailableGoals(Type type, object replace)
    {
        CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment);
        var good = Tracker("G1", "Goal", Pose.identity);
        var invalid = Tracker("G2", "Goal", Pose.identity);
        invalid.Value["state"] = "DISCONNECTED";
        foreach (var frame in new[]
        {
            Frame(), Frame(Tracker("G1", "Unassigned", Pose.identity)), Frame(invalid),
            Frame(good, Tracker("G2", "Goal", Pose.identity)),
            ViveTrackerStatusFrame.Parse("{\"schema_version\":2,\"stream_id\":\"other\",\"sequence\":1,\"trackers\":{}}"),
            ViveTrackerStatusFrame.Parse("{\"schema_version\":2,\"stream_id\":\"replace-test\",\"origin\":\"seated\",\"sequence\":1,\"trackers\":{}}")
        })
        {
            var args = new object[] { frame, alignment, WorldFromSteamVr, null };
            Require(!(bool)type.GetMethod("TryFollow").Invoke(replace, args), "Unusable or ambiguous Goal cannot place robot");
        }
    }

    private static void CheckFailedSave(Type type, string root)
    {
        var blocker = Path.Combine(root, "file-instead-of-directory");
        File.WriteAllText(blocker, "block");
        var replace = Activator.CreateInstance(type, blocker);
        type.GetMethod("Start").Invoke(replace, null);
        try
        {
            type.GetMethod("SaveAndStop").Invoke(replace, new object[] { Marker, Pose.identity, 0.025f });
            throw new InvalidOperationException("Save to a file path unexpectedly succeeded");
        }
        catch (TargetInvocationException error) when (error.InnerException is IOException)
        {
            Require((bool)type.GetProperty("IsEnabled").GetValue(replace), "Failed save must not silently report OFF");
        }
    }

    private static JProperty Tracker(string serial, string role, Pose raw) => new(serial, new JObject
    {
        ["role"] = role, ["state"] = "OK",
        ["position_m"] = new JArray(raw.position.x, raw.position.y, raw.position.z),
        ["quaternion_xyzw"] = new JArray(raw.rotation.x, raw.rotation.y, raw.rotation.z, raw.rotation.w)
    });

    private static ViveTrackerStatusFrame Frame(params JProperty[] goals)
    {
        var trackers = new JObject(Tracker("ANCHOR", "WorldAnker", Pose.identity));
        foreach (var goal in goals) trackers.Add(goal.DeepClone());
        return ViveTrackerStatusFrame.Parse(new JObject
        {
            ["schema_version"] = 2, ["stream_id"] = "replace-test", ["sequence"] = 1,
            ["origin"] = "standing", ["trackers"] = trackers
        }.ToString());
    }

    private static object PoseValue(Pose pose) => Activator.CreateInstance(
        typeof(DataCollectionManager).GetField("m_defaultWorldPelvis", Private).FieldType, pose.position, pose.rotation);
    private static void Set(object owner, string field, object value) => owner.GetType().GetField(field, Private).SetValue(owner, value);
    private static object Get(object owner, string field) => owner.GetType().GetField(field, Private).GetValue(owner);
    private static object Call(object owner, string method, params object[] args) => owner.GetType().GetMethod(method, Private).Invoke(owner, args);
    private static void Require(bool condition, string message) { if (!condition) throw new InvalidOperationException(message); }
    private static void Near(Transform actual, Pose expected, string message) => Require(
        Vector3.Distance(actual.position, expected.position) < 0.0001f && Quaternion.Angle(actual.rotation, expected.rotation) < 0.02f, message);
}
