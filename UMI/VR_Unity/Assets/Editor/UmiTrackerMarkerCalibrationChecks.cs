using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration;
using PassthroughCameraSamples.UMICalibration2;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class TrackerMarkerCalibrationChecks
{
    private static void CheckUmiTrackerMarkerCalibration()
    {
        var root = Path.Combine(Output, "umi-tracker-marker-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var rightX = new Pose(new Vector3(0.04f, -0.02f, 0.08f), Quaternion.Euler(8f, 22f, -6f));
            var leftX = new Pose(new Vector3(-0.05f, 0.01f, 0.075f), Quaternion.Euler(-11f, -19f, 5f));
            var y = new Pose(new Vector3(0.7f, 0.15f, -0.3f), Quaternion.Euler(-4f, 31f, 3f));
            var right = SolveUmiRole(UmiTrackerMarkerCalibrationStore.RightRole, "RIGHT-SERIAL", rightX, y);
            var left = SolveUmiRole(UmiTrackerMarkerCalibrationStore.LeftRole, "LEFT-SERIAL", leftX, y);
            var rightPath = UmiTrackerMarkerCalibrationStore.Save(root, right.Role, right.Serial,
                right.StreamId, right.Origin, right.Result, right.Samples);
            var leftPath = UmiTrackerMarkerCalibrationStore.Save(root, left.Role, left.Serial,
                left.StreamId, left.Origin, left.Result, left.Samples);
            Require(Path.GetFileName(rightPath) == "right_umi_marker_calibration.json" &&
                    Path.GetFileName(leftPath) == "left_umi_marker_calibration.json" && rightPath != leftPath,
                "RightUMI and LeftUMI use separate stable JSON constant paths");
            Require(UmiTrackerMarkerCalibrationStore.TryLoad(root, right.Role, out var rightLoaded, out _),
                "RightUMI JSON loads");
            Require(UmiTrackerMarkerCalibrationStore.TryLoad(root, left.Role, out var leftLoaded, out _),
                "LeftUMI JSON loads");
            Require(PoseNear(rightLoaded.MarkerFromTracker, rightX, 0.0001f, 0.05f) &&
                    PoseNear(leftLoaded.MarkerFromTracker, leftX, 0.0001f, 0.05f),
                "Both role JSON files recover their known T_Marker_Tracker constants");
            Require(PoseNear(rightLoaded.TrackerFromMarker, Inverse(rightX), 0.0001f, 0.05f) &&
                    PoseNear(leftLoaded.TrackerFromMarker, Inverse(leftX), 0.0001f, 0.05f),
                "Both JSON files expose matching inverse T_Tracker_Marker constants");
            var json = JObject.Parse(File.ReadAllText(rightPath));
            Require((string)json["tracker_role"] == "RightUMI" && json["T_Marker_Tracker"] != null &&
                    json["T_Tracker_Marker"] != null && (int)json["sample_count"] == 16,
                "JSON contract names role, both transform directions and sample count explicitly");
            json["tracker_role"] = "LeftUMI";
            File.WriteAllText(rightPath, json.ToString());
            Require(!UmiTrackerMarkerCalibrationStore.TryLoad(root, right.Role, out _, out var badStatus) &&
                    badStatus.Contains("INVALID"), "Role-mismatched JSON cannot be loaded as the other constant");

            var wrong = new UmiTrackerMarkerCalibrationSession(UmiTrackerMarkerCalibrationStore.RightRole);
            wrong.Select("RIGHT-SERIAL");
            var marker = DiversePose(1);
            wrong.Observe(Frame(Pose.identity, 1, "umi", "standing", "RIGHT-SERIAL", "LeftUMI"),
                Observation(marker, Pose.identity, 1, 0d), 0d);
            Require(!wrong.Capture(0d) && wrong.SampleCount == 0 && wrong.Message.Contains("unavailable"),
                "LeftUMI pose cannot substitute for RightUMI calibration");

            CheckUmiTrackerEeRuntimeResolution(rightLoaded, leftLoaded, rightX, leftX, y);
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    private static void CheckUmiTrackerEeRuntimeResolution(
        UmiTrackerMarkerCalibrationRecord right,
        UmiTrackerMarkerCalibrationRecord left,
        Pose rightMount,
        Pose leftMount,
        Pose worldFromSteamVr)
    {
        var resolverType = typeof(UMICalibration2Manager).Assembly.GetType(
            "PassthroughCameraSamples.UMICalibration2.UmiTrackerMarkerPoseResolver");
        Require(resolverType != null,
            "UMICalibration2 has a runtime resolver for saved UMI mount constants");
        var resolve = resolverType.GetMethod("TryResolveWorldEe", System.Reflection.BindingFlags.Static |
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
        Require(resolve != null,
            "UMICalibration2 resolves an aligned tracker pose into its EE pose");

        var rightTracker = new Pose(new Vector3(0.18f, 1.35f, 0.62f), Quaternion.Euler(7f, 31f, -4f));
        var leftTracker = new Pose(new Vector3(-0.22f, 1.21f, 0.55f), Quaternion.Euler(-9f, -26f, 6f));
        var frame = FrameWithTrackers(950, "umi-ee-runtime", "standing", null,
            (right.TrackerSerial, UmiTrackerMarkerCalibrationStore.RightRole, rightTracker, true),
            (left.TrackerSerial, UmiTrackerMarkerCalibrationStore.LeftRole, leftTracker, true));
        Require(TrackerMarkerRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
            frame.StreamId, frame.Origin), "Runtime UMI EE fixture publishes current Calibration2 alignment");
        Require(TrackerMarkerRuntimeAlignment.TryGet(out var alignment),
            "Runtime UMI EE fixture reads current Calibration2 alignment");
        try
        {
            var rightArgs = new object[] { frame, alignment, right, null };
            var leftArgs = new object[] { frame, alignment, left, null };
            Require((bool)resolve.Invoke(null, rightArgs) && (bool)resolve.Invoke(null, leftArgs),
                "Saved RightUMI and LeftUMI constants resolve from one current tracker frame");
            var rightExpected = Compose(worldFromSteamVr, Compose(rightTracker, Inverse(rightMount)));
            var leftExpected = Compose(worldFromSteamVr, Compose(leftTracker, Inverse(leftMount)));
            Require(PoseNear((Pose)rightArgs[3], rightExpected) && PoseNear((Pose)leftArgs[3], leftExpected),
                "Each UMI EE uses T_Quest_SteamVR x T_SteamVR_Tracker x T_Tracker_Marker");

            var wrongRoleFrame = FrameWithTrackers(951, "umi-ee-runtime", "standing", null,
                (right.TrackerSerial, UmiTrackerMarkerCalibrationStore.LeftRole, rightTracker, true));
            var rejectedArgs = new object[] { wrongRoleFrame, alignment, right, null };
            Require(!(bool)resolve.Invoke(null, rejectedArgs),
                "A role-mismatched tracker cannot emit a stale or cross-arm EE pose");

            var missingArgs = new object[] { wrongRoleFrame, alignment, left, null };
            Require(!(bool)resolve.Invoke(null, missingArgs),
                "A missing LeftUMI tracker cannot emit a stale EE pose");
        }
        finally
        {
            TrackerMarkerRuntimeAlignment.Invalidate("UMI EE runtime fixture complete");
        }
    }

    private static UmiTrackerMarkerCalibrationSession SolveUmiRole(string role, string serial, Pose x, Pose y)
    {
        var session = new UmiTrackerMarkerCalibrationSession(role);
        session.Select(serial);
        for (var i = 0; i < 16; i++)
        {
            var now = (i + 1) / 30d;
            var marker = DiversePose(i);
            var tracker = Compose(Compose(Inverse(y), marker), x);
            session.Observe(Frame(tracker, i + 1, "umi-stream", "standing", serial, role),
                Observation(marker, Pose.identity, i + 1, now), now);
            Require(session.Capture(now), role + " captures fresh paired marker/tracker pose " + (i + 1));
        }
        Require(session.Solve() && PoseNear(session.Result.MarkerFromWorldAnker, x, 0.0001f, 0.05f),
            role + " robust solve recovers known rigid T_Marker_Tracker: " + session.Message);
        return session;
    }

    private static void CheckUmiCalibration2Scene()
    {
        Require(File.Exists(UMICalibration2SceneBuilder.TargetScene), "UMICalibration scene was copied as UMICalibration2");
        var scene = EditorSceneManager.OpenPreviewScene(UMICalibration2SceneBuilder.TargetScene);
        HmdViveCalibrationView view = null;
        TrackerMarkerVisualHelper marker = null;
        ViveTrackerVisualization alignmentPreview = null;
        GameObject alignmentOwner = null;
        UMICalibration2Manager manager = null;
        try
        {
            var roots = scene.GetRootGameObjects();
            var managers = roots.SelectMany(root => root.GetComponentsInChildren<UMICalibration2Manager>(true)).ToArray();
            Require(managers.Length == 1 &&
                    !roots.SelectMany(root => root.GetComponentsInChildren<UMICalibrationManager>(true)).Any(),
                "Copied scene contains only the UMICalibration2 manager");
            manager = managers[0];
            var head = FindHead(scene);
            view = new HmdViveCalibrationView(head, new[]
            {
                "X  Capture RightUMI", "A  Solve + save RightUMI",
                "Y  Capture LeftUMI", "B  Solve + save LeftUMI"
            }, "UMICalibration2CheckUI", 0.06f, 0.12f, true);
            view.RequireSelection = true;
            view.SetStatus("UMI-EE MARKER CALIBRATION\n" +
                           "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                           "RightUMI: samples 16 / JSON SAVED\n" +
                           "LeftUMI: samples 16 / JSON SAVED\n" +
                           "APPLIED (Coordinate Calibration session)\n" +
                           "T_Marker_Tracker constants ready");
            marker = new TrackerMarkerVisualHelper(head, "UMICalibration2CheckMarker");
            marker.Update(new Pose(head.TransformPoint(new Vector3(0f, -0.1f, 0.8f)),
                head.rotation * Quaternion.Euler(5f, 20f, 0f)));
            CheckUmiCalibration2AlignmentEntry(head, manager, view, out alignmentPreview, out alignmentOwner);
            Require(EditorBuildSettings.scenes.Any(entry => entry.enabled && entry.path == UMICalibration2SceneBuilder.TargetScene),
                "UMICalibration2 is enabled in Android build settings and StartScene menu");
        }
        finally
        {
            TrackerMarkerRuntimeAlignment.Invalidate("UMICalibration2 alignment entry fixture complete");
            if (manager != null)
            {
                Set(manager, "m_preview", null);
                Set(manager, "m_frame", null);
                Set(manager, "m_rightSaved", null);
                Set(manager, "m_leftSaved", null);
            }
            alignmentPreview?.Dispose();
            if (alignmentOwner != null) UnityEngine.Object.DestroyImmediate(alignmentOwner);
            marker?.Dispose();
            view?.Dispose();
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckUmiCalibration2AlignmentEntry(Transform head, UMICalibration2Manager manager,
        HmdViveCalibrationView view, out ViveTrackerVisualization preview, out GameObject owner)
    {
        owner = new GameObject("UMICalibration2AlignmentEntryCheck");
        preview = new ViveTrackerVisualization(owner.transform, head);
        var worldFromSteamVr = new Pose(Vector3.zero, Quaternion.Euler(0f, 10f, 0f));
        var rightUnity = new Pose(new Vector3(0.18f, 1.45f, 1.1f), Quaternion.identity);
        var leftUnity = new Pose(new Vector3(-0.18f, 1.45f, 1.1f), Quaternion.identity);
        var rightMount = new Pose(new Vector3(0.04f, -0.03f, 0.07f), Quaternion.Euler(5f, 19f, -3f));
        var leftMount = new Pose(new Vector3(-0.05f, 0.02f, 0.08f), Quaternion.Euler(-7f, -21f, 4f));
        var frame = FrameWithTrackers(901, "umi2-aligned", "standing", null,
            ("RIGHT-UMI", "RightUMI", rightUnity, true),
            ("LEFT-UMI", "LeftUMI", leftUnity, true));
        Require(TrackerMarkerRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
            frame.StreamId, frame.Origin), "Calibration2 runtime alignment fixture publishes");
        Set(manager, "m_headTracked", true);
        Set(manager, "m_frame", frame);
        Set(manager, "m_preview", preview);
        Set(manager, "m_rightSaved", new UmiTrackerMarkerCalibrationRecord
        {
            TrackerRole = UmiTrackerMarkerCalibrationStore.RightRole,
            TrackerSerial = "RIGHT-UMI",
            MarkerFromTracker = rightMount,
            TrackerFromMarker = Inverse(rightMount)
        });
        Set(manager, "m_leftSaved", new UmiTrackerMarkerCalibrationRecord
        {
            TrackerRole = UmiTrackerMarkerCalibrationStore.LeftRole,
            TrackerSerial = "LEFT-UMI",
            MarkerFromTracker = leftMount,
            TrackerFromMarker = Inverse(leftMount)
        });
        Invoke(manager, "UpdatePreview");
        var trackers = owner.GetComponentsInChildren<Transform>(true)
            .Where(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)).ToArray();
        var rightExpected = Compose(worldFromSteamVr, Compose(rightUnity, Inverse(rightMount)));
        var leftExpected = Compose(worldFromSteamVr, Compose(leftUnity, Inverse(leftMount)));
        Require(preview.Status.Contains("UMI EE: 2 EE axes + mesh (APPLIED)"),
            "UMICalibration2 entry reports two applied UMI EE previews");
        Require(trackers.Length == 2, "UMICalibration2 entry creates both aligned tracker roots");
        var trackerShader = Resources.Load<Shader>("ViveTracker/ViveTrackerPreview");
        Require(trackerShader != null && File.ReadAllText(AssetDatabase.GetAssetPath(trackerShader)).Contains("Cull Off"),
            "VIVE preview shader renders both tracker orientations instead of culling a rotated mesh");
        var meshRenderers = trackers.SelectMany(item =>
        {
            var mesh = item.Find("VIVE Tracker 3.0 mesh");
            return mesh == null ? Array.Empty<Renderer>() : mesh.GetComponentsInChildren<Renderer>(true);
        }).ToArray();
        Require(trackers.All(item =>
        {
            var mesh = item.Find("VIVE Tracker 3.0 mesh");
            return mesh != null && mesh.GetComponentsInChildren<Renderer>(true).Any(renderer => renderer.enabled);
        }),
            "Each UMI EE tracker root retains an enabled VIVE mesh renderer");
        Require(meshRenderers.Length > 0 && meshRenderers.All(renderer => renderer.sharedMaterial != null &&
                Mathf.Approximately(renderer.sharedMaterial.GetFloat("_Shading"), 0f)),
            "Both UMI EE VIVE meshes use an unshaded material so neither disappears into the dark preview");
        Require(meshRenderers.All(renderer => renderer.sharedMaterial.mainTexture != null &&
                AssetDatabase.GetAssetPath(renderer.sharedMaterial.mainTexture).EndsWith(
                    "/vr_tracker_vive_3_0_Diff.png", StringComparison.Ordinal)),
            "Both UMI EE VIVE meshes retain the packaged dark diffuse texture instead of rendering white");
        Require(trackers.Any(item => PoseNear(new Pose(item.position, item.rotation), rightExpected)) &&
                trackers.Any(item => PoseNear(new Pose(item.position, item.rotation), leftExpected)),
            "UMICalibration2 entry composes Calibration2 Y and each saved UMI mount into EE poses");
        SceneManager.MoveGameObjectToScene(owner, manager.gameObject.scene);
        Require(owner.scene == manager.gameObject.scene && owner.GetComponentsInChildren<Transform>(true)
                .Count(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)) == 2,
            "Aligned tracker hierarchy moves intact into the UMICalibration2 preview scene before capture");
        Require(trackers.All(item => item.gameObject.activeSelf),
            "Both saved UMI EE tracker meshes are active when the two-tracker screenshot is captured");
        view.SetStatus("UMI-EE MARKER CALIBRATION\n" +
                       "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                       "RightUMI: samples 16 / JSON SAVED\n" +
                       "LeftUMI: samples 16 / JSON SAVED\n" +
                       "APPLIED (Coordinate Calibration session)\n" +
                       preview.Status + "\n" +
                       "T_Marker_Tracker constants ready");
        Capture(manager.gameObject.scene, head, "umi_calibration2_both_saved");
        var rightOnly = FrameWithTrackers(902, "umi2-aligned", "standing", null,
            ("RIGHT-UMI", "RightUMI", rightUnity, true));
        Set(manager, "m_frame", rightOnly);
        Invoke(manager, "UpdatePreview");
        Require(preview.Status.Contains("UMI EE: 1 EE axes + mesh (APPLIED)") &&
                trackers.Single(item => item.name == "ViveTracker Right EE").gameObject.activeSelf &&
                !trackers.Single(item => item.name == "ViveTracker Left EE").gameObject.activeSelf,
            "RightUMI alone immediately renders only the saved Right EE axes and mesh");
    }
}
