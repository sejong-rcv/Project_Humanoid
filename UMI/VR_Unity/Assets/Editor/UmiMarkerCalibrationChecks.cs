using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibration;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckUmiMarkerCalibration()
    {
        var root = Path.Combine(Output, "umi-tracker-marker-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var rightX = new Pose(new Vector3(0.04f, -0.02f, 0.08f), Quaternion.Euler(8f, 22f, -6f));
            var leftX = new Pose(new Vector3(-0.05f, 0.01f, 0.075f), Quaternion.Euler(-11f, -19f, 5f));
            var y = new Pose(new Vector3(0.7f, 0.15f, -0.3f), Quaternion.Euler(-4f, 31f, 3f));
            var right = SolveUmiRole(UmiMarkerCalibrationStore.RightRole, "RIGHT-SERIAL", rightX, y);
            var left = SolveUmiRole(UmiMarkerCalibrationStore.LeftRole, "LEFT-SERIAL", leftX, y);
            var rightPath = UmiMarkerCalibrationStore.Save(root, right.Role, right.Serial,
                right.StreamId, right.Origin, right.Result, right.Samples);
            var leftPath = UmiMarkerCalibrationStore.Save(root, left.Role, left.Serial,
                left.StreamId, left.Origin, left.Result, left.Samples);
            Require(Path.GetFileName(rightPath) == "umi_marker_calibration_right.json" &&
                    Path.GetFileName(leftPath) == "umi_marker_calibration_left.json" && rightPath != leftPath,
                "RightUMI and LeftUMI use separate stable JSON constant paths");
            Require(UmiMarkerCalibrationStore.TryLoad(root, right.Role, out var rightLoaded, out _),
                "RightUMI JSON loads");
            Require(UmiMarkerCalibrationStore.TryLoad(root, left.Role, out var leftLoaded, out _),
                "LeftUMI JSON loads");
            Require(PoseNear(rightLoaded.MarkerFromTracker, rightX, 0.0001f, 0.05f) &&
                    PoseNear(leftLoaded.MarkerFromTracker, leftX, 0.0001f, 0.05f),
                "Both role JSON files recover their known T_Marker_Tracker constants");
            Require(PoseNear(rightLoaded.TrackerFromMarker, Inverse(rightX), 0.0001f, 0.05f) &&
                    PoseNear(leftLoaded.TrackerFromMarker, Inverse(leftX), 0.0001f, 0.05f),
                "Both JSON files expose matching inverse T_Tracker_Marker constants");
            var rightEe = ApplyStandardEeAxes(rightLoaded);
            var leftEe = ApplyStandardEeAxes(leftLoaded);
            var rightEeAxis = new Pose(Vector3.zero,
                Quaternion.LookRotation(Vector3.down, Vector3.right));
            var leftEeAxis = new Pose(Vector3.zero,
                Quaternion.LookRotation(Vector3.down, Vector3.left));
            Require(PoseNear(rightEe.TrackerFromMarker,
                        Compose(Inverse(rightX), rightEeAxis), 0.0001f, 0.05f) &&
                    PoseNear(leftEe.TrackerFromMarker,
                        Compose(Inverse(leftX), leftEeAxis), 0.0001f, 0.05f) &&
                    PoseNear(rightEe.MarkerFromTracker, Inverse(rightEe.TrackerFromMarker)) &&
                    PoseNear(leftEe.MarkerFromTracker, Inverse(leftEe.TrackerFromMarker)),
                "UMIMarkerCalibration applies the IGRIS-C left/right URDF EE axes and preserves exact inverses");
            var json = JObject.Parse(File.ReadAllText(rightPath));
            Require((string)json["tracker_role"] == "RightUMI" && json["T_Marker_Tracker"] != null &&
                    json["T_Tracker_Marker"] != null && (int)json["sample_count"] == 16,
                "JSON contract names role, both transform directions and sample count explicitly");
            json["tracker_role"] = "LeftUMI";
            File.WriteAllText(rightLoaded.FilePath, json.ToString());
            Require(!UmiMarkerCalibrationStore.TryLoad(root, right.Role, out _, out var badStatus) &&
                    badStatus.Contains("INVALID"), "Role-mismatched JSON cannot be loaded as the other constant");

            var wrong = new UmiMarkerCalibrationSession(UmiMarkerCalibrationStore.RightRole);
            wrong.Select("RIGHT-SERIAL");
            var marker = DiversePose(1);
            wrong.Observe(Frame(Pose.identity, 1, "umi", "standing", "RIGHT-SERIAL", "LeftUMI"),
                Observation(marker, Pose.identity, 1, 0d), 0d);
            Require(!wrong.Capture(0d) && wrong.SampleCount == 0 && wrong.Message.Contains("unavailable"),
                "LeftUMI pose cannot substitute for RightUMI calibration");

            CheckUmiTrackerEeRuntimeResolution(rightEe, leftEe,
                rightEe.TrackerFromMarker, leftEe.TrackerFromMarker, y);
            CheckUmiMarkerCalibrationLockedCapture();
        }
        finally
        {
            Directory.Delete(root, true);
        }
    }

    private static UmiMarkerCalibrationRecord ApplyStandardEeAxes(
        UmiMarkerCalibrationRecord source)
    {
        var type = typeof(UMIMarkerCalibrationManager).Assembly.GetType(
            "PassthroughCameraSamples.UMIMarkerCalibration.UmiTrackerEeAxisCorrection");
        Require(type != null, "UMIMarkerCalibration includes the shared IGRIS-C EE-axis correction");
        var apply = type?.GetMethod("Apply", System.Reflection.BindingFlags.Static |
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
        Require(apply != null, "UMIMarkerCalibration exposes its role-specific EE-axis correction");
        return (UmiMarkerCalibrationRecord)apply.Invoke(null, new object[] { source });
    }

    private static void CheckUmiMarkerCalibrationLockedCapture()
    {
        var role = UmiMarkerCalibrationStore.RightRole;
        var serial = "LOCKED-RIGHT-UMI";
        var markerFromTracker = new Pose(new Vector3(0.035f, -0.018f, 0.072f),
            Quaternion.Euler(7f, 18f, -5f));
        var session = new UmiMarkerCalibrationSession(role);
        session.Select(serial);
        Pose firstRawTracker = default;
        for (var index = 0; index < 16; index++)
        {
            var now = (index + 1) / 30d;
            var worldMarker = DiversePose(index);
            var lockedWorldTracker = Compose(worldMarker, markerFromTracker);
            var lockedWorldFromSteamVr = new Pose(
                new Vector3(index * 0.011f, -index * 0.004f, index * 0.007f),
                Quaternion.Euler(index * 0.7f, -index * 1.1f, index * 0.5f));
            var rawTracker = Compose(Inverse(lockedWorldFromSteamVr), lockedWorldTracker);
            if (index == 0) firstRawTracker = rawTracker;
            session.Observe(Frame(rawTracker, index + 1, "umi-locked", "standing", serial, role),
                Observation(worldMarker, Pose.identity, index + 1, now), now, lockedWorldFromSteamVr);
            Require(session.Capture(now), role + " captures in the fixed WorldAnker frame " + (index + 1));
        }

        Require(session.Solve() &&
                PoseNear(session.Result.MarkerFromWorldAnker, markerFromTracker, 0.0001f, 0.05f),
            "UMIMarkerCalibration solver remains stable while the incoming coordinate frame moves");
        Require(PoseNear(session.Samples[0].WorldAnker, firstRawTracker),
            "UMIMarkerCalibration keeps the original SteamVR tracker sample for JSON diagnostics");

        var owner = new GameObject("UMIMarkerCalibrationWorldAnkerLockCheck");
        var manager = owner.AddComponent<UMIMarkerCalibrationManager>();
        var worldFromSteamVr = new Pose(new Vector3(0.4f, 0.2f, -0.3f),
            Quaternion.Euler(3f, 24f, -2f));
        var firstWorldAnker = new Pose(new Vector3(0.1f, 1.0f, 0.8f), Quaternion.Euler(2f, 8f, -1f));
        var firstFrame = FrameWithTrackers(1001, "umi-lock", "standing", null,
            (TestSerial, "WorldAnker", firstWorldAnker, true));
        try
        {
            Invoke(manager, "HandleAction", 0);
            Require(Get<string>(manager, "m_saveError").Contains("Coordinate Calibration"),
                "UMIMarkerCalibration blocks capture until Coordinate Calibration and WorldAnker lock are ready");
            Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
                    firstFrame.StreamId, firstFrame.Origin),
                "UMIMarkerCalibration lock fixture publishes Coordinate Calibration alignment");
            Require(CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment),
                "UMIMarkerCalibration lock fixture reads Coordinate Calibration alignment");
            var firstArgs = new object[] { firstFrame, alignment, default(Pose) };
            Require((bool)Invoke(manager, "TryResolveLockedWorldFromSteamVr", firstArgs),
                "UMIMarkerCalibration locks the first received WorldAnker pose");
            var fixedWorldAnker = Compose(worldFromSteamVr, firstWorldAnker);
            Require(PoseNear(Compose((Pose)firstArgs[2], firstWorldAnker), fixedWorldAnker),
                "UMIMarkerCalibration initial lock preserves the entry WorldAnker world pose");

            var movedWorldAnker = new Pose(firstWorldAnker.position + new Vector3(0.12f, -0.05f, 0.08f),
                Quaternion.Euler(9f, -16f, 6f) * firstWorldAnker.rotation);
            var movedFrame = FrameWithTrackers(1002, "umi-lock", "standing", null,
                (TestSerial, "WorldAnker", movedWorldAnker, true));
            var movedArgs = new object[] { movedFrame, alignment, default(Pose) };
            Require((bool)Invoke(manager, "TryResolveLockedWorldFromSteamVr", movedArgs) &&
                    PoseNear(Compose((Pose)movedArgs[2], movedWorldAnker), fixedWorldAnker),
                "UMIMarkerCalibration applies full 6D WorldAnker correction when the input frame moves");

            var missingFrame = FrameWithTrackers(1003, "umi-lock", "standing", null,
                (serial, role, Pose.identity, true));
            var missingArgs = new object[] { missingFrame, alignment, default(Pose) };
            Require((bool)Invoke(manager, "TryResolveLockedWorldFromSteamVr", missingArgs) &&
                    PoseNear((Pose)missingArgs[2], (Pose)movedArgs[2]) &&
                    Get<string>(manager, "m_worldAnkerLockStatus").Contains("last received"),
                "UMIMarkerCalibration reuses the last WorldAnker pose when the current frame omits it");
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("UMIMarkerCalibration WorldAnker lock fixture complete");
            UnityEngine.Object.DestroyImmediate(owner);
        }
    }

    private static void CheckUmiTrackerEeRuntimeResolution(
        UmiMarkerCalibrationRecord right,
        UmiMarkerCalibrationRecord left,
        Pose rightTrackerFromEe,
        Pose leftTrackerFromEe,
        Pose worldFromSteamVr)
    {
        var resolverType = typeof(UMIMarkerCalibrationManager).Assembly.GetType(
            "PassthroughCameraSamples.UMIMarkerCalibration.UmiMarkerCalibrationPoseResolver");
        Require(resolverType != null,
            "UMIMarkerCalibration has a runtime resolver for saved UMI mount constants");
        var resolve = resolverType.GetMethod("TryResolveWorldEe", System.Reflection.BindingFlags.Static |
            System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic);
        Require(resolve != null,
            "UMIMarkerCalibration resolves an aligned tracker pose into its EE pose");

        var rightTracker = new Pose(new Vector3(0.18f, 1.35f, 0.62f), Quaternion.Euler(7f, 31f, -4f));
        var leftTracker = new Pose(new Vector3(-0.22f, 1.21f, 0.55f), Quaternion.Euler(-9f, -26f, 6f));
        var frame = FrameWithTrackers(950, "umi-ee-runtime", "standing", null,
            (right.TrackerSerial, UmiMarkerCalibrationStore.RightRole, rightTracker, true),
            (left.TrackerSerial, UmiMarkerCalibrationStore.LeftRole, leftTracker, true));
        Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
            frame.StreamId, frame.Origin), "Runtime UMI EE fixture publishes current CoordinateCalibration alignment");
        Require(CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment),
            "Runtime UMI EE fixture reads current CoordinateCalibration alignment");
        try
        {
            var rightArgs = new object[] { frame, alignment, right, null };
            var leftArgs = new object[] { frame, alignment, left, null };
            Require((bool)resolve.Invoke(null, rightArgs) && (bool)resolve.Invoke(null, leftArgs),
                "Saved RightUMI and LeftUMI constants resolve from one current tracker frame");
            var rightExpected = Compose(worldFromSteamVr, Compose(rightTracker, rightTrackerFromEe));
            var leftExpected = Compose(worldFromSteamVr, Compose(leftTracker, leftTrackerFromEe));
            Require(PoseNear((Pose)rightArgs[3], rightExpected) && PoseNear((Pose)leftArgs[3], leftExpected),
                "Each UMI EE uses T_Quest_SteamVR x T_SteamVR_Tracker x T_Tracker_Marker");

            var wrongRoleFrame = FrameWithTrackers(951, "umi-ee-runtime", "standing", null,
                (right.TrackerSerial, UmiMarkerCalibrationStore.LeftRole, rightTracker, true));
            var rejectedArgs = new object[] { wrongRoleFrame, alignment, right, null };
            Require(!(bool)resolve.Invoke(null, rejectedArgs),
                "A role-mismatched tracker cannot emit a stale or cross-arm EE pose");

            var missingArgs = new object[] { wrongRoleFrame, alignment, left, null };
            Require(!(bool)resolve.Invoke(null, missingArgs),
                "A missing LeftUMI tracker cannot emit a stale EE pose");
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("UMI EE runtime fixture complete");
        }
    }

    private static UmiMarkerCalibrationSession SolveUmiRole(string role, string serial, Pose x, Pose y)
    {
        var session = new UmiMarkerCalibrationSession(role);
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

    private static void CheckUmiMarkerCalibrationScene()
    {
        Require(File.Exists(UMIMarkerCalibrationSceneBuilder.TargetScene), "UMICalibration scene was copied as UMIMarkerCalibration");
        var scene = EditorSceneManager.OpenPreviewScene(UMIMarkerCalibrationSceneBuilder.TargetScene);
        HmdViveCalibrationView view = null;
        MarkerBoardCalibrationVisualHelper marker = null;
        ViveTrackerVisualization alignmentPreview = null;
        GameObject alignmentOwner = null;
        UMIMarkerCalibrationManager manager = null;
        try
        {
            var roots = scene.GetRootGameObjects();
            var managers = roots.SelectMany(root => root.GetComponentsInChildren<UMIMarkerCalibrationManager>(true)).ToArray();
            Require(managers.Length == 1 &&
                    !roots.SelectMany(root => root.GetComponentsInChildren<UMICalibrationManager>(true)).Any(),
                "Copied scene contains only the UMIMarkerCalibration manager");
            manager = managers[0];
            var head = FindHead(scene);
            view = new HmdViveCalibrationView(head, new[]
            {
                "X  Capture RightUMI", "A  Solve + save RightUMI",
                "Y  Capture LeftUMI", "B  Solve + save LeftUMI"
            }, "UMIMarkerCalibrationCheckUI", 0.06f, 0.12f, true);
            view.RequireSelection = true;
            view.SetStatus("UMI MARKER CALIBRATION\n" +
                           "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                           "RightUMI: samples 16 / JSON SAVED\n" +
                           "LeftUMI: samples 16 / JSON SAVED\n" +
                           "APPLIED (Coordinate Calibration session)\n" +
                           "T_Marker_Tracker constants ready");
            marker = new MarkerBoardCalibrationVisualHelper(head, "UMIMarkerCalibrationCheckMarker");
            marker.Update(new Pose(head.TransformPoint(new Vector3(0f, -0.1f, 0.8f)),
                head.rotation * Quaternion.Euler(5f, 20f, 0f)));
            CheckUmiMarkerCalibrationAlignmentEntry(head, manager, view, out alignmentPreview, out alignmentOwner);
            Require(EditorBuildSettings.scenes.Any(entry => entry.enabled && entry.path == UMIMarkerCalibrationSceneBuilder.TargetScene),
                "UMIMarkerCalibration is enabled in Android build settings and StartScene menu");
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("UMIMarkerCalibration alignment entry fixture complete");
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

    private static void CheckUmiMarkerCalibrationAlignmentEntry(Transform head, UMIMarkerCalibrationManager manager,
        HmdViveCalibrationView view, out ViveTrackerVisualization preview, out GameObject owner)
    {
        owner = new GameObject("UMIMarkerCalibrationAlignmentEntryCheck");
        preview = new ViveTrackerVisualization(owner.transform, head);
        var worldFromSteamVr = new Pose(Vector3.zero, Quaternion.Euler(0f, 10f, 0f));
        var rightUnity = new Pose(new Vector3(0.18f, 1.45f, 1.1f), Quaternion.identity);
        var leftUnity = new Pose(new Vector3(-0.18f, 1.45f, 1.1f), Quaternion.identity);
        var rightMount = new Pose(new Vector3(0.04f, -0.03f, 0.07f), Quaternion.Euler(5f, 19f, -3f));
        var leftMount = new Pose(new Vector3(-0.05f, 0.02f, 0.08f), Quaternion.Euler(-7f, -21f, 4f));
        var worldAnker = new Pose(new Vector3(0f, 1.2f, 0.9f), Quaternion.identity);
        var frame = FrameWithTrackers(901, "umi2-aligned", "standing", null,
            (TestSerial, "WorldAnker", worldAnker, true),
            ("RIGHT-UMI", "RightUMI", rightUnity, true),
            ("LEFT-UMI", "LeftUMI", leftUnity, true));
        Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
            frame.StreamId, frame.Origin), "CoordinateCalibration runtime alignment fixture publishes");
        Set(manager, "m_headTracked", true);
        Set(manager, "m_frame", frame);
        Set(manager, "m_preview", preview);
        Invoke(manager, "UpdateWorldAnkerLock");
        var rightSaved = ApplyStandardEeAxes(new UmiMarkerCalibrationRecord
        {
            TrackerRole = UmiMarkerCalibrationStore.RightRole,
            TrackerSerial = "RIGHT-UMI",
            MarkerFromTracker = rightMount,
            TrackerFromMarker = Inverse(rightMount)
        });
        var leftSaved = ApplyStandardEeAxes(new UmiMarkerCalibrationRecord
        {
            TrackerRole = UmiMarkerCalibrationStore.LeftRole,
            TrackerSerial = "LEFT-UMI",
            MarkerFromTracker = leftMount,
            TrackerFromMarker = Inverse(leftMount)
        });
        Set(manager, "m_rightSaved", rightSaved);
        Set(manager, "m_leftSaved", leftSaved);
        Invoke(manager, "UpdatePreview");
        var trackers = owner.GetComponentsInChildren<Transform>(true)
            .Where(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)).ToArray();
        var rightExpected = Compose(worldFromSteamVr, Compose(rightUnity, rightSaved.TrackerFromMarker));
        var leftExpected = Compose(worldFromSteamVr, Compose(leftUnity, leftSaved.TrackerFromMarker));
        Require(preview.Status.Contains("UMI EE: 2 EE axes + mesh (APPLIED)"),
            "UMIMarkerCalibration entry reports two applied UMI EE previews");
        Require(trackers.Length == 2, "UMIMarkerCalibration entry creates both aligned tracker roots");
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
            "UMIMarkerCalibration entry composes CoordinateCalibration Y, each saved UMI mount, and the URDF EE axes");
        SceneManager.MoveGameObjectToScene(owner, manager.gameObject.scene);
        Require(owner.scene == manager.gameObject.scene && owner.GetComponentsInChildren<Transform>(true)
                .Count(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)) == 2,
            "Aligned tracker hierarchy moves intact into the UMIMarkerCalibration preview scene before capture");
        Require(trackers.All(item => item.gameObject.activeSelf),
            "Both saved UMI EE tracker meshes are active when the two-tracker screenshot is captured");
        view.SetStatus("UMI MARKER CALIBRATION\n" +
                       "DICT_6X6_100 / ID 0 / 0.08 m\n" +
                       "RightUMI: samples 16 / JSON SAVED\n" +
                       "LeftUMI: samples 16 / JSON SAVED\n" +
                       "APPLIED (Coordinate Calibration session)\n" +
                       "WorldAnker lock: FIXED (live) | correction 0.000m / 0.0 deg\n" +
                       preview.Status + "\n" +
                       "T_Marker_Tracker constants ready");
        Capture(manager.gameObject.scene, head, "umi_marker_calibration_both_saved");
        CheckUmiMarkerCalibrationRawCameraOverlay(manager, view, owner, worldFromSteamVr,
            rightUnity, leftUnity);
        var rightOnly = FrameWithTrackers(902, "umi2-aligned", "standing", null,
            ("RIGHT-UMI", "RightUMI", rightUnity, true));
        Set(manager, "m_frame", rightOnly);
        Invoke(manager, "UpdatePreview");
        Require(preview.Status.Contains("UMI EE: 1 EE axes + mesh (APPLIED)") &&
                trackers.Single(item => item.name == "ViveTracker Right EE").gameObject.activeSelf &&
                !trackers.Single(item => item.name == "ViveTracker Left EE").gameObject.activeSelf,
            "RightUMI alone immediately renders only the saved Right EE axes and mesh");
    }

    private static void CheckUmiMarkerCalibrationRawCameraOverlay(UMIMarkerCalibrationManager manager,
        HmdViveCalibrationView view, GameObject owner, Pose worldFromSteamVr,
        Pose rightTracker, Pose leftTracker)
    {
        Texture2D rawCameraTexture = null;
        ViveTrackerCameraOverlay cameraOverlay = null;
        try
        {
            var frame = FrameWithTrackers(903, "umi2-aligned", "standing", null,
                ("RIGHT-UMI", UmiMarkerCalibrationStore.RightRole, rightTracker, true),
                ("LEFT-UMI", UmiMarkerCalibrationStore.LeftRole, leftTracker, true),
                ("OTHER-TRACKER", "WorldAnker",
                    new Pose(new Vector3(0f, 1.2f, 0.9f), Quaternion.identity), true));
            Set(manager, "m_frame", frame);
            Invoke(manager, "UpdatePreview");

            rawCameraTexture = new Texture2D(4, 3, TextureFormat.RGB24, false);
            rawCameraTexture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
            rawCameraTexture.Apply();
            cameraOverlay = new ViveTrackerCameraOverlay(owner.transform);
            Set(manager, "m_view", view);
            Invoke(manager, "ConfigureSavedArtifacts");
            Set(manager, "m_cameraOverlay", cameraOverlay);
            view.SetCameraPreview(rawCameraTexture);
            Invoke(view, "ToggleCameraPreview");
            var projection = new MarkerBoardCalibrationCameraProjection(
                new Pose(new Vector3(0f, 1.4f, 0f), Quaternion.identity),
                new Vector2Int(640, 480), 500f, 500f, 320f, 240f);
            Invoke(manager, "RenderRawCameraOverlay", projection);

            var overlayRoot = owner.GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "VIVE Raw Camera Overlay");
            var overlayTrackers = overlayRoot.GetComponentsInChildren<Transform>(true)
                .Where(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)).ToArray();
            var eeAxes = overlayRoot.GetComponentsInChildren<LineRenderer>(true)
                .Where(item => item.name.StartsWith("Raw Camera UMI EE ", StringComparison.Ordinal)).ToArray();
            var overlayImage = Get<GameObject>(view, "m_root").GetComponentsInChildren<RawImage>(true)
                .Single(item => item.name == "RawCameraTrackerOverlay");
            var overlayTexture = cameraOverlay.Texture as RenderTexture;
            Require(overlayTrackers.Length == 2 &&
                    overlayTrackers.Any(item => item.name == "ViveTracker RIGHT-UMI") &&
                    overlayTrackers.Any(item => item.name == "ViveTracker LEFT-UMI"),
                "UMIMarkerCalibration raw camera renders only the LeftUMI and RightUMI tracker meshes");
            Require(overlayTrackers.All(item => item.GetComponentsInChildren<LineRenderer>(true).Length == 3),
                "UMIMarkerCalibration raw camera renders RGB axes on both UMI tracker meshes");
            Require(eeAxes.Length == 6 && eeAxes.All(axis => axis.positionCount == 2),
                "UMIMarkerCalibration raw camera renders separate RGB axes for both calculated EE poses");
            Require(overlayTexture != null,
                "UMIMarkerCalibration raw-camera overlay produces a RenderTexture");
            Require(overlayImage.enabled && overlayImage.texture == cameraOverlay.Texture,
                "UMIMarkerCalibration binds and enables its overlay on the visible raw-camera image");
            Require(HasVisiblePixels(overlayTexture),
                "UMIMarkerCalibration raw-camera overlay contains rendered tracker or EE pixels");
            Require(HasAxisColors(overlayTexture),
                "UMIMarkerCalibration raw-camera overlay contains independently visible RGB axes");
            Capture(manager.gameObject.scene, FindHead(manager.gameObject.scene),
                "umi_marker_calibration_raw_camera_trackers_and_ee_axes");
        }
        finally
        {
            if (view.CameraPreviewVisible) Invoke(view, "ToggleCameraPreview");
            view.SetCameraOverlay(null);
            view.SetCameraPreview(null);
            Set(manager, "m_cameraOverlay", null);
            Set(manager, "m_view", null);
            cameraOverlay?.Dispose();
            if (rawCameraTexture != null) UnityEngine.Object.DestroyImmediate(rawCameraTexture);
            Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity,
                "umi2-aligned", "standing"), "UMIMarkerCalibration raw-camera fixture restores alignment");
        }
    }
}
