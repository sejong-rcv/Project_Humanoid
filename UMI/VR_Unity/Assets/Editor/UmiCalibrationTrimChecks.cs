using System;
using System.IO;
using System.Linq;
using System.Reflection;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class MarkerBoardCalibrationChecks
{
    private static partial void CheckUmiCalibrationTrim()
    {
        var asset = Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath);
        Require(UmiCalibrationTrimBaseLoader.TryLoad(asset, out var right, out var left, out var baseStatus),
            "UMI Calibration Trim trim loads the immutable packaged base: " + baseStatus);
        var original = asset.text;
        CheckAutoTrimTargets(right, left);
        var trims = new UmiCalibrationTrimSet();
        trims.Right.TranslationMeters = new Vector3(0.001f, -0.002f, 0.003f);
        trims.Right.RotationDegrees = new Vector3(0.1f, -0.2f, 0.3f);
        trims.Left.TranslationMeters = new Vector3(-0.004f, 0.005f, -0.006f);
        trims.Left.RotationDegrees = new Vector3(-0.4f, 0.5f, -0.6f);
        var adjustedRight = UmiCalibrationTrimStore.Apply(right, trims.Right);
        var adjustedLeft = UmiCalibrationTrimStore.Apply(left, trims.Left);
        Require(Vector3.Distance(adjustedRight.TrackerFromMarker.position,
                    right.TrackerFromMarker.position + trims.Right.TranslationMeters) < 0.000001f &&
                Quaternion.Angle(adjustedRight.TrackerFromMarker.rotation,
                    Quaternion.Euler(trims.Right.RotationDegrees) * right.TrackerFromMarker.rotation) < 0.001f,
            "RightUMI applies tracker-local translation and rotation trim to T_Tracker_EE");
        Require(Vector3.Distance(adjustedLeft.TrackerFromMarker.position,
                    left.TrackerFromMarker.position + trims.Left.TranslationMeters) < 0.000001f &&
                PoseNear(adjustedLeft.MarkerFromTracker, Inverse(adjustedLeft.TrackerFromMarker)),
            "LeftUMI applies its independent trim and keeps the inverse transform consistent");

        var worldEe = new Pose(new Vector3(0.32f, 0.94f, -0.18f), Quaternion.Euler(9f, -24f, 13f));
        var resolver = typeof(UmiMarkerCalibrationPoseResolver).GetMethod(
            "TryResolveWorldTrackerFromEe", BindingFlags.Public | BindingFlags.Static);
        Require(resolver != null,
            "UMI Calibration Trim exposes the rigid robot-EE to mounted-tracker pose resolver");
        if (resolver != null)
        {
            var arguments = new object[] { worldEe, adjustedRight, default(Pose) };
            Require((bool)resolver.Invoke(null, arguments) &&
                    PoseNear((Pose)arguments[2], Compose(worldEe, adjustedRight.MarkerFromTracker)),
                "Mounted tracker pose is T_World_EE * inverse(T_Tracker_EE)");
        }

        var root = Path.Combine(Output, "umi-UMI Calibration Trim-trim-" + Guid.NewGuid().ToString("N"));
        try
        {
            var path = UmiCalibrationTrimStore.Save(root, trims);
            var loadedOk = UmiCalibrationTrimStore.TryLoad(root, out var loaded, out var loadStatus);
            Require(Path.GetFileName(path) == UmiCalibrationTrimStore.FileName && loadedOk &&
                    Vector3.Distance(loaded.Right.TranslationMeters, trims.Right.TranslationMeters) < 0.000001f &&
                    Vector3.Distance(loaded.Left.RotationDegrees, trims.Left.RotationDegrees) < 0.000001f,
                "Both arm trims round-trip through one separate JSON: " + loadStatus);
            Require(asset.text == original,
                "Saving trims never modifies the packaged UMI Calibration Trim JSON");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static partial void CheckUmiCalibrationTrimScene()
    {
        Require(File.Exists(UmiCalibrationTrimScene), "UMI Calibration Trim trim scene exists");
        Require(UMICalibrationTrimManager.ButtonTitles.Length == 11 &&
                UMICalibrationTrimManager.ButtonTitles[3] == "Step: 0.1 deg" &&
                UMICalibrationTrimManager.ButtonTitles[4] == "Adjust -0.1 deg" &&
                UMICalibrationTrimManager.ButtonTitles[7] == "Save both trims",
            "UMI Calibration Trim trim exposes selected-step adjustment controls");
        Require(UMICalibrationTrimManager.ButtonTitles[8] == "Auto left capture" &&
                UMICalibrationTrimManager.ButtonTitles[9] == "Auto right capture" &&
                UMICalibrationTrimManager.ButtonTitles[10] == "Auto calibrate",
            "UMI Calibration Trim trim exposes separate left/right captures and a combined auto solve");
        var scene = EditorSceneManager.OpenPreviewScene(UmiCalibrationTrimScene);
        HmdViveCalibrationView view = null;
        Texture2D rawCameraTexture = null;
        try
        {
            var managers = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<UMICalibrationTrimManager>(true)).ToArray();
            Require(managers.Length == 1, "UMI Calibration Trim trim scene contains exactly one manager");
            Invoke(managers[0], "HandleAction", 0);
            Invoke(managers[0], "HandleAction", 0);
            Invoke(managers[0], "HandleAction", 10);
            Require(Get<string>(managers[0], "m_actionStatus").StartsWith("AUTO BLOCKED"),
                "Auto calibration refuses to overwrite trims without both captured poses");
            Invoke(managers[0], "HandleAction", 0);
            var head = FindHead(scene);
            var spawnHeadPose = new Pose(new Vector3(0.35f, 1.45f, -0.25f),
                Quaternion.Euler(0f, 24f, 0f));
            head.SetPositionAndRotation(spawnHeadPose.position, spawnHeadPose.rotation);
            Set(managers[0], "m_head", head);
            Invoke(managers[0], "LoadCalibrations");
            var prefab = Resources.Load<GameObject>("Robots/igris_c");
            var qpos = HmdStatic("ParseQpos", File.ReadAllText(
                Application.streamingAssetsPath + "/RobotMarkerCalibrationInputs/igris_c/robot_qpos.json"));
            Require((bool)Invoke(managers[0], "CreateRobotAtHmdPose", prefab,
                    File.ReadAllText(Application.streamingAssetsPath + "/Robots/igris_c/igris_c.urdf"), qpos),
                "UMI Calibration Trim trim scene creates the IGRIS-C HOME robot");
            Invoke(managers[0], "UpdateRobotVisualization");
            var robot = Get<Transform>(managers[0], "m_robotRoot");
            var pelvis = (Transform)HmdStatic("FindChild", robot, "pelvis");
            Require(robot != null && robot.gameObject.activeSelf && pelvis != null &&
                    Mathf.Abs(pelvis.position.x - spawnHeadPose.position.x) < 0.00001f &&
                    Mathf.Abs(pelvis.position.z - spawnHeadPose.position.z) < 0.00001f &&
                    Mathf.Abs(pelvis.position.y - 0.86f) < 0.00001f &&
                    Quaternion.Angle(pelvis.rotation, Quaternion.Euler(0f, 24f, 0f)) < 0.01f &&
                    robot.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null),
                "UMI Calibration Trim trim spawns the HOME robot at HMD XZ/yaw with pelvis Y fixed to 0.86m");
            var leftAxes = Get<LineRenderer[]>(managers[0], "m_robotLeftEeAxes");
            var rightAxes = Get<LineRenderer[]>(managers[0], "m_robotRightEeAxes");
            Require(leftAxes.All(axis => axis.positionCount == 2) &&
                    rightAxes.All(axis => axis.positionCount == 2),
                "UMI Calibration Trim trim renders RGB axes on both robot end effectors");
            var mountedRight = managers[0].GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "ViveTracker Robot-mounted RightUMI");
            var mountedLeft = managers[0].GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "ViveTracker Robot-mounted LeftUMI");
            Require(mountedRight.gameObject.activeInHierarchy && mountedLeft.gameObject.activeInHierarchy &&
                    mountedRight.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null) &&
                    mountedRight.GetComponentsInChildren<LineRenderer>(true).Length == 3 &&
                    mountedLeft.GetComponentsInChildren<LineRenderer>(true).Length == 3,
                "UMI Calibration Trim trim renders both rigid mounted tracker meshes and RGB axes");
            Invoke(managers[0], "CreateResolvedEeAxes");
            Invoke(managers[0], "UpdateResolvedEePreview",
                new Pose?(new Pose(pelvis.position + new Vector3(0.55f, 0.25f, 0.15f), Quaternion.identity)),
                new Pose?(new Pose(pelvis.position + new Vector3(-0.55f, 0.25f, 0.15f), Quaternion.identity)));
            Require(Get<LineRenderer[]>(managers[0], "m_rightResolvedEeAxes")
                        .All(axis => axis.positionCount == 2) &&
                    Get<LineRenderer[]>(managers[0], "m_leftResolvedEeAxes")
                        .All(axis => axis.positionCount == 2) &&
                    managers[0].GetComponentsInChildren<Transform>(true)
                        .All(item => item.name != "ViveTracker Right EE" && item.name != "ViveTracker Left EE"),
                "Tracker-resolved Right/Left EE previews use RGB axes only, with no tracker mesh");
            var eeComparison = Get<string>(managers[0], "m_resolvedEeStatus");
            Require(eeComparison.Contains("EE axis angles (deg):\nX 0.0  Y 0.0  Z 0.0") &&
                    eeComparison.Contains("EE distance: 1.100 m"),
                "UMI Calibration Trim trim logs bilateral EE axis-angle deltas and position distance");
            var activeTrims = Get<UmiCalibrationTrimSet>(managers[0], "m_trims");
            activeTrims.Right.RotationDegrees = Vector3.zero;
            activeTrims.Right.TranslationMeters = Vector3.zero;
            Set(managers[0], "m_rotationMode", true);
            Set(managers[0], "m_coarseStep", false);
            Set(managers[0], "m_axis", 0);
            Invoke(managers[0], "HandleAction", 5);
            Invoke(managers[0], "HandleAction", 3);
            Invoke(managers[0], "HandleThumbstickAdjustment", false, true);
            Require(Mathf.Abs(activeTrims.Right.RotationDegrees.x - 1.1f) < 0.0001f,
                "UMI Calibration Trim trim manual actions combine +0.1 and +1 degree rotation steps");
            Invoke(managers[0], "HandleAction", 1);
            Invoke(managers[0], "HandleAction", 3);
            Invoke(managers[0], "HandleAction", 5);
            Invoke(managers[0], "HandleAction", 3);
            Invoke(managers[0], "HandleThumbstickAdjustment", false, true);
            Require(Mathf.Abs(activeTrims.Right.TranslationMeters.x - 0.0011f) < 0.000001f,
                "UMI Calibration Trim trim manual actions combine +0.1 and +1 mm translation steps");
            Invoke(managers[0], "HandleAction", 2);
            Require(Get<int>(managers[0], "m_axis") == 1 &&
                    !Get<bool>(managers[0], "m_rotationMode") &&
                    Get<bool>(managers[0], "m_coarseStep"),
                "UMI Calibration Trim trim manual actions cycle mode, step, and XYZ axis state");
            var light = new GameObject("UMITrimFixtureLight");
            SceneManager.MoveGameObjectToScene(light, scene);
            light.AddComponent<Light>().type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(35f, -25f, 0f);
            head.SetPositionAndRotation(spawnHeadPose.position + spawnHeadPose.rotation * new Vector3(0f, 0f, -2.35f),
                Quaternion.LookRotation(pelvis.position + Vector3.up * 0.25f -
                                        (spawnHeadPose.position + spawnHeadPose.rotation * new Vector3(0f, 0f, -2.35f))));
            view = new HmdViveCalibrationView(head, UMICalibrationTrimManager.ButtonTitles,
                "UMICalibrationTrimCheckUI", 0.06f, 0.12f, true, true);
            view.RequireSelection = true;
            view.SetControllerActions(9, 8, 10, 0);
            Set(managers[0], "m_view", view);
            Invoke(managers[0], "ConfigureSavedArtifacts");
            Set(managers[0], "m_trackerPreview", new ViveTrackerVisualization(managers[0].transform, head));
            Set(managers[0], "m_headTracked", true);
            var right = Get<UmiMarkerCalibrationRecord>(managers[0], "m_rightBase");
            var left = Get<UmiMarkerCalibrationRecord>(managers[0], "m_leftBase");
            var liveRight = new Pose(new Vector3(0.4f, 1f, 0.7f), Quaternion.Euler(12f, 31f, -8f));
            var liveLeft = new Pose(new Vector3(-0.4f, 1f, 0.7f), Quaternion.Euler(-6f, -21f, 14f));
            Set(managers[0], "m_frame", FrameWithTrackers(1, "trim-live", "standing", null,
                ("TRIM-ANKER", "WorldAnker", Pose.identity, true),
                (right.TrackerSerial, "RightUMI", liveRight, true),
                (left.TrackerSerial, "LeftUMI", liveLeft, true)));
            CoordinateCalibrationRuntimeAlignment.Publish(Pose.identity, Pose.identity, "trim-live", "standing");
            Invoke(managers[0], "UpdatePreview");
            var liveAxes = Get<LineRenderer[]>(managers[0], "m_rightResolvedEeAxes");
            var beforeEdit = liveAxes[0].GetPosition(0);
            Set(managers[0], "m_axis", 0);
            Set(managers[0], "m_rotationMode", false);
            Invoke(managers[0], "HandleAction", 5);
            var expectedLiveEe = Compose(liveRight,
                UmiCalibrationTrimStore.Apply(right, activeTrims.Right).TrackerFromMarker);
            Require(Vector3.Distance(liveAxes[0].GetPosition(0), expectedLiveEe.position) < 0.000001f &&
                    Vector3.Distance(liveAxes[0].GetPosition(0), beforeEdit) > 0.0005f &&
                    Get<bool>(managers[0], "m_dirty"),
                "Unsaved manual trim updates live resolved EE axes immediately inside the button action");
            Set(managers[0], "m_rotationMode", true);
            var beforeDirection = liveAxes[1].GetPosition(1) - liveAxes[1].GetPosition(0);
            Invoke(managers[0], "HandleAction", 5);
            Require(Vector3.Angle(beforeDirection, liveAxes[1].GetPosition(1) - liveAxes[1].GetPosition(0)) > 0f &&
                    Vector3.Distance(liveAxes[0].GetPosition(1),
                        expectedLiveEe.position +
                        Compose(liveRight, UmiCalibrationTrimStore.Apply(right, activeTrims.Right).TrackerFromMarker).rotation *
                        Vector3.right * 0.14f) < 0.00001f,
                "Unsaved rotation trim immediately updates live EE orientation");
            Require(Get<TextMesh>(view, "m_status").gameObject.activeSelf,
                "UMI Calibration Trim shows its head-locked status log again");
            Require(Vector3.Distance(Get<GameObject>(view, "m_root").transform.localPosition, Vector3.zero) < 0.00001f,
                "UMI Calibration Trim trim keeps the button UI centered on the HMD view");
            Set(managers[0], "m_receiver", new ViveTrackerStatusReceiver("tcp://127.0.0.1:1", 1f));
            Invoke(managers[0], "UpdateStatus");
            Capture(scene, head, "umi_calibration_trim_scene");
            CheckCapturedAutoTrim(managers[0], view, head, scene, right, left, liveRight, liveLeft);

            rawCameraTexture = new Texture2D(4, 3, TextureFormat.RGB24, false);
            rawCameraTexture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
            rawCameraTexture.Apply();
            view.SetCameraPreview(rawCameraTexture);
            Invoke(view, "ToggleCameraPreview");
            var rawCameraImage = Get<UnityEngine.UI.RawImage>(view, "m_cameraImage");
            Require(rawCameraImage.enabled && rawCameraImage.texture == rawCameraTexture &&
                    Vector2.Distance(rawCameraImage.rectTransform.sizeDelta, new Vector2(720f, 540f)) < 0.01f,
                "UMI Calibration Trim trim shows the large 4:3 raw-camera panel when toggled on");
            Capture(scene, head, "umi_calibration_trim_raw_camera_on");
            CheckTrimRawCameraOverlay(managers[0], view, head, right, left, liveRight, liveLeft);
        }
        finally
        {
            view?.Dispose();
            if (rawCameraTexture != null) UnityEngine.Object.DestroyImmediate(rawCameraTexture);
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckTrimRawCameraOverlay(UMICalibrationTrimManager manager,
        HmdViveCalibrationView view, Transform head, UmiMarkerCalibrationRecord right,
        UmiMarkerCalibrationRecord left, Pose rightTracker, Pose leftTracker)
    {
        using var overlay = new ViveTrackerCameraOverlay(manager.transform);
        Set(manager, "m_cameraOverlay", overlay);
        var worldFromSteamVr = new Pose(new Vector3(0.25f, 0.05f, 0.2f), Quaternion.Euler(0f, 17f, 0f));
        var projection = new MarkerBoardCalibrationCameraProjection(
            new Pose(new Vector3(0.2f, 1.1f, -0.6f), Quaternion.Euler(3f, 8f, 0f)),
            new Vector2Int(640, 480), 500f, 500f, 320f, 240f);
        var frame = AutoTrimFrame(21, right, left, rightTracker, leftTracker, true, true);
        try
        {
            Set(manager, "m_frame", frame);
            Set(manager, "m_fixedWorldAnkerWorld", null);
            Set(manager, "m_lastWorldAnkerSteamVr", null);
            Set(manager, "m_fixedWorldAnkerSerial", null);
            Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, Pose.identity, "trim-live", "standing"),
                "Trim raw-camera fixture publishes its nonidentity alignment");
            Invoke(manager, "UpdatePreview");
            Invoke(manager, "RenderRawCameraOverlay", projection);
            var overlayCamera = Get<Camera>(overlay, "m_camera").transform;
            var overlayImage = Get<UnityEngine.UI.RawImage>(view, "m_cameraOverlayImage");
            var meshes = overlayCamera.parent.GetComponentsInChildren<Transform>(true)
                .Where(item => item.name.StartsWith("ViveTracker ", StringComparison.Ordinal)).ToArray();
            var cameraFromWorld = Inverse(projection.WorldCamera);
            foreach (var tracker in new[] { (right.TrackerSerial, rightTracker), (left.TrackerSerial, leftTracker) })
            {
                var mesh = meshes.Single(item => item.name == "ViveTracker " + tracker.Item1);
                var expected = Compose(cameraFromWorld, Compose(worldFromSteamVr, tracker.Item2));
                Require(mesh.gameObject.activeInHierarchy &&
                        mesh.GetComponentsInChildren<MeshFilter>(true).Any(item => item.sharedMesh != null) &&
                        Vector3.Distance(overlayCamera.InverseTransformPoint(mesh.position), expected.position) < 0.003f,
                    "Trim raw camera projects a live tracker mesh through the locked alignment: " + tracker.Item1);
            }
            var leftAxes = Get<LineRenderer[]>(overlay, "m_leftEeAxes");
            var rightAxes = Get<LineRenderer[]>(overlay, "m_rightEeAxes");
            Require(leftAxes.Concat(rightAxes).All(axis => axis.positionCount == 2) &&
                    overlayImage.enabled && overlayImage.texture == overlay.Texture &&
                    overlay.Texture is RenderTexture rendered && HasVisiblePixels(rendered) && HasAxisColors(rendered),
                "Trim raw-camera image contains transparent tracker meshes and visible RGB EE axes");
            Capture(manager.gameObject.scene, head, "umi_calibration_trim_raw_camera_overlay");

            var before = overlayCamera.InverseTransformPoint(rightAxes[0].GetPosition(0));
            var trims = Get<UmiCalibrationTrimSet>(manager, "m_trims");
            trims.Right.TranslationMeters += new Vector3(0.03f, 0.01f, 0f);
            trims.Right.RotationDegrees += new Vector3(0f, 0f, 12f);
            Invoke(manager, "ApplyTrims");
            Invoke(manager, "RenderRawCameraOverlay", projection);
            var expectedEe = Compose(cameraFromWorld, Compose(worldFromSteamVr,
                Compose(rightTracker, UmiCalibrationTrimStore.Apply(right, trims.Right).TrackerFromMarker)));
            Require(Vector3.Distance(overlayCamera.InverseTransformPoint(rightAxes[0].GetPosition(0)),
                        expectedEe.position) < 0.003f &&
                    Vector3.Distance(before, overlayCamera.InverseTransformPoint(rightAxes[0].GetPosition(0))) > 0.02f &&
                    Vector3.Distance(overlayCamera.InverseTransformPoint(rightAxes[1].GetPosition(1)),
                        expectedEe.position + expectedEe.rotation * Vector3.up * 0.14f) < 0.003f,
                "Unsaved trim translation and rotation update raw-camera EE axes using active values");
            Capture(manager.gameObject.scene, head, "umi_calibration_trim_raw_camera_unsaved");

            Set(manager, "m_frame", AutoTrimFrame(22, right, left, rightTracker, leftTracker, false, true));
            Invoke(manager, "UpdatePreview");
            Invoke(manager, "RenderRawCameraOverlay", projection);
            Require(rightAxes.All(axis => axis.positionCount == 0) &&
                    leftAxes.All(axis => axis.positionCount == 2) &&
                    !meshes.Single(item => item.name == "ViveTracker " + right.TrackerSerial).gameObject.activeSelf,
                "Trim raw camera hides only the unavailable tracker and EE");

            foreach (var state in new[] { "raw camera off", "tracking lost", "frame missing", "alignment cleared" })
            {
                Set(manager, "m_frame", frame);
                Set(manager, "m_headTracked", state != "tracking lost");
                if (state == "raw camera off") Invoke(view, "ToggleCameraPreview");
                if (state == "frame missing") Set(manager, "m_frame", null);
                if (state == "alignment cleared") CoordinateCalibrationRuntimeAlignment.Invalidate("trim raw-camera fixture");
                Invoke(manager, "UpdatePreview");
                Invoke(manager, "RenderRawCameraOverlay", projection);
                Require(overlay.Texture == null && !overlayImage.enabled &&
                        leftAxes.Concat(rightAxes).All(axis => axis.positionCount == 0),
                    "Trim raw camera clears stale overlay when " + state);
                if (!view.CameraPreviewVisible) Invoke(view, "ToggleCameraPreview");
            }
        }
        finally
        {
            view.SetCameraOverlay(null);
            Set(manager, "m_cameraOverlay", null);
        }
    }

    private static void CheckAutoTrimTargets(UmiMarkerCalibrationRecord right,
        UmiMarkerCalibrationRecord left)
    {
        var solveRotation = typeof(UMICalibrationTrimManager).GetMethod("SolveAutoRotation",
            BindingFlags.Static | BindingFlags.NonPublic);
        var solvePosition = typeof(UMICalibrationTrimManager).GetMethod("SolveAutoPosition",
            BindingFlags.Static | BindingFlags.NonPublic);
        var solveTargets = typeof(UMICalibrationTrimManager).GetMethod("TrySolveAutoPositionTargets",
            BindingFlags.Static | BindingFlags.NonPublic);
        var assembly = typeof(DataCollectionManager).Assembly;
        var poseType = assembly.GetType("PassthroughCameraSamples.RealTrajectorySend.PoseValue");
        var toUrdf = assembly.GetType("PassthroughCameraSamples.RealTrajectorySend.RealTrajectorySendControllerPoseService")
            .GetMethod("UnityRobotBasePoseToUrdfPose", BindingFlags.Static | BindingFlags.NonPublic);
        var worldBase = new Pose(new Vector3(1.2f, 0.8f, -0.4f), Quaternion.Euler(23f, -41f, 9f));
        var trackers = new[] { DiversePose(3), DiversePose(9) };
        var midpoint = (trackers[0].position + trackers[1].position) * 0.5f;
        var normal = (trackers[0].position - trackers[1].position).normalized;
        var tangent = Vector3.Cross(normal, Vector3.up).normalized * 0.15f;
        var currentLeft = midpoint + tangent - normal * 0.3f;
        var currentRight = midpoint + tangent * 2f + normal * 0.2f;
        var center = midpoint + tangent * 1.6f;
        var targetArgs = new object[] { trackers[0].position, trackers[1].position,
            currentRight, currentLeft, default(Vector3), default(Vector3) };
        Require((bool)solveTargets.Invoke(null, targetArgs),
            "Pos auto finds an oblique EE-line intersection with the tracker midpoint plane");
        var targets = new[] { (Vector3)targetArgs[4], (Vector3)targetArgs[5] };
        Require(Vector3.Distance(targets[0], center + normal * (Box265PalmContactEeGapMeters * 0.5f)) < 0.000001f &&
                Vector3.Distance(targets[1], center - normal * (Box265PalmContactEeGapMeters * 0.5f)) < 0.000001f,
            "Pos auto preserves the EE-line plane intersection rather than the raw tracker midpoint");
        var invalidArgs = new object[] { trackers[0].position, trackers[1].position,
            midpoint + tangent, midpoint - tangent, default(Vector3), default(Vector3) };
        Require(!(bool)solveTargets.Invoke(null, invalidArgs),
            "Pos auto rejects an EE line parallel to the midpoint plane without targets");
        invalidArgs[2] = invalidArgs[3];
        Require(!(bool)solveTargets.Invoke(null, invalidArgs), "Pos auto rejects coincident EEs");
        invalidArgs[0] = invalidArgs[1];
        invalidArgs[2] = currentRight;
        Require(!(bool)solveTargets.Invoke(null, invalidArgs), "Pos auto rejects coincident trackers");
        var trims = new UmiCalibrationTrimSet();
        var bases = new[] { right, left };
        var root = Path.Combine(Output, "auto-trim-" + Guid.NewGuid().ToString("N"));
        try
        {
            for (var i = 0; i < 2; i++)
            {
                var trim = i == 0 ? trims.Right : trims.Left;
                trim.RotationDegrees = (Vector3)solveRotation.Invoke(null,
                    new object[] { trackers[i], worldBase.rotation, bases[i], i == 0 });
                trim.TranslationMeters = (Vector3)solvePosition.Invoke(null,
                    new object[] { trackers[i], bases[i], targets[i] });
            }
            UmiCalibrationTrimStore.Save(root, trims);
            Require(UmiCalibrationTrimStore.TryLoad(root, out var loaded, out _),
                "Auto calibration trims including rotations beyond manual limits persist and reload");
            var ees = new Pose[2];
            for (var i = 0; i < 2; i++)
            {
                ees[i] = Compose(trackers[i], UmiCalibrationTrimStore.Apply(bases[i],
                    i == 0 ? loaded.Right : loaded.Left).TrackerFromMarker);
                var relative = Compose(Inverse(worldBase), ees[i]);
                var wirePose = toUrdf.Invoke(null, new[] {
                    Activator.CreateInstance(poseType, relative.position, relative.rotation) });
                var actual = (Quaternion)poseType.GetField("rotation").GetValue(wirePose);
                var expected = Source175Frame228Rotation(i == 0);
                Require(Quaternion.Angle(actual, expected) < 0.05f,
                    (i == 0 ? "Right" : "Left") + " auto rotation matches requested URDF quaternion through actual publisher basis conversion");
            }
            Require(Mathf.Abs(Vector3.Distance(ees[0].position, ees[1].position) - Box265PalmContactEeGapMeters) < 0.000001f &&
                    Vector3.Distance((ees[0].position + ees[1].position) * 0.5f, center) < 0.000001f &&
                    Vector3.Cross(ees[0].position - ees[1].position, normal).magnitude < 0.000001f,
                "Reloaded auto trims yield box-derived palm-contact spacing parallel to trackers about the EE-line plane intersection");
            targetArgs[2] = ees[0].position;
            targetArgs[3] = ees[1].position;
            Require((bool)solveTargets.Invoke(null, targetArgs) &&
                    Vector3.Distance((Vector3)targetArgs[4], ees[0].position) < 0.000001f &&
                    Vector3.Distance((Vector3)targetArgs[5], ees[1].position) < 0.000001f,
                "Repeated pos auto preserves the already corrected EE positions");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }
}
