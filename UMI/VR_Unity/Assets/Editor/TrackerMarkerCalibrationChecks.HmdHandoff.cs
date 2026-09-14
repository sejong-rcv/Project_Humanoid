using System.IO;
using System.Linq;
using System.Reflection;
using PassthroughCameraSamples.Calibration2;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration1Trim;
using PassthroughCameraSamples.UMICalibration2;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using Object = UnityEngine.Object;

public static partial class TrackerMarkerCalibrationChecks
{
    private static void CheckHmdCalibrationHandoff()
    {
        const string path = "Assets/PassthroughCameraApiSamples/HmdIgrisTrajectory/Trajectory Send.unity";
        var scene = EditorSceneManager.OpenPreviewScene(path);
        HmdIgrisTrajectoryManager manager = null;
        ViveTrackerVisualization preview = null;
        ViveTrackerStatusReceiver receiver = null;
        ViveTrackerCameraOverlay rawCameraOverlay = null;
        Texture2D rawCameraTexture = null;
        try
        {
            manager = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<HmdIgrisTrajectoryManager>(true)).Single();
            var head = FindHead(scene);
            Set(manager, "m_head", head);
            Invoke(manager, "CreateHeadLockedUi");
            CheckHmdRuntimeControls(scene, manager, head);
            rawCameraTexture = new Texture2D(4, 3, TextureFormat.RGB24, false);
            rawCameraTexture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
            rawCameraTexture.Apply();
            preview = new ViveTrackerVisualization(manager.transform, head);
            receiver = new ViveTrackerStatusReceiver("tcp://127.0.0.1:19553", 0.15d);
            Set(manager, "m_viveTrackerVisualization", preview);
            Set(manager, "m_viveTrackerReceiver", receiver);

            var root = new GameObject("HmdHandoffRobotFixture").transform;
            SceneManager.MoveGameObjectToScene(root.gameObject, scene);
            var prefab = Resources.Load<GameObject>("Robots/igris_c");
            Require(prefab != null, "HMD integration uses the shipped IGRIS-C prefab");
            var robot = Object.Instantiate(prefab, root).transform;
            HmdStatic("DisableArticulationSimulation", robot);
            var leftEeLink = (Transform)HmdStatic("EnsureEndEffectorLink", robot,
                "end_effector_left", "l_hand_dc15_a01_horn_dummy_2");
            var rightEeLink = (Transform)HmdStatic("EnsureEndEffectorLink", robot,
                "end_effector_right", "r_hand_dc15_a01_horn_dummy_2");
            Require(leftEeLink != null && rightEeLink != null &&
                    Vector3.Distance(leftEeLink.localPosition, new Vector3(0f, -0.0082f, 0f)) < 0.00001f &&
                    Vector3.Distance(rightEeLink.localPosition, new Vector3(0f, -0.0082f, 0f)) < 0.00001f,
                "HMD materializes both new URDF end-effector links on the runtime robot");
            var qpos = HmdStatic("ParseQpos", File.ReadAllText(
                Application.streamingAssetsPath + "/RobotMarkerCalibrationInputs/igris_c/robot_qpos.json"));
            var fk = typeof(HmdIgrisTrajectoryManager).Assembly.GetType("PassthroughCameraSamples.RobotUrdfFkApplier")
                .GetMethod("TryApplyQposToLinkTransforms", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
            var fkArgs = new object[] { robot, File.ReadAllText(Application.streamingAssetsPath +
                "/Robots/igris_c/igris_c.urdf"), qpos, null, null };
            Require((bool)fk.Invoke(null, fkArgs), "HMD integration applies real IGRIS-C HOME FK: " + fkArgs[4]);
            robot.SetLocalPositionAndRotation(new Vector3(0.12f, 0.07f, -0.05f), Quaternion.Euler(7f, 19f, -3f));
            var pelvis = (Transform)HmdStatic("FindChild", robot, "pelvis");
            var robotBase = (Transform)HmdStatic("FindChild", robot, "base_link");
            Require(pelvis != null && robotBase != null,
                "HMD resolves pelvis and base links through the production hierarchy lookup");
            Set(manager, "m_robotRoot", root);
            Set(manager, "m_robotBase", robotBase);
            Set(manager, "m_robotPelvis", pelvis);
            Set(manager, "m_robotLeftWrist", leftEeLink);
            Set(manager, "m_robotRightWrist", rightEeLink);
            Set(manager, "m_rootToPelvis", HmdStatic("RelativePose", root, pelvis));
            Require(Vector3.Distance(root.position, pelvis.position) > 0.01f &&
                Quaternion.Angle(root.rotation, pelvis.rotation) > 1f,
                "HMD fixture requires nonidentity root-to-pelvis translation and rotation correction");
            Require(robot.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null),
                "HMD scene contains the real robot render meshes");
            var light = new GameObject("HmdHandoffFixtureLight");
            SceneManager.MoveGameObjectToScene(light, scene);
            light.AddComponent<Light>().type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(35f, -25f, 0f);
            Invoke(manager, "CreateRobotPreview");

            var y = new Pose(new Vector3(0.15f, 0.04f, 0.2f), Quaternion.Euler(3f, 22f, -2f));
            var marker = new Pose(new Vector3(0.45f, 1.0f, 2.0f), Quaternion.Euler(12f, 20f, -7f));
            var first = new Pose(new Vector3(-0.2f, 1.25f, 1.2f), Quaternion.Euler(12f, 41f, -6f));
            var second = new Pose(new Vector3(0.35f, 1.0f, 1.35f), Quaternion.Euler(-9f, 13f, 20f));
            var frame = FrameWithTrackers(1, "hmd-handoff", "standing", null,
                (TestSerial, "WorldAnker", first, true), ("HMD-OTHER", "RightHand", second, true));
            Require(TrackerMarkerRuntimeAlignment.Publish(y, marker, frame.StreamId, frame.Origin),
                "HMD receives a known Calibration2 session Y and world marker");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "PlaceRobotFromCalibration");
            foreach (var entry in frame.SteamVrPoses)
            {
                var tracker = manager.GetComponentsInChildren<Transform>(true)
                    .Single(item => item.name == "ViveTracker " + entry.Key);
                Require(tracker.gameObject.activeInHierarchy && PoseNear(new Pose(tracker.position, tracker.rotation),
                    Compose(y, ViveTrackerStatusFrame.ToUnityPose(entry.Value))),
                    "HMD renders tracker " + entry.Key + " at Calibration2 Y * converted raw pose");
            }
            var yaw = Quaternion.LookRotation(Vector3.ProjectOnPlane(marker.rotation * Vector3.forward, Vector3.up), Vector3.up);
            var expectedPosition = marker.position + yaw * new Vector3(-0.5f, 0f, 0.5f);
            expectedPosition.y = 0.86f;
            var expectedPelvis = new Pose(expectedPosition, yaw);
            Require(PoseNear(new Pose(pelvis.position, pelvis.rotation), expectedPelvis),
                "Real robot pelvis follows horizontal marker offset and fixed 0.86m height after root correction");
            CheckHmdUmiEeHandoff(manager, y, marker);
            var rawLeftUmiEe = Get<Pose?>(manager, "m_leftUmiEeWorld");
            var rawRightUmiEe = Get<Pose?>(manager, "m_rightUmiEeWorld");
            Invoke(manager, "UpdateStatusText");
            Set(manager, "m_rawCameraVisible", true);
            Invoke(manager, "SetRawCameraButtonVisual", false, 0f);
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            var rawCameraImage = Get<RawImage>(manager, "m_rawCameraImage");
            rawCameraImage.texture = rawCameraTexture;
            rawCameraImage.enabled = true;
            Get<TextMesh>(manager, "m_rawCameraWaiting").gameObject.SetActive(false);
            rawCameraOverlay = new ViveTrackerCameraOverlay(manager.transform);
            Require(rawLeftUmiEe.HasValue && rawRightUmiEe.HasValue,
                "Trajectory Send has both calibrated UMI EE poses before raw-camera compositing");
            var rawEeCenter = (rawLeftUmiEe.Value.position + rawRightUmiEe.Value.position) * 0.5f;
            rawCameraOverlay.Update(frame, y,
                new TrackerMarkerCameraProjection(new Pose(rawEeCenter - Vector3.forward * 1.5f,
                        Quaternion.identity), new Vector2Int(640, 480),
                    500f, 500f, 320f, 240f), true,
                rawLeftUmiEe, rawRightUmiEe);
            var rawOverlayImage = Get<RawImage>(manager, "m_rawCameraTrackerOverlayImage");
            rawOverlayImage.texture = rawCameraOverlay.Texture;
            rawOverlayImage.enabled = rawCameraOverlay.Texture != null;
            Require(rawOverlayImage.enabled &&
                    manager.GetComponentsInChildren<LineRenderer>(true)
                        .Count(item => item.name.StartsWith("Raw Camera UMI EE ") && item.positionCount == 2) == 6,
                "Trajectory Send raw-camera panel composites both trim-adjusted UMI EE RGB axis triads");
            Require(manager.GetComponentsInChildren<TextMesh>(true)
                    .Where(label => label.name == "SerialLabel")
                    .All(label => !label.gameObject.activeSelf),
                "Trajectory Send hides world tracker labels while the raw-camera overlay is open");
            Capture(scene, head, "hmd_raw_preview_on");
            rawCameraImage.enabled = false;
            rawOverlayImage.enabled = false;
            rawCameraOverlay.Hide();
            Set(manager, "m_rawCameraVisible", false);
            Invoke(manager, "SetRawCameraButtonVisual", false, 0f);
            Capture(scene, head, "hmd_handoff_applied");
            var initialHead = new Pose(head.position, head.rotation);
            head.SetPositionAndRotation(head.position + new Vector3(0.7f, 0.2f, -0.4f), Quaternion.Euler(0f, 65f, 0f));
            Invoke(manager, "UpdatePelvisPlacement");
            Require(PoseNear(new Pose(pelvis.position, pelvis.rotation), expectedPelvis),
                "Update pelvis retains marker placement after HMD movement");
            head.SetPositionAndRotation(initialHead.position, initialHead.rotation);

            Invoke(manager, "ApplyCalibrationFrame", null, true);
            Require(TrackerMarkerRuntimeAlignment.TryGet(out var retained) && PoseNear(retained.WorldFromSteamVr, y) &&
                root.gameObject.activeSelf && Get<bool>(manager, "m_robotPlaced") && HmdTrackersHidden(manager),
                "Missing/stale receiver frame hides live tracker poses and retains Y and robot placement");
            Invoke(manager, "UpdateStatusText");
            Capture(scene, head, "hmd_handoff_missing_frame");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            TrackerMarkerRuntimeAlignment.Invalidate("integration invalidation");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "PlaceRobotFromCalibration");
            Require(!root.gameObject.activeSelf && !Get<bool>(manager, "m_robotPlaced") &&
                    HmdTrackersHidden(manager) && HmdMountedTrackersHidden(manager),
                "Invalidated session hides real robot and all trackers without HMD-relative fallback");
            Invoke(manager, "UpdateStatusText");
            Capture(scene, head, "hmd_handoff_invalidated");
            TrackerMarkerRuntimeAlignment.Publish(y, marker, frame.StreamId, frame.Origin);
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "ApplyCalibrationFrame", Frame(first, 2, "hmd-new-stream"), true);
            Require(!TrackerMarkerRuntimeAlignment.TryGet(out _) && !root.gameObject.activeSelf &&
                    HmdTrackersHidden(manager) && HmdMountedTrackersHidden(manager),
                "Changed live stream invalidates alignment and hides robot and trackers");
            Invoke(manager, "UpdateStatusText");
            Capture(scene, head, "hmd_handoff_stream_changed");
        }
        finally
        {
            if (manager != null)
            {
                Set(manager, "m_viveTrackerVisualization", null);
                Set(manager, "m_viveTrackerReceiver", null);
            }
            preview?.Dispose();
            receiver?.Dispose();
            rawCameraOverlay?.Dispose();
            if (rawCameraTexture != null) Object.DestroyImmediate(rawCameraTexture);
            TrackerMarkerRuntimeAlignment.Invalidate("HMD integration fixture complete");
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckHmdUmiEeHandoff(HmdIgrisTrajectoryManager manager, Pose worldFromSteamVr,
        Pose worldMarker)
    {
        var rightTracker = new Pose(new Vector3(0.21f, 1.22f, 0.65f), Quaternion.Euler(4f, 28f, -6f));
        var leftTracker = new Pose(new Vector3(-0.19f, 1.18f, 0.58f), Quaternion.Euler(-8f, -24f, 5f));
        var rightMount = new Pose(new Vector3(0.03f, -0.02f, 0.08f), Quaternion.Euler(6f, 17f, -4f));
        var leftMount = new Pose(new Vector3(-0.04f, 0.01f, 0.07f), Quaternion.Euler(-5f, -18f, 3f));
        var frame = FrameWithTrackers(3, "hmd-handoff", "standing", null,
            ("RIGHT-UMI", "RightUMI", rightTracker, true),
            ("LEFT-UMI", "LeftUMI", leftTracker, true));
        var rightBase = new UmiTrackerMarkerCalibrationRecord
        {
            TrackerRole = UmiTrackerMarkerCalibrationStore.RightRole,
            TrackerSerial = "RIGHT-UMI",
            MarkerFromTracker = rightMount,
            TrackerFromMarker = Inverse(rightMount)
        };
        var leftBase = new UmiTrackerMarkerCalibrationRecord
        {
            TrackerRole = UmiTrackerMarkerCalibrationStore.LeftRole,
            TrackerSerial = "LEFT-UMI",
            MarkerFromTracker = leftMount,
            TrackerFromMarker = Inverse(leftMount)
        };
        var rightAdjusted = UmiCalibration1TrimStore.Apply(rightBase,
            new UmiCalibration1TransformTrim
            {
                RotationDegrees = new Vector3(0.4f, -0.2f, 0.3f),
                TranslationMeters = new Vector3(0.002f, -0.001f, 0.003f)
            });
        var leftAdjusted = UmiCalibration1TrimStore.Apply(leftBase,
            new UmiCalibration1TransformTrim
            {
                RotationDegrees = new Vector3(-0.3f, 0.5f, -0.2f),
                TranslationMeters = new Vector3(-0.002f, 0.003f, -0.001f)
            });
        Set(manager, "m_rightUmiCalibration", rightAdjusted);
        Set(manager, "m_leftUmiCalibration", leftAdjusted);
        Set(manager, "m_umiCalibrationSource", "Calibration1+saved trim");
        Require(TrackerMarkerRuntimeAlignment.Publish(worldFromSteamVr, worldMarker,
            frame.StreamId, frame.Origin), "HMD UMI fixture publishes current Calibration2 alignment");
        Invoke(manager, "ApplyCalibrationFrame", frame, true);
        var rightEe = Get<Pose?>(manager, "m_rightUmiEeWorld");
        var leftEe = Get<Pose?>(manager, "m_leftUmiEeWorld");
        Require(rightEe.HasValue && leftEe.HasValue &&
                PoseNear(rightEe.Value, Compose(worldFromSteamVr,
                    Compose(rightTracker, rightAdjusted.TrackerFromMarker))) &&
                PoseNear(leftEe.Value, Compose(worldFromSteamVr,
                    Compose(leftTracker, leftAdjusted.TrackerFromMarker))),
            "HMD uses saved RightUMI/LeftUMI constants as calibrated world EE targets, not controllers");
        Invoke(manager, "UpdateRobotPreviewAxes");
        var rightAxes = Get<LineRenderer[]>(manager, "m_targetRightEeAxes");
        var leftAxes = Get<LineRenderer[]>(manager, "m_targetLeftEeAxes");
        Require(rightAxes.All(axis => axis.enabled && axis.gameObject.layer == 29) &&
                leftAxes.All(axis => axis.enabled && axis.gameObject.layer == 29),
            "Trajectory Send shows both calibrated UMI EE RGB axes in the main world view");
        var worldAxes = Get<LineRenderer[]>(manager, "m_worldOriginAxes");
        Require(worldAxes.All(axis => axis.enabled && axis.gameObject.layer == 29) &&
                Vector3.Distance(worldAxes[0].GetPosition(0), Vector3.zero) < 0.00001f &&
                Vector3.Distance(worldAxes[1].GetPosition(0), Vector3.zero) < 0.00001f &&
                Vector3.Distance(worldAxes[2].GetPosition(0), Vector3.zero) < 0.00001f,
            "Trajectory Send shows persistent RGB axes at the VR world origin");
        var mountedRight = manager.GetComponentsInChildren<Transform>(true)
            .Single(item => item.name == "ViveTracker Robot-mounted RightUMI");
        var mountedLeft = manager.GetComponentsInChildren<Transform>(true)
            .Single(item => item.name == "ViveTracker Robot-mounted LeftUMI");
        Require(mountedRight.gameObject.activeInHierarchy && mountedLeft.gameObject.activeInHierarchy &&
                PoseNear(new Pose(mountedRight.position, mountedRight.rotation),
                    Compose(new Pose(Get<Transform>(manager, "m_robotRightWrist").position,
                            Get<Transform>(manager, "m_robotRightWrist").rotation),
                        rightAdjusted.MarkerFromTracker)) &&
                PoseNear(new Pose(mountedLeft.position, mountedLeft.rotation),
                    Compose(new Pose(Get<Transform>(manager, "m_robotLeftWrist").position,
                            Get<Transform>(manager, "m_robotLeftWrist").rotation),
                        leftAdjusted.MarkerFromTracker)) &&
                mountedRight.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null) &&
                mountedRight.GetComponentsInChildren<LineRenderer>(true).Length == 3 &&
                mountedLeft.GetComponentsInChildren<LineRenderer>(true).Length == 3,
            "Trajectory Send renders both rigid EE-mounted tracker meshes and RGB axes");

        var rightOnly = FrameWithTrackers(4, "hmd-handoff", "standing", null,
            ("RIGHT-UMI", "RightUMI", rightTracker, true));
        Invoke(manager, "ApplyCalibrationFrame", rightOnly, true);
        Require(Get<Pose?>(manager, "m_rightUmiEeWorld").HasValue &&
                !Get<Pose?>(manager, "m_leftUmiEeWorld").HasValue,
            "HMD clears a missing LeftUMI target instead of reusing a stale ZMQ EE pose");
        Invoke(manager, "ApplyCalibrationFrame", frame, true);
    }

    private static object HmdStatic(string name, params object[] args) => typeof(HmdIgrisTrajectoryManager)
        .GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static).Invoke(null, args);

    private static bool HmdTrackersHidden(HmdIgrisTrajectoryManager manager) => manager
        .GetComponentsInChildren<Transform>(true).Where(item => item.name.StartsWith("ViveTracker "))
        .Where(item => !item.name.StartsWith("ViveTracker Robot-mounted "))
        .All(item => !item.gameObject.activeInHierarchy);

    private static bool HmdMountedTrackersHidden(HmdIgrisTrajectoryManager manager) => manager
        .GetComponentsInChildren<Transform>(true)
        .Where(item => item.name.StartsWith("ViveTracker Robot-mounted "))
        .All(item => !item.gameObject.activeInHierarchy);

    private static void CheckHmdRuntimeControls(Scene scene, HmdIgrisTrajectoryManager manager, Transform head)
    {
        var names = head.GetComponentsInChildren<Transform>(true).Select(item => item.name).ToArray();
        Require(!names.Contains("PlayIgrisTrajectoryButton") && !names.Contains("UpdateIgrisPelvisButton"),
            "HMD hides Play trajectory and Update pelvis buttons without removing their runtime features");
        Require(!names.Contains("LoadUmiCalibration1Button") && !names.Contains("LoadUmiCalibration2Button"),
            "Trajectory Send hides the manual UMI calibration load buttons");
        Require(!names.Contains("ReapplyViveCalibrationButton"),
            "Trajectory Send hides the Coordinate Calibration navigation button");
        Require(Vector3.Distance(Get<TextMesh>(manager, "m_statusText").transform.localScale,
                    Vector3.one * 0.006f) < 0.00001f,
            "Trajectory Send status log renders at exactly twice its previous world scale");
        Require(Vector2.Distance(Get<RectTransform>(manager, "m_rawCameraPreviewRect").sizeDelta,
                    new Vector2(600f, 450f)) < 0.01f,
            "Trajectory Send creates the enlarged 4:3 raw-camera panel");
        Require(Vector3.Distance(Get<RectTransform>(manager, "m_rawCameraPreviewRect").localPosition,
                    new Vector3(0.40f, -0.18f, 0.78f)) < 0.00001f &&
                Vector3.Distance(Get<Collider>(manager, "m_rawCameraButtonCollider").transform.localPosition,
                    new Vector3(0.40f, 0.04f, 0.80f)) < 0.00001f,
            "Trajectory Send keeps the enlarged raw-camera panel clear of the populated status log");
        var assembly = typeof(HmdIgrisTrajectoryManager).Assembly;
        Require(assembly.GetType("PassthroughCameraSamples.HmdIgrisTrajectory.UmiCalibration1Loader") != null,
            "HMD includes a parser for the packaged joint UMI calibration JSON");
        Require(assembly.GetType("PassthroughCameraSamples.HmdIgrisTrajectory.HmdIgrisRobotPlacementStore") != null,
            "HMD includes marker-relative robot placement persistence");
        var asset = Resources.Load<TextAsset>(UmiCalibration1Loader.ResourcePath);
        Require(UmiCalibration1Loader.TryLoad(asset, out var right, out var left, out var loadStatus) &&
                right.TrackerRole == "RightUMI" && left.TrackerRole == "LeftUMI" &&
                right.TrackerSerial == "LHR-1ACF12A4" && left.TrackerSerial == "LHR-CD4A0D5E",
            "load umicalibration1 parses the packaged role-pinned tracker-to-EE constants: " + loadStatus);
        Require(Vector3.Distance(right.TrackerFromMarker.position,
                    new Vector3(-0.00810085f, 0.04162506f, -0.05719537f)) < 0.00001f &&
                PoseNear(right.MarkerFromTracker, Inverse(right.TrackerFromMarker)),
            "Calibration1 converts its tracker-to-EE translation and inverse consistently into Unity axes");
        var placementRoot = Path.Combine(Output, "hmd-placement-store");
        var markerFromPelvis = new Pose(new Vector3(-0.4f, 0.8f, 0.6f), Quaternion.Euler(0f, 15f, 0f));
        try
        {
            HmdIgrisRobotPlacementStore.Save(placementRoot, markerFromPelvis);
            Require(HmdIgrisRobotPlacementStore.TryLoad(placementRoot, out var loadedPlacement, out _) &&
                    PoseNear(loadedPlacement, markerFromPelvis),
                "HMD saves and reloads the adjusted pelvis pose relative to the marker");
        }
        finally
        {
            HmdIgrisRobotPlacementStore.Delete(placementRoot);
            if (Directory.Exists(placementRoot)) Directory.Delete(placementRoot);
        }
        var urdf = File.ReadAllText(Application.streamingAssetsPath + "/Robots/igris_c/igris_c.urdf");
        Require(urdf.Contains("end_effector_left") && urdf.Contains("end_effector_right"),
            "IGRIS-C runtime URDF includes both explicit end-effector links");
    }
}
