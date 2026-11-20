using System;
using System.IO;
using System.Linq;
using System.Reflection;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using Object = UnityEngine.Object;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckHmdPosePublisherLifecycle()
    {
        var assembly = typeof(DataCollectionManager).Assembly;
        var publisherType = assembly.GetType(
            "PassthroughCameraSamples.DataCollection.PoseOnlyZmqPublisher");
        var poseType = assembly.GetType("PassthroughCameraSamples.RealTrajectorySend.PoseValue");
        Require(publisherType != null && poseType != null,
            "Data Collection exposes its pose publisher and pose value to the runtime assembly");
        var start = publisherType.GetMethod("Start", BindingFlags.Instance | BindingFlags.Public);
        var update = publisherType.GetMethod("Update", BindingFlags.Instance | BindingFlags.Public);
        var lastError = publisherType.GetProperty("LastError", BindingFlags.Instance | BindingFlags.Public);
        var seeds = new System.Collections.Generic.Dictionary<string, float>();
        IDisposable failedPublisher = null;
        IDisposable firstPublisher = null;
        IDisposable reboundPublisher = null;
        try
        {
            failedPublisher = (IDisposable)Activator.CreateInstance(
                publisherType, seeds, "invalid://trajectory-publisher", 60f);
            var failedStartArgs = new object[] { null };
            Require(!(bool)start.Invoke(failedPublisher, failedStartArgs) &&
                    ((string)failedStartArgs[0]).StartsWith("NetMQ bind failed:"),
                "Trajectory publisher fixture produces a real bind failure");
            var pose = Activator.CreateInstance(poseType);
            update.Invoke(failedPublisher, new[] { pose, pose, null, null });
            Require(((string)lastError.GetValue(failedPublisher)).StartsWith("NetMQ bind failed:"),
                "A missing tracker frame does not hide the trajectory publisher bind failure");

            const string bind = "tcp://127.0.0.1:19579";
            firstPublisher = (IDisposable)Activator.CreateInstance(publisherType, seeds, bind, 60f);
            var firstStartArgs = new object[] { null };
            Require((bool)start.Invoke(firstPublisher, firstStartArgs),
                "Trajectory publisher fixture binds its first socket: " + firstStartArgs[0]);
            firstPublisher.Dispose();
            firstPublisher = null;
            reboundPublisher = (IDisposable)Activator.CreateInstance(publisherType, seeds, bind, 60f);
            var reboundStartArgs = new object[] { null };
            Require((bool)start.Invoke(reboundPublisher, reboundStartArgs),
                "Trajectory publisher releases its port before immediate scene re-entry: " + reboundStartArgs[0]);
        }
        finally
        {
            reboundPublisher?.Dispose();
            firstPublisher?.Dispose();
            failedPublisher?.Dispose();
        }
    }

    private static void CheckHmdCalibrationHandoff()
    {
        const string path = "Assets/PassthroughCameraApiSamples/DataCollection/Data Collection.unity";
        var scene = EditorSceneManager.OpenPreviewScene(path);
        DataCollectionManager manager = null;
        ViveTrackerVisualization preview = null;
        ViveTrackerStatusReceiver receiver = null;
        ViveTrackerCameraOverlay rawCameraOverlay = null;
        Texture2D rawCameraTexture = null;
        try
        {
            manager = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<DataCollectionManager>(true)).Single();
            Set(manager, "m_hideLogsAndButtons", false);
            var head = FindHead(scene);
            Set(manager, "m_head", head);
            Invoke(manager, "HideSceneRobotModels");
            Require(scene.GetRootGameObjects().Where(item => item.CompareTag("robot")).All(item => !item.activeSelf),
                "Data Collection hides unplaced scene robot prototypes before showing the grounded runtime model");
            Invoke(manager, "CreateHeadLockedUi");
            Invoke(manager, "ConfigureSavedArtifacts");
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
            var fk = typeof(DataCollectionManager).Assembly.GetType("PassthroughCameraSamples.RobotUrdfFkApplier")
                .GetMethod("TryApplyQposToLinkTransforms", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
            var fkArgs = new object[] { robot, File.ReadAllText(Application.streamingAssetsPath +
                "/Robots/igris_c/igris_c.urdf"), qpos, null, null };
            Require((bool)fk.Invoke(null, fkArgs), "HMD integration applies real IGRIS-C HOME FK: " + fkArgs[4]);
            Require(Vector3.Distance(leftEeLink.localRotation * Vector3.up, Vector3.left) < 0.00001f &&
                    Vector3.Distance(leftEeLink.localRotation * Vector3.forward, Vector3.down) < 0.00001f &&
                    Vector3.Distance(rightEeLink.localRotation * Vector3.up, Vector3.right) < 0.00001f &&
                    Vector3.Distance(rightEeLink.localRotation * Vector3.forward, Vector3.down) < 0.00001f,
                "Robot EE RGB axes follow the actual left/right fixed-joint rotations in the runtime URDF");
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
            Set(manager, "m_rootToRobotBase", HmdStatic("RelativePose", root, robotBase));
            Require((bool)Invoke(manager, "InitializeGroundPlacement"),
                "Data Collection derives its standing height from both HOME foot meshes");
            var baseFromPelvis = new Pose(
                robotBase.InverseTransformPoint(pelvis.position),
                Quaternion.Inverse(robotBase.rotation) * pelvis.rotation);
            Require(Vector3.Distance(root.position, pelvis.position) > 0.01f &&
                Quaternion.Angle(root.rotation, pelvis.rotation) > 1f,
                "HMD fixture requires nonidentity root-to-pelvis translation and rotation correction");
            Require(robot.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null),
                "HMD scene contains the real robot render meshes");
            var light = new GameObject("HmdHandoffFixtureLight");
            SceneManager.MoveGameObjectToScene(light, scene);
            light.AddComponent<Light>().type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(35f, -25f, 0f);
            Invoke(manager, "CreateRobotVisualization");

            var y = new Pose(new Vector3(0.15f, 0.04f, 0.2f), Quaternion.Euler(3f, 22f, -2f));
            var marker = new Pose(new Vector3(0.45f, 1.0f, 2.0f), Quaternion.Euler(12f, 20f, -7f));
            var first = new Pose(new Vector3(-0.2f, 1.25f, 1.2f), Quaternion.Euler(12f, 41f, -6f));
            var second = new Pose(new Vector3(0.35f, 1.0f, 1.35f), Quaternion.Euler(-9f, 13f, 20f));
            var frame = FrameWithTrackers(1, "hmd-handoff", "standing", null,
                (TestSerial, "WorldAnker", first, true), ("HMD-OTHER", "RightHand", second, true));
            Require(CoordinateCalibrationRuntimeAlignment.Publish(y, marker, frame.StreamId, frame.Origin),
                "HMD receives a known CoordinateCalibration session Y and world marker");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "PlaceRobotFromCalibration");
            foreach (var entry in frame.SteamVrPoses)
            {
                var tracker = manager.GetComponentsInChildren<Transform>(true)
                    .Single(item => item.name == "ViveTracker " + entry.Key);
                Require(tracker.gameObject.activeInHierarchy && PoseNear(new Pose(tracker.position, tracker.rotation),
                    Compose(y, ViveTrackerStatusFrame.ToUnityPose(entry.Value))),
                    "HMD renders tracker " + entry.Key + " at CoordinateCalibration Y * converted raw pose");
            }
            var yaw = Quaternion.LookRotation(Vector3.ProjectOnPlane(marker.rotation * Vector3.forward, Vector3.up), Vector3.up);
            var expectedPosition = marker.position + yaw * new Vector3(-0.5f, 0f, 0.5f);
            expectedPosition.y = Get<float>(manager, "m_pelvisWorldHeightMeters");
            var defaultPelvis = new Pose(expectedPosition, yaw);
            var placementOverlayAsset = Resources.Load<TextAsset>(DataCollectionRobotPlacementOverlay.ResourcePath);
            Require(DataCollectionRobotPlacementOverlay.TryLoad(placementOverlayAsset, out var placementAdjustment,
                    out var placementOverlayStatus),
                "HMD loads the recovered pre-IGRIS-C robot placement trim: " + placementOverlayStatus);
            var expectedPelvis = Compose(Compose(Compose(defaultPelvis, Inverse(baseFromPelvis)),
                placementAdjustment), baseFromPelvis);
            expectedPelvis.position.y = expectedPosition.y;
            expectedPelvis.rotation = Quaternion.LookRotation(
                Vector3.ProjectOnPlane(expectedPelvis.rotation * Vector3.forward, Vector3.up), Vector3.up);
            Require(PoseNear(new Pose(pelvis.position, pelvis.rotation), expectedPelvis),
                "Real robot restores horizontal placement and heading while remaining upright on the floor");
            var footMinimum = new[] { "l_foot_original", "r_foot_original" }.Select(name =>
                ((Transform)HmdStatic("FindChild", robot, name)).GetComponentsInChildren<MeshRenderer>(true)
                    .Where(renderer => renderer.enabled).Min(renderer => renderer.bounds.min.y)).ToArray();
            Require(footMinimum.All(height => height >= -0.0001f) && Mathf.Abs(footMinimum.Min()) < 0.0001f,
                $"HOME foot bounds touch the floor without penetration: L={footMinimum[0]:F6}m R={footMinimum[1]:F6}m");
            CheckHmdUmiEeHandoff(manager, y, marker, first);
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
                "Data Collection has both calibrated UMI EE poses before raw-camera compositing");
            var rawEeCenter = (rawLeftUmiEe.Value.position + rawRightUmiEe.Value.position) * 0.5f;
            rawCameraOverlay.Update(frame, y,
                new MarkerBoardCalibrationCameraProjection(new Pose(rawEeCenter - Vector3.forward * 1.5f,
                        Quaternion.identity), new Vector2Int(640, 480),
                    500f, 500f, 320f, 240f), true,
                rawLeftUmiEe, rawRightUmiEe);
            var rawOverlayImage = Get<RawImage>(manager, "m_rawCameraTrackerOverlayImage");
            rawOverlayImage.texture = rawCameraOverlay.Texture;
            rawOverlayImage.enabled = rawCameraOverlay.Texture != null;
            Require(rawOverlayImage.enabled &&
                    manager.GetComponentsInChildren<LineRenderer>(true)
                        .Count(item => item.name.StartsWith("Raw Camera UMI EE ") && item.positionCount == 2) == 6,
                "Data Collection raw-camera panel composites both trim-adjusted UMI EE RGB axis triads");
            Require(manager.GetComponentsInChildren<TextMesh>(true)
                    .Where(label => label.name == "SerialLabel")
                    .All(label => !label.gameObject.activeSelf),
                "Data Collection hides world tracker labels while the raw-camera overlay is open");
            Capture(scene, head, "hmd_raw_preview_on");
            rawCameraImage.enabled = false;
            rawOverlayImage.enabled = false;
            rawCameraOverlay.Hide();
            Set(manager, "m_rawCameraVisible", false);
            Invoke(manager, "SetRawCameraButtonVisual", false, 0f);
            Capture(scene, head, "hmd_handoff_applied");
            CheckDataCollectionHiddenUi(scene, manager, head);
            var initialHead = new Pose(head.position, head.rotation);
            head.SetPositionAndRotation(head.position + new Vector3(0.7f, 0.2f, -0.4f), Quaternion.Euler(0f, 65f, 0f));
            Invoke(manager, "UpdatePelvisPlacement");
            Require(PoseNear(new Pose(pelvis.position, pelvis.rotation), expectedPelvis),
                "Update pelvis retains marker placement after HMD movement");
            head.SetPositionAndRotation(initialHead.position, initialHead.rotation);

            Invoke(manager, "ApplyCalibrationFrame", null, true);
            Require(CoordinateCalibrationRuntimeAlignment.TryGet(out var retained) && PoseNear(retained.WorldFromSteamVr, y) &&
                root.gameObject.activeSelf && Get<bool>(manager, "m_robotPlaced") && HmdTrackersHidden(manager),
                "Missing/stale receiver frame hides live tracker poses and retains Y and robot placement");
            Invoke(manager, "UpdateStatusText");
            Capture(scene, head, "hmd_handoff_missing_frame");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            CoordinateCalibrationRuntimeAlignment.Invalidate("integration invalidation");
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "PlaceRobotFromCalibration");
            Require(!root.gameObject.activeSelf && !Get<bool>(manager, "m_robotPlaced") &&
                    HmdTrackersHidden(manager) && HmdMountedTrackersHidden(manager),
                "Invalidated session hides real robot and all trackers without HMD-relative fallback");
            Invoke(manager, "UpdateStatusText");
            Capture(scene, head, "hmd_handoff_invalidated");
            CoordinateCalibrationRuntimeAlignment.Publish(y, marker, frame.StreamId, frame.Origin);
            Invoke(manager, "ApplyCalibrationFrame", frame, true);
            Invoke(manager, "ApplyCalibrationFrame", Frame(first, 2, "hmd-new-stream"), true);
            Require(!CoordinateCalibrationRuntimeAlignment.TryGet(out _) && !root.gameObject.activeSelf &&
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
            CoordinateCalibrationRuntimeAlignment.Invalidate("HMD integration fixture complete");
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckDataCollectionHiddenUi(Scene scene, DataCollectionManager manager, Transform head)
    {
        var returnUis = scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<
            PassthroughCameraSamples.StartScene.ReturnToStartScene>(true)).ToArray();
        foreach (var returnUi in returnUis)
        {
            Invoke(returnUi, "Update");
            returnUi.SetUiVisible(true);
        }
        var preview = head.Find("DataCollectionUI/IgrisRobotPreviewCanvas");
        var robot = Get<Transform>(manager, "m_robotRoot");
        var renderers = robot.GetComponentsInChildren<Renderer>(true)
            .Concat(manager.GetComponentsInChildren<Renderer>(true)).ToArray();
        var active = renderers.Select(renderer => renderer.gameObject.activeInHierarchy && renderer.enabled).ToArray();
        var axes = new[] { "m_targetLeftEeAxes", "m_targetRightEeAxes", "m_robotCurrentLeftEeAxes",
            "m_robotCurrentRightEeAxes", "m_robotLeftWristAxes", "m_robotRightWristAxes" }
            .SelectMany(field => Get<LineRenderer[]>(manager, field)).ToArray();
        var points = axes.Select(axis => Enumerable.Range(0, axis.positionCount).Select(axis.GetPosition).ToArray()).ToArray();
        Require(returnUis.Length > 0 && preview == null && robot.gameObject.activeInHierarchy &&
                head.Find("HeadLockedStartSceneButton") == null,
            "Placed robot has no self-view panel or Start return button");
        Capture(scene, head, "data_collection_ui_visible");
        Set(manager, "m_hideLogsAndButtons", true);
        try
        {
            Invoke(manager, "ApplyUiVisibility");
            Invoke(manager, "UpdateStatusText");
            Require(!Get<TextMesh>(manager, "m_healthText").gameObject.activeInHierarchy &&
                    !Get<TextMesh>(manager, "m_statusText").gameObject.activeInHierarchy,
                "Hidden Data Collection logs stay hidden after the next status refresh");
            Require(!Get<Collider>(manager, "m_rawCameraButtonCollider").gameObject.activeInHierarchy &&
                    !Get<TextMesh>(manager, "m_rawCameraButtonText").gameObject.activeInHierarchy &&
                    !Get<Collider>(manager, "m_robotReplaceButtonCollider").gameObject.activeInHierarchy &&
                    !Get<TextMesh>(manager, "m_robotReplaceButtonText").gameObject.activeInHierarchy &&
                    !head.Find("SavedArtifacts").gameObject.activeInHierarchy,
                "Hidden mode removes raw-camera, Robot Replace and Saved results buttons, labels, and ray targets");
            Require(returnUis.All(item => !Get<TextMesh>(item, "_tooltipText").gameObject.activeInHierarchy),
                "Hidden mode removes controller tooltips");
            Require(robot.gameObject.activeInHierarchy &&
                    renderers.Select(renderer => renderer.gameObject.activeInHierarchy && renderer.enabled).SequenceEqual(active) &&
                    axes.Select((axis, index) => Enumerable.Range(0, axis.positionCount).Select(axis.GetPosition)
                        .SequenceEqual(points[index])).All(equal => equal),
                "Hidden mode preserves robot, Tracker meshes, and every bilateral EE axis position");
            Capture(scene, head, "data_collection_ui_hidden");
        }
        finally
        {
            Set(manager, "m_hideLogsAndButtons", false);
            Invoke(manager, "ApplyUiVisibility");
        }
        Require(Get<TextMesh>(manager, "m_statusText").gameObject.activeInHierarchy &&
                Get<Collider>(manager, "m_rawCameraButtonCollider").gameObject.activeInHierarchy &&
                Get<Collider>(manager, "m_robotReplaceButtonCollider").gameObject.activeInHierarchy &&
                head.Find("SavedArtifacts").gameObject.activeInHierarchy,
            "Turning the hide option off restores Data Collection controls");
    }

    private static void CheckHmdUmiEeHandoff(DataCollectionManager manager, Pose worldFromSteamVr,
        Pose worldMarker, Pose worldAnker)
    {
        var rightTracker = new Pose(new Vector3(0.21f, 1.22f, 0.65f), Quaternion.Euler(4f, 28f, -6f));
        var leftTracker = new Pose(new Vector3(-0.19f, 1.18f, 0.58f), Quaternion.Euler(-8f, -24f, 5f));
        var rightMount = new Pose(new Vector3(0.03f, -0.02f, 0.08f), Quaternion.Euler(6f, 17f, -4f));
        var leftMount = new Pose(new Vector3(-0.04f, 0.01f, 0.07f), Quaternion.Euler(-5f, -18f, 3f));
        var frame = FrameWithTrackers(3, "hmd-handoff", "standing", null,
            (TestSerial, "WorldAnker", worldAnker, true),
            ("RIGHT-UMI", "RightUMI", rightTracker, true),
            ("LEFT-UMI", "LeftUMI", leftTracker, true));
        var rightBase = new UmiMarkerCalibrationRecord
        {
            TrackerRole = UmiMarkerCalibrationStore.RightRole,
            TrackerSerial = "RIGHT-UMI",
            MarkerFromTracker = rightMount,
            TrackerFromMarker = Inverse(rightMount)
        };
        var leftBase = new UmiMarkerCalibrationRecord
        {
            TrackerRole = UmiMarkerCalibrationStore.LeftRole,
            TrackerSerial = "LEFT-UMI",
            MarkerFromTracker = leftMount,
            TrackerFromMarker = Inverse(leftMount)
        };
        var rightAdjusted = UmiCalibrationTrimStore.Apply(rightBase,
            new UmiCalibrationTrimTransform
            {
                RotationDegrees = new Vector3(0.4f, -0.2f, 0.3f),
                TranslationMeters = new Vector3(0.002f, -0.001f, 0.003f)
            });
        var leftAdjusted = UmiCalibrationTrimStore.Apply(leftBase,
            new UmiCalibrationTrimTransform
            {
                RotationDegrees = new Vector3(-0.3f, 0.5f, -0.2f),
                TranslationMeters = new Vector3(-0.002f, 0.003f, -0.001f)
            });
        Set(manager, "m_rightUmiCalibration", rightAdjusted);
        Set(manager, "m_leftUmiCalibration", leftAdjusted);
        Set(manager, "m_umiCalibrationSource", "UMI Calibration Trim+saved trim");
        Require(CoordinateCalibrationRuntimeAlignment.Publish(worldFromSteamVr, worldMarker,
            frame.StreamId, frame.Origin), "HMD UMI fixture publishes current CoordinateCalibration alignment");
        Invoke(manager, "ApplyCalibrationFrame", frame, true);
        var rightEe = Get<Pose?>(manager, "m_rightUmiEeWorld");
        var leftEe = Get<Pose?>(manager, "m_leftUmiEeWorld");
        var rightTrackerWorld = Get<Pose?>(manager, "m_rightViveTrackerWorld");
        var leftTrackerWorld = Get<Pose?>(manager, "m_leftViveTrackerWorld");
        Require(rightEe.HasValue && leftEe.HasValue &&
                PoseNear(rightEe.Value, Compose(worldFromSteamVr,
                    Compose(rightTracker, rightAdjusted.TrackerFromMarker))) &&
                PoseNear(leftEe.Value, Compose(worldFromSteamVr,
                    Compose(leftTracker, leftAdjusted.TrackerFromMarker))),
            "HMD uses saved RightUMI/LeftUMI constants as calibrated world EE targets, not controllers");
        Invoke(manager, "UpdateStatusText");
        var eeHealth = Get<TextMesh>(manager, "m_healthText").text;
        Require(eeHealth.Contains("LeftUMI : <color=green>OK") &&
                eeHealth.Contains("RightUMI : <color=green>OK"),
            "Data Collection reports both valid tracker signals as OK");
        Require(rightTrackerWorld.HasValue && leftTrackerWorld.HasValue &&
                PoseNear(rightTrackerWorld.Value, Compose(worldFromSteamVr, rightTracker)) &&
                PoseNear(leftTrackerWorld.Value, Compose(worldFromSteamVr, leftTracker)) &&
                !PoseNear(rightTrackerWorld.Value, rightEe.Value) &&
                !PoseNear(leftTrackerWorld.Value, leftEe.Value),
            "Data Collection keeps raw VIVE Tracker origins separate from trimmed EE targets");

        var fixedWorldAnker = Compose(worldFromSteamVr, worldAnker);
        var movedWorldAnker = new Pose(worldAnker.position + new Vector3(0.13f, -0.04f, 0.09f),
            Quaternion.Euler(7f, -18f, 11f) * worldAnker.rotation);
        var movedRightTracker = new Pose(rightTracker.position + new Vector3(-0.08f, 0.02f, 0.04f),
            Quaternion.Euler(-5f, 12f, 4f) * rightTracker.rotation);
        var movedLeftTracker = new Pose(leftTracker.position + new Vector3(0.05f, -0.03f, -0.06f),
            Quaternion.Euler(9f, -7f, 6f) * leftTracker.rotation);
        var movedFrame = FrameWithTrackers(4, "hmd-handoff", "standing", null,
            (TestSerial, "WorldAnker", movedWorldAnker, true),
            ("RIGHT-UMI", "RightUMI", movedRightTracker, true),
            ("LEFT-UMI", "LeftUMI", movedLeftTracker, true));
        Invoke(manager, "ApplyCalibrationFrame", movedFrame, true);
        var lockedWorldFromSteamVr = Compose(fixedWorldAnker, Inverse(movedWorldAnker));
        rightTrackerWorld = Get<Pose?>(manager, "m_rightViveTrackerWorld");
        leftTrackerWorld = Get<Pose?>(manager, "m_leftViveTrackerWorld");
        var fixedWorldAnkerState = Get<Pose?>(manager, "m_fixedWorldAnkerWorld");
        Require(fixedWorldAnkerState.HasValue &&
                PoseNear(fixedWorldAnkerState.Value, fixedWorldAnker) &&
                PoseNear(Compose(lockedWorldFromSteamVr, movedWorldAnker), fixedWorldAnker) &&
                rightTrackerWorld.HasValue && leftTrackerWorld.HasValue &&
                PoseNear(rightTrackerWorld.Value, Compose(lockedWorldFromSteamVr, movedRightTracker)) &&
                PoseNear(leftTrackerWorld.Value, Compose(lockedWorldFromSteamVr, movedLeftTracker)),
            "Data Collection keeps the entry WorldAnker pose fixed and applies its full 6D correction to all trackers");
        var lockedWorldAnkerVisual = manager.GetComponentsInChildren<Transform>(true)
            .Single(item => item.name == "ViveTracker " + TestSerial);
        Require(PoseNear(new Pose(lockedWorldAnkerVisual.position, lockedWorldAnkerVisual.rotation), fixedWorldAnker),
            "Data Collection visualization keeps a moved WorldAnker at the scene-entry VR pose");

        var anchorMissingRightTracker = new Pose(movedRightTracker.position + new Vector3(0.04f, 0.01f, -0.03f),
            Quaternion.Euler(3f, -6f, 5f) * movedRightTracker.rotation);
        var anchorMissingLeftTracker = new Pose(movedLeftTracker.position + new Vector3(-0.02f, 0.04f, 0.01f),
            Quaternion.Euler(-4f, 8f, -3f) * movedLeftTracker.rotation);
        var anchorMissingFrame = FrameWithTrackers(5, "hmd-handoff", "standing", null,
            ("RIGHT-UMI", "RightUMI", anchorMissingRightTracker, true),
            ("LEFT-UMI", "LeftUMI", anchorMissingLeftTracker, true));
        Invoke(manager, "ApplyCalibrationFrame", anchorMissingFrame, true);
        rightTrackerWorld = Get<Pose?>(manager, "m_rightViveTrackerWorld");
        leftTrackerWorld = Get<Pose?>(manager, "m_leftViveTrackerWorld");
        Require(rightTrackerWorld.HasValue && leftTrackerWorld.HasValue &&
                PoseNear(rightTrackerWorld.Value, Compose(lockedWorldFromSteamVr, anchorMissingRightTracker)) &&
                PoseNear(leftTrackerWorld.Value, Compose(lockedWorldFromSteamVr, anchorMissingLeftTracker)) &&
                Get<string>(manager, "m_worldAnkerLockStatus").Contains("last received"),
            "Data Collection reuses the last received WorldAnker pose when a frame omits WorldAnker");
        Invoke(manager, "ApplyCalibrationFrame", frame, true);
        Invoke(manager, "UpdateRobotVisualizationAxes");
        var rightAxes = Get<LineRenderer[]>(manager, "m_targetRightEeAxes");
        var leftAxes = Get<LineRenderer[]>(manager, "m_targetLeftEeAxes");
        Require(rightAxes.All(axis => axis.enabled && axis.gameObject.layer == 29) &&
                leftAxes.All(axis => axis.enabled && axis.gameObject.layer == 29),
            "Data Collection shows both calibrated UMI EE RGB axes in the main world view");
        var robotLeftAxes = Get<LineRenderer[]>(manager, "m_robotLeftWristAxes");
        var robotRightAxes = Get<LineRenderer[]>(manager, "m_robotRightWristAxes");
        var robotCurrentLeftAxes = Get<LineRenderer[]>(manager, "m_robotCurrentLeftEeAxes");
        var robotCurrentRightAxes = Get<LineRenderer[]>(manager, "m_robotCurrentRightEeAxes");
        Require(robotCurrentLeftAxes.Length == 3 && robotCurrentRightAxes.Length == 3 &&
                robotCurrentLeftAxes.All(axis => axis.name.StartsWith("RobotCurrentLeftEndEffector ")) &&
                robotCurrentRightAxes.All(axis => axis.name.StartsWith("RobotCurrentRightEndEffector ")),
            "Data Collection creates separate live robot EE RGB axes in addition to the fixed HOME axes");
        var homeAxisPositions = robotLeftAxes.Concat(robotRightAxes)
            .SelectMany(axis => new[] { axis.GetPosition(0), axis.GetPosition(1) }).ToArray();
        var currentAxisPositions = robotCurrentLeftAxes.Concat(robotCurrentRightAxes)
            .SelectMany(axis => new[] { axis.GetPosition(0), axis.GetPosition(1) }).ToArray();
        var robotLeftWrist = Get<Transform>(manager, "m_robotLeftWrist");
        var robotRightWrist = Get<Transform>(manager, "m_robotRightWrist");
        var leftLocalPose = new Pose(robotLeftWrist.localPosition, robotLeftWrist.localRotation);
        var rightLocalPose = new Pose(robotRightWrist.localPosition, robotRightWrist.localRotation);
        robotLeftWrist.SetLocalPositionAndRotation(
            leftLocalPose.position + new Vector3(0.08f, -0.03f, 0.05f),
            leftLocalPose.rotation * Quaternion.Euler(17f, -11f, 23f));
        robotRightWrist.SetLocalPositionAndRotation(
            rightLocalPose.position + new Vector3(-0.07f, 0.04f, -0.02f),
            rightLocalPose.rotation * Quaternion.Euler(-13f, 19f, -7f));
        Invoke(manager, "UpdateRobotVisualizationAxes");
        var movedAxisPositions = robotLeftAxes.Concat(robotRightAxes)
            .SelectMany(axis => new[] { axis.GetPosition(0), axis.GetPosition(1) }).ToArray();
        Require(homeAxisPositions.Zip(movedAxisPositions, Vector3.Distance).All(distance => distance < 0.00001f),
            "Data Collection keeps HOME robot EE RGB axes fixed while live qpos moves the robot links");
        var movedCurrentAxisPositions = robotCurrentLeftAxes.Concat(robotCurrentRightAxes)
            .SelectMany(axis => new[] { axis.GetPosition(0), axis.GetPosition(1) }).ToArray();
        Require(currentAxisPositions.Zip(movedCurrentAxisPositions, Vector3.Distance)
                    .Any(distance => distance > 0.01f) &&
                robotCurrentLeftAxes.All(axis =>
                    Vector3.Distance(axis.GetPosition(0), robotLeftWrist.position) < 0.00001f) &&
                robotCurrentRightAxes.All(axis =>
                    Vector3.Distance(axis.GetPosition(0), robotRightWrist.position) < 0.00001f),
            "Data Collection live robot EE RGB axes follow the moving URDF end-effector links");
        Capture(manager.gameObject.scene, Get<Transform>(manager, "m_head"),
            "hmd_robot_home_and_current_ee_axes");
        robotLeftWrist.SetLocalPositionAndRotation(leftLocalPose.position, leftLocalPose.rotation);
        robotRightWrist.SetLocalPositionAndRotation(rightLocalPose.position, rightLocalPose.rotation);
        Invoke(manager, "UpdateRobotVisualizationAxes");
        var worldAxes = Get<LineRenderer[]>(manager, "m_worldOriginAxes");
        Require(worldAxes.All(axis => axis.enabled && axis.gameObject.layer == 29) &&
                Vector3.Distance(worldAxes[0].GetPosition(0), Vector3.zero) < 0.00001f &&
                Vector3.Distance(worldAxes[1].GetPosition(0), Vector3.zero) < 0.00001f &&
                Vector3.Distance(worldAxes[2].GetPosition(0), Vector3.zero) < 0.00001f,
            "Data Collection shows persistent RGB axes at the VR world origin");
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
            "Robot-mounted Tracker uses the exact inverse of the corrected Tracker-to-EE relation");

        var rightOnly = FrameWithTrackers(5, "hmd-handoff", "standing", null,
            (TestSerial, "WorldAnker", worldAnker, true),
            ("RIGHT-UMI", "RightUMI", rightTracker, true));
        Invoke(manager, "ApplyCalibrationFrame", rightOnly, true);
        Require(Get<Pose?>(manager, "m_rightUmiEeWorld").HasValue &&
                !Get<Pose?>(manager, "m_leftUmiEeWorld").HasValue &&
                Get<Pose?>(manager, "m_rightViveTrackerWorld").HasValue &&
                !Get<Pose?>(manager, "m_leftViveTrackerWorld").HasValue,
            "HMD clears a missing LeftUMI target instead of reusing stale EE or Tracker poses");
        Invoke(manager, "UpdateStatusText");
        var healthText = Get<TextMesh>(manager, "m_healthText");
        var missingLeftLine = healthText.text.Split('\n').Single(line => line.Contains("LeftUMI"));
        Require(missingLeftLine.Contains("Unavailable") && missingLeftLine.Contains("<color=red>"),
            "Data Collection changes a missing LeftUMI signal to the abnormal red state");
        Require(string.IsNullOrEmpty(Get<TextMesh>(manager, "m_statusText").text),
            "Data Collection omits the old secondary diagnostic log");
        Capture(manager.gameObject.scene, Get<Transform>(manager, "m_head"), "hmd_health_missing_left");
        Invoke(manager, "ApplyCalibrationFrame", frame, true);
        Invoke(manager, "UpdateStatusText");
        var receivedLines = healthText.text.Split('\n');
        Require(receivedLines.Single(line => line.Contains("WorldAnker")).Contains("<color=green>") &&
                receivedLines.Single(line => line.Contains("LeftUMI")).Contains("<color=green>") &&
                receivedLines.Single(line => line.Contains("RightUMI")).Contains("<color=green>"),
            "Data Collection shows live WorldAnker, LeftUMI, and RightUMI reception in green");
        Capture(manager.gameObject.scene, Get<Transform>(manager, "m_head"), "hmd_health_received_trackers");
    }

    private static object HmdStatic(string name, params object[] args) => typeof(DataCollectionManager)
        .GetMethod(name, BindingFlags.NonPublic | BindingFlags.Static).Invoke(null, args);

    private static bool HmdTrackersHidden(DataCollectionManager manager) => manager
        .GetComponentsInChildren<Transform>(true).Where(item => item.name.StartsWith("ViveTracker "))
        .Where(item => !item.name.StartsWith("ViveTracker Robot-mounted "))
        .All(item => !item.gameObject.activeInHierarchy);

    private static bool HmdMountedTrackersHidden(DataCollectionManager manager) => manager
        .GetComponentsInChildren<Transform>(true)
        .Where(item => item.name.StartsWith("ViveTracker Robot-mounted "))
        .All(item => !item.gameObject.activeInHierarchy);

    private static void CheckHmdRuntimeControls(Scene scene, DataCollectionManager manager, Transform head)
    {
        var names = head.GetComponentsInChildren<Transform>(true).Select(item => item.name).ToArray();
        Require(!names.Contains("PlayIgrisTrajectoryButton") && !names.Contains("UpdateIgrisPelvisButton"),
            "HMD hides Play trajectory and Update pelvis buttons without removing their runtime features");
        Require(!names.Contains("LoadUmiCalibrationTrimBaseButton") && !names.Contains("LoadUmiMarkerCalibrationButton"),
            "Data Collection hides the manual UMI calibration load buttons");
        Require(!names.Contains("ReapplyViveCalibrationButton"),
            "Data Collection hides the Coordinate Calibration navigation button");
        var healthText = Get<TextMesh>(manager, "m_healthText");
        var detailText = Get<TextMesh>(manager, "m_statusText");
        Require(Vector3.Distance(healthText.transform.localScale, Vector3.one * 0.0072f) < 0.00001f &&
                Vector3.Distance(detailText.transform.localScale, Vector3.one * 0.0036f) < 0.00001f &&
                healthText.fontSize > detailText.fontSize,
            "Data Collection renders its six status rows larger than startup error details");
        Invoke(manager, "SetStatus", "fixture problem", false);
        Require(Get<TextMesh>(manager, "m_statusText").gameObject.activeSelf,
            "Data Collection shows its head-locked status log when a problem exists");
        Invoke(manager, "SetStatus", "", false);
        Require(Get<TextMesh>(manager, "m_statusText").gameObject.activeSelf,
            "Data Collection keeps the status surface visible when there are no problems");
        Invoke(manager, "UpdateStatusText");
        var fullStatus = Get<TextMesh>(manager, "m_statusText").text;
        var healthStatus = healthText.text;
        Require(healthStatus.Split('\n').Length == 6 && healthStatus.Contains("ZMQ :") &&
                healthStatus.Contains("WorldAnker:") && healthStatus.Contains("Coordinate Calibration:") &&
                healthStatus.Contains("LeftUMI :") && healthStatus.Contains("RightUMI :") &&
                healthStatus.Contains("Robot Placement:") && healthStatus.Contains("<color=red>") &&
                healthStatus.StartsWith("<b><color=white>"),
            "Data Collection shows the six requested bold status rows with white labels and red unavailable values");
        Require(string.IsNullOrEmpty(fullStatus),
            "Data Collection keeps its normal HUD free of secondary diagnostics");
        Invoke(manager, "ObservePublisherSequence", 10L, 1f);
        Require(Invoke(manager, "PublisherStallProblem", 1.9f) == null,
            "Data Collection hides a healthy advancing publisher sequence");
        var stalled = Invoke(manager, "PublisherStallProblem", 2.1f) as string;
        Require(stalled != null && stalled.Contains("stalled") && stalled.Contains("seq=10"),
            "Data Collection reports a publisher sequence that stops for one second");
        Invoke(manager, "ObservePublisherSequence", 11L, 2.2f);
        Require(Invoke(manager, "PublisherStallProblem", 3.1f) == null,
            "Data Collection clears the publisher warning when its sequence advances again");
        Require(Vector2.Distance(Get<RectTransform>(manager, "m_rawCameraPreviewRect").sizeDelta,
                    new Vector2(600f, 450f)) < 0.01f,
            "Data Collection creates the enlarged 4:3 raw-camera panel");
        Require(Vector3.Distance(Get<RectTransform>(manager, "m_rawCameraPreviewRect").localPosition,
                    new Vector3(0.40f, -0.18f, 0.78f)) < 0.00001f &&
                Vector3.Distance(Get<Collider>(manager, "m_rawCameraButtonCollider").transform.localPosition,
                    new Vector3(0.55f, 0.04f, 0.80f)) < 0.00001f,
            "Data Collection keeps the enlarged raw-camera panel clear of the populated status log");
        var statusBounds = healthText.GetComponent<MeshRenderer>().bounds;
        var rawCameraButtonBounds = Get<Renderer>(manager, "m_rawCameraButtonRenderer").bounds;
        Require(statusBounds.max.x < rawCameraButtonBounds.min.x,
            "Data Collection rendered status text does not overlap the Raw camera button");
        var assembly = typeof(DataCollectionManager).Assembly;
        Require(assembly.GetType("PassthroughCameraSamples.DataCollection.UmiCalibrationTrimBaseLoader") != null,
            "HMD includes a parser for the packaged joint UMI calibration JSON");
        Require(assembly.GetType("PassthroughCameraSamples.DataCollection.DataCollectionRobotPlacementStore") != null,
            "HMD includes marker-relative robot placement persistence");
        var asset = Resources.Load<TextAsset>(UmiCalibrationTrimBaseLoader.ResourcePath);
        Require(UmiCalibrationTrimBaseLoader.TryLoad(asset, out var right, out var left, out var loadStatus) &&
                right.TrackerRole == "RightUMI" && left.TrackerRole == "LeftUMI" &&
                right.TrackerSerial == "LHR-1ACF12A4" && left.TrackerSerial == "LHR-CD4A0D5E",
            "load umicalibration1 parses the packaged role-pinned tracker-to-EE constants: " + loadStatus);
        Require(Vector3.Distance(right.TrackerFromMarker.position,
                    new Vector3(-0.00810085f, 0.04162506f, -0.05719537f)) < 0.00001f &&
                PoseNear(right.MarkerFromTracker, Inverse(right.TrackerFromMarker)),
            "UMI Calibration Trim converts its tracker-to-EE translation and inverse consistently into Unity axes");
        var placementRoot = Path.Combine(Output, "hmd-placement-store");
        var markerFromPelvis = new Pose(new Vector3(-0.4f, 0.8f, 0.6f), Quaternion.Euler(0f, 15f, 0f));
        try
        {
            DataCollectionRobotPlacementStore.Save(placementRoot, markerFromPelvis);
            Require(DataCollectionRobotPlacementStore.TryLoad(placementRoot, out var loadedPlacement, out _) &&
                    PoseNear(loadedPlacement, markerFromPelvis),
                "HMD saves and reloads the adjusted pelvis pose relative to the marker");
        }
        finally
        {
            DataCollectionRobotPlacementStore.Delete(placementRoot);
            if (Directory.Exists(placementRoot)) Directory.Delete(placementRoot, true);
        }
        var urdf = File.ReadAllText(Application.streamingAssetsPath + "/Robots/igris_c/igris_c.urdf");
        Require(urdf.Contains("end_effector_left") && urdf.Contains("end_effector_right"),
            "IGRIS-C runtime URDF includes both explicit end-effector links");
    }
}
