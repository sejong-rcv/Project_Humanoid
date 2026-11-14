using System;
using System.Linq;
using System.Runtime.Serialization;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using Object = UnityEngine.Object;

public static partial class MarkerBoardCalibrationChecks
{
    private static readonly string[] CalibrationTitles =
        { "X  Next WorldAnker", "A  Capture pose", "Y  Solve + save", "B  Reset samples" };
    private static readonly string[] AlignmentTitles =
    {
        "X  Capture sample", "A  Register + apply", "Y  Marker reapply", "B  Confirm fixed origin", "Clear alignment",
        "Trim axis: X", "Rotate -0.1 deg", "Rotate +0.1 deg", "Reset rotation trim"
    };

    private static partial void CheckCalibrationSceneUi()
    {
        var scene = EditorSceneManager.OpenPreviewScene(CalibrationScene);
        HmdViveCalibrationView view = null;
        ViveTrackerStatusReceiver receiver = null;
        ViveTrackerVisualization preview = null;
        MarkerBoardCalibrationVisualHelper markerVisual = null;
        try
        {
            var manager = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<MarkerBoardCalibrationManager>(true)).Single();
            var head = FindHead(scene);
            view = new HmdViveCalibrationView(head, CalibrationTitles, "MarkerBoardCalibrationUI", 0.06f, 0.12f, true);
            view.RequireSelection = true;
            receiver = new ViveTrackerStatusReceiver("tcp://127.0.0.1:19551", 0.15d);
            preview = new ViveTrackerVisualization(manager.transform, head);
            markerVisual = new MarkerBoardCalibrationVisualHelper(manager.transform);
            var camera = SyntheticCamera("Tracker marker 0 not found");
            Set(manager, "m_head", head);
            Set(manager, "m_view", view);
            Invoke(manager, "ConfigureSavedArtifacts");
            Set(manager, "m_receiver", receiver);
            Set(manager, "m_preview", preview);
            Set(manager, "m_markerVisual", markerVisual);
            Set(manager, "m_camera", camera);
            Set(manager, "m_headTracked", true);

            var session = Get<MarkerBoardCalibrationSession>(manager, "m_session");
            session.Select(TestSerial);
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("DICT_6X6_100") && Status(view).text.Contains("ID 0") &&
                Status(view).text.Contains("0.08 m") && Status(view).text.Contains("WorldAnker"),
                "Scene 1 HUD exposes fixed marker configuration and exact WorldAnker role");
            RequireConciseHud(Status(view).text, "scene1");
            Capture(scene, head, "scene1_missing_marker");

            Set(receiver, "m_error", "fixture transport error");
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("fixture transport error"),
                "Scene 1 concise HUD preserves actionable receiver errors");
            Set(receiver, "m_error", null);

            Set(camera, "<Status>k__BackingField", "Tracker marker result STALE");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_stale_marker");

            Set(manager, "m_frame", Frame(Pose.identity, 1, "ui", "standing", TestSerial, "RightHand"));
            session.Observe(Get<ViveTrackerStatusFrame>(manager, "m_frame"),
                Observation(Pose.identity, Pose.identity, 1, 0d), 0d);
            session.BeginCapture(0d);
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_wrong_role");
            Require(session.SampleCount == 0, "Wrong role remains uncaptured in scene 1 manager state");

            session.Reset();
            session.Observe(Frame(Pose.identity, 2, "ui"),
                Observation(Pose.identity, Pose.identity, 2, 1d), 1d);
            session.BeginCapture(1d);
            Invoke(manager, "UpdateStatus");
            Require(session.SampleCount == 1 && Status(view).text.Contains("Samples: 1") &&
                !Status(view).text.Contains("/12"), "Scene 1 shows immediate captured count without a quota");
            Capture(scene, head, "scene1_immediate_capture");

            session.Reset();
            Require(!session.Solve(), "Scene 1 failed/insufficient solve remains explicit");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_failed_solve");

            var solved = new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = Pose.identity,
                QuestFromSteamVr = Pose.identity,
                PositionRmsMeters = 0.0012f,
                RotationRmsDegrees = 0.15f
            };
            Set(session, "<Result>k__BackingField", solved);
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("X: SOLVED") && !Status(view).text.Contains("APPLIED"),
                "Scene 1 reports solved X without misclaiming an applied Y");
            Capture(scene, head, "scene1_solved_x");

            var marker = new Pose(new Vector3(0f, 1.2f, 1.0f), Quaternion.Euler(10f, 20f, 5f));
            markerVisual.Update(marker);
            var live = Frame(marker, 4, "ui", "standing");
            preview.Update(live, Pose.identity, true);
            Require(manager.GetComponentsInChildren<LineRenderer>(true).Count(line =>
                    line.transform.IsChildOf(manager.transform)) >= 6,
                "Scene 1 renders marker/tracker RGB axes");
            Require(manager.GetComponentsInChildren<Transform>(true).Any(item => item.name == "VIVE Tracker 3.0 mesh"),
                "Scene 1 renders the VIVE tracker model");
            Capture(scene, head, "scene1_axes_model");
            preview.Update(FrameWithTrackers(5, "ui", "standing", null,
                (TestSerial, "WorldAnker", marker, false)), Pose.identity, true);
            Require(!manager.GetComponentsInChildren<Transform>(true)
                    .Single(item => item.name == "ViveTracker " + TestSerial).gameObject.activeSelf,
                "Scene 1 invalid tracker hides model and axes instead of leaving stale geometry");
            Capture(scene, head, "scene1_invalid_tracker_hidden");

            CheckMarkerDrivenPreview(scene, head, manager, session, preview);

            CheckInteractiveButtons(scene, head, view, manager, "scene1", CalibrationTitles);
        }
        finally
        {
            markerVisual?.Dispose();
            preview?.Dispose();
            receiver?.Dispose();
            view?.Dispose();
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static partial void CheckAlignmentSceneUi()
    {
        var scene = EditorSceneManager.OpenPreviewScene(AlignmentScene);
        HmdViveCalibrationView view = null;
        ViveTrackerStatusReceiver receiver = null;
        ViveTrackerVisualization preview = null;
        ViveTrackerCameraOverlay cameraOverlay = null;
        MarkerBoardCalibrationVisualHelper markerVisual = null;
        Texture2D rawCameraTexture = null;
        try
        {
            var manager = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<CoordinateCalibrationManager>(true)).Single();
            var head = FindHead(scene);
            view = new HmdViveCalibrationView(head, AlignmentTitles, "CoordinateCalibrationUI", 0.06f, 0.12f, true, true);
            view.RequireSelection = true;
            Require(Status(view).gameObject.activeSelf,
                "Coordinate Calibration shows its head-locked status log again");
            receiver = new ViveTrackerStatusReceiver("tcp://127.0.0.1:19552", 0.15d);
            preview = new ViveTrackerVisualization(manager.transform, head);
            markerVisual = new MarkerBoardCalibrationVisualHelper(manager.transform, "FixedMarkerAxes");
            var camera = SyntheticCamera("Tracker marker camera is not ready");
            var alignment = new CoordinateCalibrationAlignment();
            Set(manager, "m_head", head);
            Set(manager, "m_view", view);
            Invoke(manager, "ConfigureSavedArtifacts");
            Set(manager, "m_receiver", receiver);
            Set(manager, "m_preview", preview);
            Set(manager, "m_markerVisual", markerVisual);
            Set(manager, "m_camera", camera);
            Set(manager, "m_alignment", alignment);
            Set(manager, "m_headTracked", true);

            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("FIXED MARKER") && Status(view).text.Contains("do not move") &&
                Status(view).text.Contains("Y NOT APPLIED"), "Scene 2 initial HUD is explicit and NOT APPLIED");
            RequireConciseHud(Status(view).text, "scene2");
            Capture(scene, head, "scene2_not_applied");
            CheckCoordinateCalibrationEntryPreview(scene, head, manager, alignment, preview);

            var x = new Pose(new Vector3(0.05f, -0.02f, 0.08f), Quaternion.Euler(8f, -13f, 4f));
            var k = new Pose(new Vector3(-0.4f, 1f, 0.7f), Quaternion.Euler(-4f, 22f, 3f));
            Set(alignment, "m_mount", new MarkerBoardCalibrationRecord
            {
                MountId = "ui-mount", TrackerSerial = TestSerial, MarkerFromWorldAnker = x
            });
            Set(alignment, "m_fixed", new CoordinateCalibrationRegistrationRecord
            {
                MountId = "ui-mount", TrackerSerial = TestSerial, StreamId = "ui-a", Origin = "standing",
                SteamVrFromMarker = k
            });
            Set(alignment, "m_streamId", "ui-a");
            Set(alignment, "m_origin", "standing");
            Set(alignment, "m_fixedOriginConfirmed", true);
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("X LOADED") && Status(view).text.Contains("K LOADED") &&
                Status(view).text.Contains("Y NOT APPLIED"), "Scene 2 distinguishes registered X/K from unapplied Y");
            Capture(scene, head, "scene2_registered_marker_only");

            var marker = new Pose(new Vector3(0.3f, 1.1f, 1.0f), Quaternion.Euler(3f, 31f, -2f));
            FeedMarkerOnly(alignment, marker, 0d, 2000);
            markerVisual.Update(marker);
            var live = FrameWithTrackers(1, "ui-a", "standing", null,
                ("OTHER-LIVE", "RightHand", Pose.identity, true));
            preview.Update(live, alignment.WorldFromSteamVr, true);
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("Y APPLIED") && alignment.IsApplied,
                "Scene 2 highlights Y only after marker-only state actually applies");
            Capture(scene, head, "scene2_applied_marker_only_no_worldanker");

            rawCameraTexture = new Texture2D(4, 3, TextureFormat.RGB24, false);
            rawCameraTexture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
            rawCameraTexture.Apply();
            cameraOverlay = new ViveTrackerCameraOverlay(manager.transform);
            var projection = new MarkerBoardCalibrationCameraProjection(Pose.identity, new Vector2Int(640, 480),
                500f, 500f, 320f, 240f);
            var cameraFrame = FrameWithTrackers(2, "camera-overlay", "standing", null,
                ("CAMERA-TRACKER", "RightHand",
                    new Pose(Vector3.forward, Quaternion.Euler(25f, -35f, 15f)), true));
            var leftEe = new Pose(new Vector3(-0.2f, 0.05f, 1.1f), Quaternion.Euler(5f, -20f, 8f));
            var rightEe = new Pose(new Vector3(0.2f, -0.05f, 1.1f), Quaternion.Euler(-4f, 24f, -7f));
            cameraOverlay.Update(cameraFrame, Pose.identity, projection, true, leftEe, rightEe);
            view.SetCameraPreview(rawCameraTexture);
            view.SetCameraOverlay(cameraOverlay.Texture);
            Invoke(view, "ToggleCameraPreview");
            var overlayImage = Get<GameObject>(view, "m_root").GetComponentsInChildren<RawImage>(true)
                .Single(item => item.name == "RawCameraTrackerOverlay");
            var overlayTracker = manager.GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "ViveTracker CAMERA-TRACKER");
            var overlayCamera = manager.GetComponentsInChildren<Camera>(true)
                .Single(item => item.name == "VIVE Raw Camera Overlay Camera");
            var viewport = overlayCamera.WorldToViewportPoint(overlayTracker.position);
            var overlayTexture = cameraOverlay.Texture as RenderTexture;
            Require(overlayTexture != null && overlayImage.enabled &&
                overlayImage.texture == cameraOverlay.Texture,
                "Scene 2 composites the rendered VIVE mesh and RGB axes over the live camera surface");
            Require(HasVisiblePixels(overlayTexture),
                "Scene 2 camera overlay contains rendered tracker pixels instead of a blank transparent frame");
            Require(HasAxisColors(overlayTexture),
                "Scene 2 camera overlay renders independently visible red, green, and blue 6D axes");
            var eeAxes = manager.GetComponentsInChildren<LineRenderer>(true)
                .Where(item => item.name.StartsWith("Raw Camera UMI EE ")).ToArray();
            Require(eeAxes.Length == 6 && eeAxes.All(axis => axis.positionCount == 2),
                "Raw-camera overlay renders both trim-adjusted UMI EE RGB axis triads");
            Require(Mathf.Abs(viewport.x - 0.5f) < 0.001f && Mathf.Abs(viewport.y - 0.5f) < 0.001f && viewport.z > 0f,
                "Scene 2 camera intrinsics project a centered tracker to the center of the raw image");
            Capture(scene, head, "scene2_raw_preview_tracker_overlay");
            Invoke(view, "ToggleCameraPreview");
            view.SetCameraOverlay(null);
            view.SetCameraPreview(null);

            alignment.ObserveFrame(FrameWithTrackers(2, "ui-b", "standing", null,
                ("OTHER-LIVE", "RightHand", Pose.identity, true)));
            preview.Hide();
            Invoke(manager, "UpdateStatus");
            Require(!alignment.IsApplied && Status(view).text.Contains("confirm fixed origin"),
                "Scene 2 stream transition is pending, not stale-applied");
            Capture(scene, head, "scene2_origin_pending");

            Set(manager, "m_observation", null);
            Set(manager, "m_frame", Frame(Pose.identity, 3, "ui-b", "standing", TestSerial, "RightHand"));
            Invoke(manager, "HandleAction", 0);
            Invoke(manager, "UpdateStatus");
            Require(Status(view).text.Contains("CAPTURE BLOCKED"),
                "Scene 2 wrong-role/missing-marker manual capture is blocked");
            Capture(scene, head, "scene2_wrong_role_missing_marker");

            alignment.ClearAlignment();
            preview.Hide();
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene2_cleared_not_applied");
            CheckInteractiveButtons(scene, head, view, manager, "scene2", AlignmentTitles);
        }
        finally
        {
            cameraOverlay?.Dispose();
            if (rawCameraTexture != null) Object.DestroyImmediate(rawCameraTexture);
            markerVisual?.Dispose();
            preview?.Dispose();
            receiver?.Dispose();
            view?.Dispose();
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckInteractiveButtons(Scene scene, Transform head, HmdViveCalibrationView view,
        object manager, string prefix, string[] titles)
    {
        var hand = new GameObject(prefix + "ControllerFixture").transform;
        SceneManager.MoveGameObjectToScene(hand.gameObject, scene);
        hand.position = head.position + new Vector3(-0.3f, -0.2f, 0.65f);
        var buttons = Get<Collider[]>(view, "m_buttons");
        var labels = Get<TextMesh[]>(view, "m_labels");
        var clicks = 0;
        Action<int> clicked = action => { clicks++; Invoke(manager, "HandleAction", action); };
        view.Clicked += clicked;
        try
        {
            Require(labels.Take(titles.Length).Select(label => label.text).SequenceEqual(titles),
                prefix + " keeps every production action label before the camera control");
            var handHint = Get<GameObject>(view, "m_root").GetComponentsInChildren<TextMesh>(true)
                .Single(label => label.name == "HandInputHint");
            Require(handHint.gameObject.activeSelf && handHint.text == "Hands: aim + index pinch",
                prefix + " shows concise hand aim and index-pinch instructions");
            Physics.SyncTransforms();
            for (var index = 0; index < titles.Length; index++)
            {
                view.Poll(null, null);
                hand.LookAt(buttons[index].transform.position);
                view.UpdateControllers(hand, true, null, false);
                view.Poll(hand, null);
                Require(Get<int>(view, "m_hover") == index, prefix + " production ray hits button " + index);
                Capture(scene, head, $"{prefix}_button_{index}_rest");
                Set(view, "m_hoverStarted", Time.unscaledTime - 1f);
                view.Poll(hand, null);
                Capture(scene, head, $"{prefix}_button_{index}_mid");
                Set(view, "m_hoverStarted", Time.unscaledTime - 2.1f);
                view.Poll(hand, null);
                Require(clicks == index, prefix + " hover alone never executes button " + index);
                view.Poll(hand, null, false, false, true, false);
                view.Poll(hand, null);
                Require(clicks == index + 1, prefix + " controller selection immediately emits action " + index + " once");
                Capture(scene, head, $"{prefix}_button_{index}_settled");
            }
            var beforeSelection = clicks;
            view.Poll(null, null, false, false, true, true);
            Require(clicks == beforeSelection, prefix + " selection without a target does nothing");
            var rightPointer = new GameObject(prefix + "RightSelectionFixture").transform;
            try
            {
                rightPointer.position = hand.position + Vector3.right * 0.2f;
                hand.LookAt(buttons[0].transform.position);
                rightPointer.LookAt(buttons[3].transform.position);
                var selected = -1;
                Action<int> record = action => selected = action;
                view.Clicked += record;
                view.Poll(hand, rightPointer, false, false, false, true);
                view.Clicked -= record;
                Require(selected == 3 && clicks == beforeSelection + 1,
                    prefix + " right selection wins over another pointer hovering a different button immediately");
                view.Poll(hand, rightPointer);
                Require(clicks == beforeSelection + 1, prefix + " no repeated selection without a new press edge");
            }
            finally { Object.DestroyImmediate(rightPointer.gameObject); }
            view.Poll(null, null);
            hand.LookAt(buttons[titles.Length].transform.position);
            view.Poll(hand, null, false, false, true, false);
            Require(Get<bool>(view, "m_previewVisible"), prefix + " controller selects Raw camera immediately");
            view.Poll(hand, null);
            view.Poll(hand, null, false, false, true, false);
            Require(!Get<bool>(view, "m_previewVisible"), prefix + " next controller press toggles Raw camera off");
            var controllerClicks = clicks;
            hand.LookAt(buttons[0].transform.position);
            view.Poll(hand, null, true, false, false, false);
            Set(view, "m_hoverStarted", Time.unscaledTime - 3f);
            view.Poll(hand, null, true, false, false, false);
            Require(clicks == controllerClicks, prefix + " hand hover alone never triggers controller dwell");
            Capture(scene, head, prefix + "_hand_target");
            view.Poll(hand, null, true, false, true, false);
            Require(clicks == controllerClicks + 1, prefix + " hand pinch triggers the targeted action once");
            var pressedColor = new MaterialPropertyBlock();
            Get<Renderer[]>(view, "m_renderers")[0].GetPropertyBlock(pressedColor);
            Require(labels[0].text == titles[0] + "  OK" &&
                ColorNear(pressedColor.GetColor("_Color"), new Color(0.12f, 0.7f, 0.35f)),
                prefix + " hand pinch shows a visible green OK confirmation on the targeted button");
            Capture(scene, head, prefix + "_hand_pressed");
            Set(view, "m_handConfirmationUntil", Time.unscaledTime - 0.01f);
            view.Poll(hand, null, true, false, false, false);
            Require(clicks == controllerClicks + 1 && labels[0].text == titles[0],
                prefix + " expired confirmation clears while held hand pinch does not repeat the targeted action");

            CheckCameraPreview(scene, head, view, hand, prefix, buttons[titles.Length], () => clicks);
            var axes = Get<Transform[]>(view, "m_controllerAxes");
            var rays = Get<LineRenderer[]>(view, "m_controllerRays");
            Require(axes[0].gameObject.activeSelf && axes[0].GetComponentsInChildren<LineRenderer>().Length == 3 && rays[0].enabled,
                prefix + " controller RGB axes and interaction ray are visible together");
            view.UpdateControllers(null, false, null, false);
            view.Poll(null, null);
            Require(!axes[0].gameObject.activeSelf && !rays[0].enabled,
                prefix + " lost controller hides both axes and ray");
        }
        finally
        {
            view.Clicked -= clicked;
            view.UpdateControllers(null, false, null, false);
            Object.DestroyImmediate(hand.gameObject);
        }
    }

    private static void CheckCameraPreview(Scene scene, Transform head, HmdViveCalibrationView view,
        Transform pointer, string prefix, Collider toggle, Func<int> actionClicks)
    {
        var texture = new Texture2D(4, 3, TextureFormat.RGB24, false);
        texture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
        texture.Apply();
        try
        {
            view.SetCameraPreview(texture);
            var image = Get<RawImage>(view, "m_cameraImage");
            var waiting = Get<TextMesh>(view, "m_cameraWaiting");
            Require(!image.enabled && image.texture == texture && !waiting.gameObject.activeSelf,
                prefix + " raw preview starts OFF while retaining the live camera texture");
            Capture(scene, head, prefix + "_raw_preview_off");

            view.Poll(null, null, true, false, false, false);
            pointer.LookAt(toggle.transform.position);
            var clicksBeforeOn = actionClicks();
            view.Poll(pointer, null, true, false, true, false);
            var expectedSize = prefix == "scene2" ? new Vector2(720f, 540f) : new Vector2(400f, 300f);
            Require(image.enabled && !waiting.gameObject.activeSelf &&
                Vector2.Distance(image.rectTransform.sizeDelta, expectedSize) < 0.01f,
                prefix + " one hand pinch turns raw preview ON with source aspect ratio preserved");
            if (prefix == "scene2")
            {
                var overlay = Get<GameObject>(view, "m_root").GetComponentsInChildren<RawImage>(true)
                    .SingleOrDefault(item => item.name == "RawCameraTrackerOverlay");
                Require(overlay != null && overlay.rectTransform.sizeDelta == image.rectTransform.sizeDelta,
                    "scene2 raw preview reserves an exactly registered tracker overlay surface");
            }
            Require(actionClicks() == clicksBeforeOn,
                prefix + " raw preview ON toggle remains internal and emits no manager action");
            Capture(scene, head, prefix + "_raw_preview_on");
            view.Poll(pointer, null, true, false, false, false);
            Require(image.enabled, prefix + " repeated held pinch cannot toggle raw preview twice");

            view.SetCameraPreview(null);
            Require(!image.enabled && waiting.gameObject.activeSelf,
                prefix + " raw preview ON shows an explicit waiting state when camera updates are lost");
            Capture(scene, head, prefix + "_raw_preview_waiting");

            view.SetCameraPreview(texture);
            view.Poll(null, null, true, false, false, false);
            pointer.LookAt(toggle.transform.position);
            var clicksBeforeOff = actionClicks();
            view.Poll(pointer, null, true, false, true, false);
            Require(!image.enabled && image.texture == texture && !waiting.gameObject.activeSelf,
                prefix + " raw preview OFF keeps the camera texture alive without showing a stale frame");
            Require(actionClicks() == clicksBeforeOff,
                prefix + " raw preview OFF toggle remains internal and emits no manager action");
            Capture(scene, head, prefix + "_raw_preview_off_again");
        }
        finally
        {
            Object.DestroyImmediate(texture);
        }
    }

    private static void RequireConciseHud(string text, string prefix)
    {
        Require(!text.Contains(TestSerial) && !text.Contains("tcp://") && !text.Contains("seq=") &&
            !text.Contains("frames=") && !text.Contains("age=") && !text.Contains(" Hz"),
            prefix + " HUD omits tracker serial, endpoint, timestamps, rates, and frame counters");
    }

    private static bool ColorNear(Color actual, Color expected) =>
        Mathf.Abs(actual.r - expected.r) < 0.001f && Mathf.Abs(actual.g - expected.g) < 0.001f &&
        Mathf.Abs(actual.b - expected.b) < 0.001f && Mathf.Abs(actual.a - expected.a) < 0.001f;

    private static bool HasVisiblePixels(RenderTexture source)
    {
        var previous = RenderTexture.active;
        var copy = new Texture2D(source.width, source.height, TextureFormat.RGBA32, false);
        try
        {
            RenderTexture.active = source;
            copy.ReadPixels(new Rect(0f, 0f, source.width, source.height), 0, 0);
            copy.Apply();
            return copy.GetPixels32().Any(pixel => pixel.a > 12);
        }
        finally
        {
            RenderTexture.active = previous;
            Object.DestroyImmediate(copy);
        }
    }

    private static bool HasAxisColors(RenderTexture source)
    {
        var previous = RenderTexture.active;
        var copy = new Texture2D(source.width, source.height, TextureFormat.RGBA32, false);
        try
        {
            RenderTexture.active = source;
            copy.ReadPixels(new Rect(0f, 0f, source.width, source.height), 0, 0);
            copy.Apply();
            var red = false;
            var green = false;
            var blue = false;
            foreach (var pixel in copy.GetPixels32())
            {
                red |= pixel.r > 100 && pixel.r > pixel.g * 2 && pixel.r > pixel.b * 2;
                green |= pixel.g > 100 && pixel.g > pixel.r * 2 && pixel.g > pixel.b * 2;
                blue |= pixel.b > 100 && pixel.b > pixel.r * 2 && pixel.b > pixel.g * 2;
            }
            return red && green && blue;
        }
        finally
        {
            RenderTexture.active = previous;
            Object.DestroyImmediate(copy);
        }
    }

    private static Transform FindHead(Scene scene)
    {
        var head = scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<Transform>(true))
            .First(transform => transform.name == "CenterEyeAnchor");
        head.SetPositionAndRotation(new Vector3(0f, 1.6f, 0f), Quaternion.identity);
        return head;
    }

    private static TextMesh Status(HmdViveCalibrationView view) => Get<TextMesh>(view, "m_status");

    private static MarkerBoardCalibrationCamera SyntheticCamera(string status)
    {
#pragma warning disable SYSLIB0050
        var camera = (MarkerBoardCalibrationCamera)FormatterServices.GetUninitializedObject(typeof(MarkerBoardCalibrationCamera));
#pragma warning restore SYSLIB0050
        Set(camera, "<Status>k__BackingField", status);
        return camera;
    }
}
