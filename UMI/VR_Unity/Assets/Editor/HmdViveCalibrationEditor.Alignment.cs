using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEditor.SceneManagement;
using UnityEngine;

public static partial class HmdViveCalibrationEditor
{
    private static void CheckAlignment(UnityEngine.SceneManagement.Scene scene, Transform head,
        HmdViveCalibrationManager manager, HmdViveCalibrationSession session, HmdViveCalibrationResult result, string saved)
    {
        using var applied = new ViveTrackerAlignment();
        using var loaded = new ViveTrackerAlignment();
        using var preview = new ViveTrackerVisualization(manager.transform, head);
        var originalHead = new Pose(head.position, head.rotation);
        var tracker = HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(result.QuestFromSteamVr),
            HmdViveHandEyeSolver.Compose(originalHead, result.HeadFromTracker));
        var otherWorld = new Pose(originalHead.position + new Vector3(0.3f, -0.1f, 1f), Quaternion.Euler(20, 30, 10));
        var other = HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(result.QuestFromSteamVr), otherWorld);
        var frame = Frame(tracker, 900, "fixture", "Unassigned", true, other);
        Set(manager, "m_alignment", applied);
        Set(manager, "m_preview", preview);
        Set(manager, "m_frame", frame);
        typeof(HmdViveCalibrationManager).GetMethod("ApplySavedCalibration", Private).Invoke(manager, new object[] { saved });
        Require(applied.IsApplied, "Successful save immediately applies solved alignment in calibration scene");
        var visual = manager.GetComponentsInChildren<Transform>(true).Single(t => t.name == "ViveTracker A-ASSIGNED");
        Require(PoseNear(new Pose(visual.position, visual.rotation), otherWorld), "Mesh world pose equals Y times Unity-converted tracker pose");
        var mesh = visual.Find("VIVE Tracker 3.0 mesh");
        Require(Quaternion.Angle(mesh.localRotation, Quaternion.Euler(0f, 180f, 0f)) < 0.001f &&
            mesh.localPosition == Vector3.zero && mesh.localScale == Vector3.one,
            "Only mesh basis is corrected by local Y 180 degrees without offset or scale");
        var axisNames = new[] { "+X", "+Y", "+Z" };
        var axisDirections = new[] { Vector3.right, Vector3.up, Vector3.forward };
        for (var i = 0; i < axisNames.Length; i++)
        {
            var axis = visual.Find(axisNames[i]);
            Require(axis.localRotation == Quaternion.identity &&
                Vector3.Distance(axis.GetComponent<LineRenderer>().GetPosition(1), axisDirections[i] * 0.14f) < 0.00001f,
                "Mesh correction leaves tracker " + axisNames[i] + " axis unchanged");
        }
        Refresh(manager);
        var view = (HmdViveCalibrationView)typeof(HmdViveCalibrationManager).GetField("m_view", Private).GetValue(manager);
        var status = (TextMesh)typeof(HmdViveCalibrationView).GetField("m_status", Private).GetValue(view);
        Require(status.richText && status.text.StartsWith("HMD / VIVE RIGID CALIBRATION\n<color=#66FF99><b>VIVE calibration: APPLIED"),
            "Calibration HUD prominently highlights actual applied state below title");
        Require(!applied.Status.Contains("<color="), "Device calibration logs stay plain text");
        Capture(scene, head, "alignment_saved");
        head.position += Vector3.right * 0.2f;
        preview.Update(frame, applied.WorldFromSteamVr, true);
        Require(PoseNear(new Pose(visual.position, visual.rotation), otherWorld), "Aligned mesh does not follow head movement");
        head.SetPositionAndRotation(originalHead.position, originalHead.rotation);

        loaded.LoadLatest(Path.GetDirectoryName(saved));
        Require(loaded.HasCalibration && !loaded.IsApplied && loaded.FilePath == Path.Combine(saved, "calibration.json"),
            "Latest saved mount loads without blindly reusing an old Quest world origin");
        Set(manager, "m_alignment", loaded);
        preview.Update(frame, loaded.WorldFromSteamVr, true);
        Require(!visual.gameObject.activeSelf, "Pending alignment hides misleading preview geometry");
        Refresh(manager);
        Require(status.text.StartsWith("HMD / VIVE RIGID CALIBRATION\nVIVE calibration: LOADED / NOT APPLIED") &&
            !status.text.Contains("<color=#66FF99>"), "Loaded-only calibration does not display applied highlight");
        Capture(scene, head, "alignment_loaded");

        var shift = new Pose(new Vector3(0.4f, 0.1f, -0.3f), Quaternion.Euler(0, 20, 0));
        var currentHead = HmdViveHandEyeSolver.Compose(shift, originalHead);
        var expected = HmdViveHandEyeSolver.Compose(shift, result.QuestFromSteamVr);
        head.SetPositionAndRotation(currentHead.position, currentHead.rotation);
        for (var i = 0; i < 31; i++) loaded.Update(Frame(tracker, 1000 + i, "new-stream", "Unassigned", true, other), currentHead, true, i / 30f);
        Require(loaded.IsApplied && PoseNear(loaded.WorldFromSteamVr.Value, expected), "Saved mount reanchors after app/scene origin and stream changes");
        view.SetStatus(loaded.Status);
        var plainStatus = status.text;
        view.SetStatus(loaded.HudStatus);
        var highlightedStatus = status.text.Replace("<color=#66FF99><b>", "").Replace("</b></color>", "");
        Require(plainStatus == highlightedStatus,
            "Applied highlight must preserve visible line breaks; plain=" + plainStatus.Replace('\n', '|') +
            "; highlighted=" + highlightedStatus.Replace('\n', '|'));
        preview.Update(frame, loaded.WorldFromSteamVr, true);
        Require(PoseNear(new Pose(visual.position, visual.rotation), HmdViveHandEyeSolver.Compose(shift, otherWorld)), "Loaded alignment drives actual mesh position and rotation");
        Refresh(manager);
        Capture(scene, head, "alignment_reanchored");
        loaded.Invalidate();
        preview.Update(frame, loaded.WorldFromSteamVr, true);
        Refresh(manager);
        Capture(scene, head, "alignment_recenter");
        Require(!loaded.IsApplied && !visual.gameObject.activeSelf, "Recenter invalidates alignment and hides geometry until reanchored");
        for (var i = 0; i < 31; i++) loaded.Update(Frame(tracker, 1100 + i, "new-stream", "RightHand", true, other), currentHead, true, 2f + i / 30f);
        Require(!loaded.IsApplied, "A different Unassigned serial cannot substitute for the saved rigid mount");
        Refresh(manager);
        Capture(scene, head, "alignment_wrong_tracker");
        for (var i = 0; i < 31; i++) loaded.Update(Frame(tracker, 1200 + i, "new-stream", "Unassigned", true, other), currentHead, true, 4f + i / 30f);
        Require(loaded.IsApplied, "Saved tracker recovery reapplies alignment after stationary window");
        loaded.Update(frame, currentHead, false, 6f);
        Require(!loaded.IsApplied, "HMD tracking loss invalidates alignment");
        preview.Update(frame, loaded.WorldFromSteamVr, true);
        Refresh(manager);
        Capture(scene, head, "alignment_head_lost");
        for (var i = 0; i < 31; i++) loaded.Update(Frame(tracker, 1300 + i, "latest", "Unassigned", true, other), currentHead, true, 7f + i / 30f);
        CheckIgrisAlignmentUi(loaded, frame);
        head.SetPositionAndRotation(originalHead.position, originalHead.rotation);
        Set(manager, "m_alignment", null);
        Set(manager, "m_preview", null);
        Set(manager, "m_frame", null);

        using var invalid = new ViveTrackerAlignment();
        var invalidRoot = Path.Combine(Output, "AlignmentInvalid", Guid.NewGuid().ToString("N"));
        invalid.LoadLatest(invalidRoot);
        Require(!invalid.HasCalibration && invalid.Status.Contains("no file"), "Missing calibration is explicitly NOT APPLIED");
        var invalidFolder = Path.Combine(invalidRoot, "latest");
        Directory.CreateDirectory(invalidFolder);
        var document = JObject.Parse(File.ReadAllText(Path.Combine(saved, "calibration.json")));
        document["T_HMD_Tracker"]["quaternion_xyzw"] = new JArray(0, 0, 0, 0);
        File.WriteAllText(Path.Combine(invalidFolder, "calibration.json"), document.ToString());
        invalid.LoadLatest(invalidRoot);
        Require(!invalid.HasCalibration && !invalid.IsApplied && invalid.Status.Contains("invalid/unreadable"), "Invalid mount quaternion is rejected without fallback");
        File.WriteAllText(Path.Combine(invalidFolder, "calibration.json"), "invalid JSON");
        invalid.LoadLatest(invalidRoot);
        Require(!invalid.HasCalibration && !invalid.IsApplied, "Malformed saved JSON cannot claim applied alignment");
    }

    private static bool PoseNear(Pose a, Pose b) => Vector3.Distance(a.position, b.position) < 0.0001f && Quaternion.Angle(a.rotation, b.rotation) < 0.1f;

    private static void CheckIgrisAlignmentUi(ViveTrackerAlignment alignment, ViveTrackerStatusFrame frame)
    {
        var scene = EditorSceneManager.OpenPreviewScene("Assets/PassthroughCameraApiSamples/HmdIgrisTrajectory/Trajectory Send.unity");
        var roots = scene.GetRootGameObjects();
        var manager = roots.SelectMany(r => r.GetComponentsInChildren<HmdIgrisTrajectoryManager>(true)).Single();
        var head = roots.SelectMany(r => r.GetComponentsInChildren<Transform>(true)).First(t => t.name == "CenterEyeAnchor");
        head.SetPositionAndRotation(new Vector3(0, 1.6f, 0), Quaternion.identity);
        using var preview = new ViveTrackerVisualization(manager.transform, head);
        try
        {
            Set(manager, "m_head", head);
            Set(manager, "m_viveAlignment", alignment);
            Set(manager, "m_viveTrackerVisualization", preview);
            typeof(HmdIgrisTrajectoryManager).GetMethod("CreateHeadLockedUi", Private).Invoke(manager, null);
            var status = (TextMesh)typeof(HmdIgrisTrajectoryManager).GetField("m_statusText", Private).GetValue(manager);
            Require(Mathf.Abs(status.transform.localPosition.y - 0.13f) < 0.00001f, "HMD Igris status lowered 10 cm without changing size");
            preview.Update(frame, alignment.WorldFromSteamVr, true);
            typeof(HmdIgrisTrajectoryManager).GetMethod("UpdateStatusText", Private).Invoke(manager, null);
            Require(status.richText && status.text.StartsWith("<color=#66FF99><b>VIVE calibration: APPLIED") && status.text.Contains("File:"),
                "HMD Igris HUD highlights actual alignment application and source file");
            Capture(scene, head, "igris_alignment_applied");
            var reapplyVisual = typeof(HmdIgrisTrajectoryManager).GetMethod("SetViveReapplyButtonVisual", Private);
            var reapply = typeof(HmdIgrisTrajectoryManager).GetMethod("ReapplyViveCalibration", Private);
            var button = head.Find("ReapplyViveCalibrationButton");
            var play = head.Find("PlayIgrisTrajectoryButton");
            Require(button.localPosition.x - button.localScale.x / 2f > play.localPosition.x + play.localScale.x / 2f &&
                button.localPosition.y == play.localPosition.y, "Reapply VIVE button sits to the right of Play without overlap");
            var fileBefore = File.ReadAllBytes(alignment.FilePath);
            var mount = (Pose)typeof(ViveTrackerAlignment).GetField("m_headFromTracker", Private).GetValue(alignment);
            reapplyVisual.Invoke(manager, new object[] { false, 0f });
            Capture(scene, head, "igris_reapply_rest");
            reapplyVisual.Invoke(manager, new object[] { true, 1.5f });
            Capture(scene, head, "igris_reapply_hover");
            CheckReapplyRay(manager, button.GetComponent<Collider>());
            reapply.Invoke(manager, null);
            Require(!alignment.IsApplied && alignment.HasCalibration && alignment.Status.Contains("manual reapply"),
                "Manual button requests reanchor but retains saved mount");
            reapplyVisual.Invoke(manager, new object[] { true, 3f });
            preview.Update(frame, alignment.WorldFromSteamVr, true);
            typeof(HmdIgrisTrajectoryManager).GetMethod("UpdateStatusText", Private).Invoke(manager, null);
            Require(status.text.StartsWith("VIVE calibration: NOT APPLIED") && !status.text.Contains("<color=#66FF99>"),
                "HMD Igris HUD removes applied highlight when alignment becomes pending");
            Capture(scene, head, "igris_alignment_pending");
            Capture(scene, head, "igris_reapply_requested");
            Require(!manager.GetComponentsInChildren<Transform>(true).Single(t => t.name == "ViveTracker A-ASSIGNED").gameObject.activeSelf,
                "Manual reanchor hides old tracker visualization immediately");
            var tracker = frame.SteamVrPoses.First(p => frame.IsUnassigned(p.Key)).Value;
            var expected = HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Compose(new Pose(head.position, head.rotation), mount),
                HmdViveHandEyeSolver.Inverse(ViveTrackerStatusFrame.ToUnityPose(tracker)));
            for (var i = 0; i < 31; i++) alignment.Update(Frame(ViveTrackerStatusFrame.ToUnityPose(tracker), 2000 + i, frame.StreamId),
                new Pose(head.position, head.rotation), true, 10f + i / 30f);
            Require(alignment.IsApplied && PoseNear(alignment.WorldFromSteamVr.Value, expected),
                "Manual reanchor uses same stationary AX inverse(B) rule as initial alignment");
            Require(fileBefore.SequenceEqual(File.ReadAllBytes(alignment.FilePath)), "Manual reanchor does not write calibration.json");
            preview.Update(frame, alignment.WorldFromSteamVr, true);
            typeof(HmdIgrisTrajectoryManager).GetMethod("UpdateStatusText", Private).Invoke(manager, null);
            reapplyVisual.Invoke(manager, new object[] { false, 0f });
            Capture(scene, head, "igris_reapply_settled");
            Set(manager, "m_viveAlignment", null);
            reapply.Invoke(manager, null);
            reapplyVisual.Invoke(manager, new object[] { false, 0f });
            typeof(HmdIgrisTrajectoryManager).GetMethod("UpdateStatusText", Private).Invoke(manager, null);
            Capture(scene, head, "igris_alignment_missing");
        }
        finally
        {
            Set(manager, "m_viveAlignment", null);
            Set(manager, "m_viveTrackerVisualization", null);
            EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static void CheckReapplyRay(HmdIgrisTrajectoryManager manager, Collider originalButton)
    {
        var target = GameObject.CreatePrimitive(PrimitiveType.Cube);
        var controller = new GameObject("Reapply ray fixture").transform;
        try
        {
            target.transform.position = new Vector3(1000f, 1000f, 1000f);
            target.transform.localScale = originalButton.transform.localScale;
            controller.position = target.transform.position - Vector3.forward;
            controller.rotation = Quaternion.identity;
            Physics.SyncTransforms();
            var hitTest = typeof(HmdIgrisTrajectoryManager).GetMethod("IsHovering", Private | System.Reflection.BindingFlags.Static);
            Require((bool)hitTest.Invoke(null, new object[] { controller, target.GetComponent<Collider>() }),
                "Controller ray hits reapply-sized button using production physics path");
            Set(manager, "m_reapplyViveButtonCollider", target.GetComponent<Collider>());
            Set(manager, "m_leftController", controller);
            Set(manager, "m_reapplyViveHoverConsumed", true);
            controller.rotation = Quaternion.Euler(0f, 180f, 0f);
            typeof(HmdIgrisTrajectoryManager).GetMethod("UpdateViveReapplyHover", Private).Invoke(manager, null);
            Require(!(bool)typeof(HmdIgrisTrajectoryManager).GetField("m_reapplyViveHoverConsumed", Private).GetValue(manager),
                "Looking away resets reapply one-shot latch for the next activation");
        }
        finally
        {
            Set(manager, "m_reapplyViveButtonCollider", originalButton);
            Set(manager, "m_leftController", null);
            UnityEngine.Object.DestroyImmediate(target);
            UnityEngine.Object.DestroyImmediate(controller.gameObject);
        }
    }
}
