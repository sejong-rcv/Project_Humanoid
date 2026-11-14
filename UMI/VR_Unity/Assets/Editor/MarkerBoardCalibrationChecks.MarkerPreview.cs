using System;
using System.IO;
using System.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckMarkerDrivenPreview(Scene scene, Transform head,
        MarkerBoardCalibrationManager manager, MarkerBoardCalibrationSession session,
        ViveTrackerVisualization preview)
    {
        var root = Path.Combine(Output, "marker-preview-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var mount = new Pose(new Vector3(0.12f, 0.04f, 0.02f), Quaternion.Euler(12f, 34f, -8f));
            SeedPreviewSession(session, mount, 200);
            Set(manager, "m_frame", null);
            Set(manager, "m_headTracked", true);
            var marker = new Pose(head.TransformPoint(new Vector3(-0.12f, -0.10f, 1.0f)),
                head.rotation * Quaternion.Euler(10f, 25f, 5f));
            Set(manager, "m_observation", (MarkerBoardCalibrationObservation?)Observation(marker, Pose.identity, 100,
                Time.realtimeSinceStartupAsDouble));
            Invoke(manager, "UpdatePreview");
            Require(!manager.GetComponentsInChildren<Transform>().Any(t => t.name == "VIVE Tracker 3.0 mesh"),
                "Solved-only result does not activate marker-driven preview before successful save");
            Require((bool)Invoke(manager, "SaveCalibration", root), "Actual mount save enables preview");
            RefreshMarkerPreview(manager, marker, 101);
            var expected = Compose(marker, mount);
            var mesh = manager.GetComponentsInChildren<Transform>().Single(t => t.name == "VIVE Tracker 3.0 mesh");
            var tracker = mesh.parent;
            Require(PoseNear(new Pose(tracker.position, tracker.rotation), expected),
                "Saved preview composes QuestFromMarker times MarkerFromWorldAnker with ZMQ absent");
            Require(tracker.GetComponentsInChildren<LineRenderer>().Length == 3,
                "Marker-driven tracker has real mesh and three RGB axes");
            Require(!tracker.GetComponentsInChildren<TextMesh>().Any(),
                "Marker-derived preview omits floating serial text that can overlap HUD");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_marker_driven_active");

            marker.position += head.right * 0.2f;
            marker.rotation *= Quaternion.Euler(-15f, 10f, 20f);
            Set(manager, "m_frame", Frame(new Pose(Vector3.one * 100f, Quaternion.identity), 1000));
            RefreshMarkerPreview(manager, marker, 102);
            expected = Compose(marker, mount);
            Require(PoseNear(new Pose(tracker.position, tracker.rotation), expected),
                "Moving and rotating marker drives preview despite conflicting ZMQ pose");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_marker_driven_moved");

            Set(manager, "m_observation", (MarkerBoardCalibrationObservation?)Observation(marker, Pose.identity, 103,
                Time.realtimeSinceStartupAsDouble - 0.6d));
            Invoke(manager, "UpdatePreview");
            Require(!tracker.gameObject.activeSelf, "Stale marker hides saved tracker preview");
            Set(manager, "m_observation", null);
            Get<MarkerBoardCalibrationVisualHelper>(manager, "m_markerVisual").Update(null);
            Set(Get<MarkerBoardCalibrationCamera>(manager, "m_camera"), "<Status>k__BackingField", "Tracker marker 0 not found");
            Invoke(manager, "UpdatePreview");
            Require(!tracker.gameObject.activeSelf, "Missing marker never falls back to ZMQ");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene1_marker_driven_hidden");

            Set(manager, "m_headTracked", false);
            RefreshMarkerPreview(manager, marker, 104);
            Require(!tracker.gameObject.activeSelf, "Quest tracking loss hides marker-driven tracker");
            Invoke(manager, "InvalidateQuestContinuity");
            Set(manager, "m_headTracked", true);
            RefreshMarkerPreview(manager, marker, 105);
            Require(tracker.gameObject.activeSelf && PoseNear(new Pose(tracker.position, tracker.rotation), expected),
                "Saved rigid mount survives recenter while new marker pose anchors preview");

            var blocked = Path.Combine(root, "not-a-directory");
            File.WriteAllText(blocked, "fixture");
            SeedPreviewSession(session, new Pose(Vector3.one, Quaternion.identity), 300);
            Require(!(bool)Invoke(manager, "SaveCalibration", blocked), "Failed file save cannot activate a new mount");
            RefreshMarkerPreview(manager, marker, 106);
            Require(PoseNear(new Pose(tracker.position, tracker.rotation), expected),
                "Failed save preserves previously saved preview mount");

            session.Select("DIFFERENT-TRACKER");
            RefreshMarkerPreview(manager, marker, 107);
            Require(!tracker.gameObject.activeSelf, "Saved mount is never applied to a different selected serial");
            session.Select(TestSerial);
        }
        finally
        {
            preview.Hide();
            Directory.Delete(root, true);
        }
    }

    private static void RefreshMarkerPreview(MarkerBoardCalibrationManager manager, Pose marker, long sequence)
    {
        Get<MarkerBoardCalibrationVisualHelper>(manager, "m_markerVisual").Update(marker);
        Set(Get<MarkerBoardCalibrationCamera>(manager, "m_camera"), "<Status>k__BackingField", "Tracker marker 0 detected (fixture)");
        Set(manager, "m_observation", (MarkerBoardCalibrationObservation?)Observation(marker, Pose.identity, sequence,
            Time.realtimeSinceStartupAsDouble));
        Invoke(manager, "UpdatePreview");
    }

    private static void SeedPreviewSession(MarkerBoardCalibrationSession session, Pose mount, long sequenceBase)
    {
        session.Reset();
        for (var i = 0; i < 3; i++)
        {
            var marker = DiversePose(i);
            var now = Time.realtimeSinceStartupAsDouble;
            session.Observe(Frame(Compose(marker, mount), sequenceBase + i, "preview"),
                Observation(marker, Pose.identity, sequenceBase + i, now), now);
            session.BeginCapture(now);
        }
        Require(session.Solve(), "Preview fixture computes a real three-pose calibration before saving");
    }
}
