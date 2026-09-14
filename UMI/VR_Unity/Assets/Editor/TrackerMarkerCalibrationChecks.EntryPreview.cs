using System;
using System.IO;
using System.Linq;
using PassthroughCameraSamples.Calibration2;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class TrackerMarkerCalibrationChecks
{
    private static void CheckCalibration2EntryPreview(Scene scene, Transform head, Calibration2Manager manager,
        TrackerMarkerAlignment original, ViveTrackerVisualization preview)
    {
        var root = Path.Combine(Output, "entry-preview-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var alignment = new TrackerMarkerAlignment();
        try
        {
            Set(manager, "m_alignment", alignment);
            Set(manager, "m_frame", null);
            alignment.LoadLatest(root);
            var marker = new Pose(head.TransformPoint(new Vector3(-0.10f, -0.18f, 1.0f)),
                head.rotation * Quaternion.Euler(8f, 25f, 5f));
            SetEntryMarker(manager, marker);
            Require(!manager.GetComponentsInChildren<Transform>().Any(t => t.name == "VIVE Tracker 3.0 mesh"),
                "Calibration2 entry without saved mount hides tracker");
            var x = new Pose(new Vector3(0.12f, 0.03f, 0.02f), Quaternion.Euler(12f, -24f, 7f));
            TrackerMarkerCalibrationStore.SaveMount(root, new TrackerMarkerCalibrationResult
            {
                MarkerFromWorldAnker = x, QuestFromSteamVr = Pose.identity,
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, ExcitationRatio = 0.2d
            }, TestSerial, "entry", "standing",
                new[] { new TrackerMarkerPosePair(marker, Compose(marker, x), 1, 1, "fixture") });
            alignment.LoadLatest(root);
            SetEntryMarker(manager, marker);
            var tracker = manager.GetComponentsInChildren<Transform>()
                .Single(t => t.name == "VIVE Tracker 3.0 mesh").parent;
            Require(alignment.HasMount && !alignment.HasFixedMarker && !alignment.IsApplied &&
                PoseNear(new Pose(tracker.position, tracker.rotation), Compose(marker, x)),
                "Calibration2 loads mount from disk and immediately previews marker times X without K/Y/ZMQ");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene2_entry_marker_preview");

            marker.position += head.right * 0.17f;
            marker.rotation *= Quaternion.Euler(15f, 0f, -10f);
            SetEntryMarker(manager, marker);
            Require(PoseNear(new Pose(tracker.position, tracker.rotation), Compose(marker, x)),
                "Calibration2 entry preview follows moved marker");
            Capture(scene, head, "scene2_entry_marker_moved");
            Set(manager, "m_observation", (TrackerMarkerObservation?)Observation(marker, Pose.identity, 11,
                Time.realtimeSinceStartupAsDouble - 0.6d));
            Invoke(manager, "UpdatePreview");
            Require(!tracker.gameObject.activeSelf, "Calibration2 stale entry marker hides preview");
            Set(manager, "m_observation", null);
            Get<TrackerMarkerVisualHelper>(manager, "m_markerVisual").Update(null);
            Set(Get<TrackerMarkerCamera>(manager, "m_camera"), "<Status>k__BackingField", "Tracker marker 0 not found");
            Invoke(manager, "UpdatePreview");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene2_entry_marker_hidden");
            Set(manager, "m_headTracked", false);
            SetEntryMarker(manager, marker);
            Require(!tracker.gameObject.activeSelf, "Calibration2 lost Quest tracking hides entry preview");
            Set(manager, "m_headTracked", true);
            SetEntryMarker(manager, marker);
            Require(tracker.gameObject.activeSelf, "Calibration2 fresh marker restores entry preview");

            var y = new Pose(new Vector3(0.3f, -0.1f, 0.2f), Quaternion.Euler(0f, 30f, 0f));
            var lighthouseTracker = Compose(Compose(Inverse(y), marker), x);
            FeedRegistration(alignment, marker, lighthouseTracker, "entry", "standing", 0d);
            Require(alignment.IsApplied, "Calibration2 registration still applies Lighthouse alignment");
            var other = new Pose(head.TransformPoint(new Vector3(0.18f, -0.2f, 1.05f)), Quaternion.identity);
            Set(manager, "m_frame", FrameWithTrackers(100, "entry", "standing", null,
                (TestSerial, "WorldAnker", lighthouseTracker, true),
                ("ENTRY-OTHER", "LeftHand", Compose(Inverse(y), other), true)));
            Set(manager, "m_observation", null);
            Invoke(manager, "UpdatePreview");
            var meshes = manager.GetComponentsInChildren<Transform>().Where(t => t.name == "VIVE Tracker 3.0 mesh").ToArray();
            Require(meshes.Length == 2 && meshes.Any(t => PoseNear(new Pose(t.parent.position, t.parent.rotation), other)),
                "After registration all ZMQ trackers render in Y even without a visible marker");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "scene2_entry_transition_aligned");
            Set(manager, "m_frame", null);
            Invoke(manager, "UpdatePreview");
            Require(!manager.GetComponentsInChildren<Transform>().Any(t => t.name == "VIVE Tracker 3.0 mesh"),
                "Aligned ZMQ loss hides models rather than retaining old entry pose");
        }
        finally
        {
            preview.Hide();
            Set(manager, "m_alignment", original);
            Set(manager, "m_observation", null);
            Set(manager, "m_frame", null);
            Set(manager, "m_headTracked", true);
            Get<TrackerMarkerVisualHelper>(manager, "m_markerVisual").Update(null);
            Directory.Delete(root, true);
        }
    }

    private static void SetEntryMarker(Calibration2Manager manager, Pose marker)
    {
        Set(Get<TrackerMarkerCamera>(manager, "m_camera"), "<Status>k__BackingField", "Tracker marker 0 detected (fixture)");
        Set(manager, "m_observation", (TrackerMarkerObservation?)Observation(marker, Pose.identity, 10,
            Time.realtimeSinceStartupAsDouble));
        Get<TrackerMarkerVisualHelper>(manager, "m_markerVisual").Update(marker);
        Invoke(manager, "UpdatePreview");
    }
}
