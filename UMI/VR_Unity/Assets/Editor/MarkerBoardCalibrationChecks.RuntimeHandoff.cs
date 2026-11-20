using PassthroughCameraSamples.CoordinateCalibration;
using System;
using System.IO;
using System.Linq;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    internal static void CheckRuntimeHandoff()
    {
        var runtime = typeof(CoordinateCalibrationAlignment).Assembly.GetType(
            "PassthroughCameraSamples.CoordinateCalibration.CoordinateCalibrationRuntimeAlignment");
        Require(runtime != null, "CoordinateCalibration publishes a session-only runtime alignment for HMD scenes");
        var root = Path.Combine(Output, "runtime-handoff-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var invalidate = runtime.GetMethod("Invalidate");
        var read = runtime.GetMethod("TryGet");
        var observe = runtime.GetMethod("ObserveStream");
        GameObject monitorOwner = null;
        object Snapshot()
        {
            var args = new object[] { null };
            return (bool)read.Invoke(null, args) ? args[0] : null;
        }
        Pose PoseOf(object snapshot, string name) => (Pose)snapshot.GetType().GetProperty(name).GetValue(snapshot);
        try
        {
            invalidate.Invoke(null, new object[] { "fixture" });
            var x = new Pose(new Vector3(0.07f, -0.03f, 0.09f), Quaternion.Euler(9f, 21f, -7f));
            var y = new Pose(new Vector3(0.6f, 0.2f, -0.4f), Quaternion.Euler(-3f, 33f, 2f));
            var marker = new Pose(new Vector3(0.2f, 1.1f, 0.8f), Quaternion.Euler(4f, 15f, -6f));
            var tracker = Compose(Compose(Inverse(y), marker), x);
            MarkerBoardCalibrationStore.SaveMount(root, new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = x, QuestFromSteamVr = y,
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, ExcitationRatio = 0.2d
            }, TestSerial, "handoff", "standing",
                new[] { new MarkerBoardCalibrationPosePair(marker, tracker, 1, 1, "fixture") });
            var alignment = new CoordinateCalibrationAlignment();
            alignment.LoadLatest(root, root);
            Require(Snapshot() == null, "Loading disk mount never publishes saved Y");
            FeedRegistration(alignment, marker, tracker, "handoff", "standing", 0d);
            var snapshot = Snapshot();
            Require(snapshot != null && AlignmentIsLevelAtAnchor(PoseOf(snapshot, "WorldFromSteamVr"), y,
                    tracker.position, Compose(marker, x).position) &&
                PoseNear(PoseOf(snapshot, "WorldMarker"), marker), "Actual registration publishes mean marker and computed Y");
            Require((string)snapshot.GetType().GetProperty("StreamId").GetValue(snapshot) == "handoff" &&
                (string)snapshot.GetType().GetProperty("Origin").GetValue(snapshot) == "standing", "Published metadata identifies live stream/origin");
            alignment.Update(Observation(Pose.identity, Pose.identity, 500, 2d), null, 2d);
            observe.Invoke(null, new object[] { null });
            Require(PoseNear(PoseOf(Snapshot(), "WorldMarker"), marker), "Later marker observations and null frames preserve registered marker");
            alignment.ClearAlignment();
            Require(Snapshot() == null, "Clear invalidates session handoff");
            var moved = Compose(new Pose(Vector3.right * 0.3f, Quaternion.Euler(0f, 17f, 0f)), marker);
            FeedMarkerOnly(alignment, moved, 3d);
            Require(Snapshot() != null && PoseNear(PoseOf(Snapshot(), "WorldMarker"), moved) &&
                PoseNear(PoseOf(Snapshot(), "WorldFromSteamVr"), alignment.WorldFromSteamVr.Value), "Actual marker-only reapply publishes fresh Y and marker");
            alignment.InvalidateQuestOrigin();
            Require(Snapshot() == null, "Quest recenter invalidates handoff");
            FeedMarkerOnly(alignment, moved, 5d);
            observe.Invoke(null, new object[] { Frame(tracker, 900, "different", "standing") });
            Require(Snapshot() == null, "Consumer-observed stream change invalidates handoff");
            FeedMarkerOnly(alignment, moved, 7d);
            observe.Invoke(null, new object[] { Frame(tracker, 901, "handoff", "seated") });
            Require(Snapshot() == null, "Consumer-observed origin change invalidates handoff");
            FeedMarkerOnly(alignment, moved, 9d);
            alignment.ReapplyFromMarker(Observation(moved, Pose.identity, 2000, 11d), 11d);
            Require(Snapshot() == null, "Starting another operation invalidates previous handoff immediately");
            FeedMarkerOnly(alignment, moved, 12d, 2100);
            alignment.LoadLatest(root, root);
            Require(Snapshot() == null, "Loading another alignment invalidates previous handoff");
            monitorOwner = new GameObject("RuntimeHandoffContinuityFixture");
            var monitor = monitorOwner.AddComponent<CoordinateCalibrationRuntimeAlignment>();
            foreach (var callback in new[] { "OnRecentered", "OnTrackingLost", "OnApplicationPause", "OnTrackingOriginChange" })
            {
                Require(CoordinateCalibrationRuntimeAlignment.Publish(y, marker, "handoff", "standing"), "Valid session publishes for " + callback);
                if (callback == "OnApplicationPause") Invoke(monitor, callback, true);
                else if (callback == "OnTrackingOriginChange") Invoke(monitor, callback, OVRManager.TrackingOrigin.FloorLevel, null);
                else Invoke(monitor, callback);
                Require(Snapshot() == null, "Persistent continuity monitor invalidates on " + callback);
            }
            CoordinateCalibrationRuntimeAlignment.Publish(y, marker, "handoff", "standing");
            Invoke(monitor, "OnApplicationPause", false);
            Require(Snapshot() != null, "Unpaused callback preserves valid handoff");
            Require(!CoordinateCalibrationRuntimeAlignment.Publish(new Pose(Vector3.one * float.NaN, Quaternion.identity),
                marker, "handoff", "standing") && Snapshot() == null, "Nonfinite alignment cannot publish");
            Require(!CoordinateCalibrationRuntimeAlignment.Publish(y, marker, " ", "standing") &&
                !CoordinateCalibrationRuntimeAlignment.Publish(y, marker, "handoff", " "), "Blank stream/origin cannot publish");
            CheckCoordinateSceneReentry();
        }
        finally
        {
            invalidate.Invoke(null, new object[] { "fixture complete" });
            if (monitorOwner != null) UnityEngine.Object.DestroyImmediate(monitorOwner);
            Directory.Delete(root, true);
        }
    }

    internal static void CheckCoordinateSceneReentry()
    {
        var root = Path.Combine(Output, "scene-reentry-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        var load = typeof(CoordinateCalibrationManager).GetMethod("LoadSceneAlignment",
            System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
        CoordinateCalibrationAlignment EnterScene() =>
            (CoordinateCalibrationAlignment)load.Invoke(null, new object[] { root, root });
        CoordinateCalibrationRuntimeAlignment.Invalidate("scene reentry fixture");
        try
        {
            var x = new Pose(new Vector3(0.07f, -0.03f, 0.09f), Quaternion.Euler(9f, 21f, -7f));
            var y = new Pose(new Vector3(0.6f, 0.2f, -0.4f), Quaternion.Euler(-3f, 33f, 2f));
            var marker = new Pose(new Vector3(0.2f, 1.1f, 0.8f), Quaternion.Euler(4f, 15f, -6f));
            var tracker = Compose(Compose(Inverse(y), marker), x);
            MarkerBoardCalibrationStore.SaveMount(root, new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = x, QuestFromSteamVr = y,
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, ExcitationRatio = 0.2d
            }, TestSerial, "scene-reentry", "standing",
                new[] { new MarkerBoardCalibrationPosePair(marker, tracker, 1, 1, "fixture") });
            var first = EnterScene();
            FeedRegistration(first, marker, tracker, "scene-reentry", "standing", 0d);
            var frame = Frame(tracker, 40, "scene-reentry", "standing");
            Require(first.LockCurrentWorldAnker(frame) && first.AdjustRotation(Vector3.up, 2.3f),
                "Scene reentry fixture has an applied, locked alignment with saved trim");
            Require(CoordinateCalibrationRuntimeAlignment.TryGet(out var before), "Fixture publishes consumer alignment");
            var files = Directory.GetFiles(root, "*", SearchOption.AllDirectories)
                .ToDictionary(path => path, File.ReadAllBytes);

            var reentered = EnterScene();
            Require(CoordinateCalibrationRuntimeAlignment.TryGet(out var after),
                "Entering Coordinate scene again must not clear alignment used by other scenes");
            Require(reentered.IsApplied && PoseNear(after.WorldFromSteamVr, before.WorldFromSteamVr) &&
                    PoseNear(after.WorldMarker, marker) && after.RotationTrimDegrees == new Vector3(0f, 2.3f, 0f),
                "Scene reentry retains the applied transform, marker and rotation trim");
            var afterFiles = Directory.GetFiles(root, "*", SearchOption.AllDirectories);
            Require(afterFiles.Length == files.Count && afterFiles.All(path =>
                    files.TryGetValue(path, out var bytes) && bytes.SequenceEqual(File.ReadAllBytes(path))),
                "Entering Coordinate scene creates or overwrites no calibration or selection files");
            Require(reentered.HasWorldAnkerLock && reentered.AdjustRotation(Vector3.right, 0.5f) &&
                    Vector3.Distance(Compose(reentered.WorldFromSteamVr.Value, tracker).position,
                        Compose(marker, x).position) < 0.0001f,
                "Trim after reentry preserves the original fixed WorldAnker anchor");

            CoordinateCalibrationRuntimeAlignment.Invalidate("fixture tracking origin changed");
            reentered.Update(null, frame, 5d);
            Require(!reentered.IsApplied && !CoordinateCalibrationRuntimeAlignment.TryGet(out _),
                "A same-stream update cannot resurrect an alignment invalidated by the continuity monitor");
            var fresh = EnterScene();
            Require(!fresh.IsApplied && !CoordinateCalibrationRuntimeAlignment.TryGet(out _) && fresh.HasRotationTrim,
                "After invalidation scene entry loads saved inputs without reusing stale Quest alignment");
        }
        finally
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("scene reentry fixture complete");
            Directory.Delete(root, true);
        }
    }
}
