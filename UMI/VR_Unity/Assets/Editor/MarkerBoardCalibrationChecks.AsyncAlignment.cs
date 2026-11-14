using PassthroughCameraSamples.CoordinateCalibration;
using System;
using System.IO;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckAsyncAlignmentSafety()
    {
        foreach (var fault in new[] { "frozen-camera", "frozen-tracker", "stale", "wrong-role", "movement" })
            CheckAsyncAlignment(4, 0, false, fault);
    }

    private static void CheckAsyncAlignment(int cameraEveryTicks, int detectionDelayTicks, bool reapply, string fault = null)
    {
        var root = Path.Combine(Output, "async-alignment-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var x = new Pose(new Vector3(0.06f, -0.025f, 0.08f), Quaternion.Euler(8f, 13f, -4f));
            var y = new Pose(new Vector3(0.6f, 0.12f, -0.4f), Quaternion.Euler(-3f, 33f, 2f));
            var marker = new Pose(new Vector3(0.2f, 1.1f, 0.8f), Quaternion.Euler(4f, 15f, -6f));
            var tracker = Compose(Compose(Inverse(y), marker), x);
            MarkerBoardCalibrationStore.SaveMount(root, new MarkerBoardCalibrationResult
            {
                MarkerFromWorldAnker = x, QuestFromSteamVr = y,
                PositionRmsMeters = 0.001f, RotationRmsDegrees = 0.1f, ExcitationRatio = 0.2d
            }, TestSerial, "async", "standing",
                new[] { new MarkerBoardCalibrationPosePair(marker, tracker, 1, 1, "fixture") });
            var alignment = new CoordinateCalibrationAlignment();
            alignment.LoadLatest(root, root);
            if (reapply)
            {
                FeedRegistration(alignment, marker, tracker, "async", "standing", 0d);
                Require(alignment.IsApplied, "Reapply timing fixture first registers a real fixed marker");
                alignment.ClearAlignment();
            }
            const double step = 1d / 72d;
            const double start = 10d;
            for (var i = 0; i < (fault == null ? 200 : 650) && !alignment.IsApplied; i++)
            {
                var now = start + i * step;
                var cameraTick = i / cameraEveryTicks * cameraEveryTicks;
                if (fault == "frozen-camera") cameraTick = 0;
                var currentMarker = marker;
                if (fault == "movement") currentMarker.position += Vector3.right * cameraTick * 0.02f;
                var observed = Observation(currentMarker, Pose.identity, cameraTick / cameraEveryTicks + 100,
                    start + (cameraTick - detectionDelayTicks) * step - (fault == "stale" ? 1d : 0d));
                var currentTracker = fault == "movement" ? Compose(Compose(Inverse(y), currentMarker), x) : tracker;
                var frame = Frame(currentTracker, fault == "frozen-tracker" ? 1000 : i + 1000,
                    "async", "standing", TestSerial, fault == "wrong-role" ? "RightHand" : "WorldAnker");
                if (i == 0)
                {
                    if (reapply) alignment.ReapplyFromMarker(observed, now);
                    else alignment.RegisterAndApply(observed, frame, now);
                }
                else alignment.Update(observed, reapply ? null : frame, now);
            }
            if (fault != null)
            {
                Require(!alignment.IsApplied && !alignment.IsBusy && !alignment.HasFixedMarker &&
                    alignment.Status.Contains("timed out"), "Unsafe input never applies and times out: " + fault);
                return;
            }
            var label = $"cameraEvery={cameraEveryTicks}, delayTicks={detectionDelayTicks}, reapply={reapply}";
            var sourceAnchor = reapply ? Compose(tracker, Inverse(x)).position : tracker.position;
            var worldAnchor = reapply ? marker.position : Compose(marker, x).position;
            Require(alignment.IsApplied && alignment.WorldFromSteamVr.HasValue &&
                AlignmentIsLevelAtAnchor(alignment.WorldFromSteamVr.Value, y,
                    sourceAnchor, worldAnchor),
                $"72Hz alignment completes with {label}; actual={alignment.Status}; samples={Get<System.Collections.Generic.List<Pose>>(alignment, "m_markers").Count}");
            Require(MarkerBoardCalibrationStore.LoadLatestMount(root, out var mount, out _) &&
                MarkerBoardCalibrationStore.TryLoadFixedMarker(root, mount, out _, out _),
                "Successful asynchronous alignment has a saved fixed marker");
        }
        finally { Directory.Delete(root, true); }
    }
}
