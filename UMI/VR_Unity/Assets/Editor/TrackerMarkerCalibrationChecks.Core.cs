using System;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Serialization;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.ArucoDetection;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using UnityEngine;
using Object = UnityEngine.Object;

public static partial class TrackerMarkerCalibrationChecks
{
    private const string TestSerial = "TRACKER-WORLD-ANKER";

    private static partial void CheckCalibrationSession()
    {
        var x = new Pose(new Vector3(0.07f, -0.035f, 0.09f), Quaternion.Euler(17f, -23f, 12f));
        var y = new Pose(new Vector3(1.1f, 0.24f, -0.8f), Quaternion.Euler(-5f, 38f, 7f));
        var session = new TrackerMarkerCalibrationSession();
        session.Select(TestSerial);
        long cameraSequence = 0;
        long trackerSequence = 0;
        var now = 0d;
        for (var poseIndex = 0; poseIndex < 16; poseIndex++)
        {
            var marker = DiversePose(poseIndex);
            var camera = new Pose(marker.position + new Vector3(0.18f, 0.03f, -0.22f),
                Quaternion.Euler(poseIndex * 3f, -poseIndex * 2f, poseIndex));
            var worldAnker = Compose(Compose(Inverse(y), marker), x);
            CaptureSessionPose(session, marker, camera, worldAnker, ref now, ref cameraSequence, ref trackerSequence);
        }
        Require(session.SampleCount == 16 && !session.Capturing, "Each button press immediately captures one pose");
        Require(session.Solve(), "Tracker-marker AX=YB solve succeeds: " + session.Message);
        Require(PoseNear(session.Result.MarkerFromWorldAnker, x, 0.0001f, 0.05f), "Known X=T_M_W is recovered");
        Require(PoseNear(session.Result.QuestFromSteamVr, y, 0.0001f, 0.05f), "Known Y=T_Q_L is recovered independently");

        var markerPose = DiversePose(2);
        var trackerPose = Compose(Compose(Inverse(y), markerPose), x);
        var stale = new TrackerMarkerCalibrationSession();
        stale.Select(TestSerial);
        stale.Observe(Frame(trackerPose, 1), Observation(markerPose, Pose.identity, 1, 9d), 10d);
        stale.BeginCapture(10d);
        Require(stale.SampleCount == 0 && !stale.Capturing && stale.Message.Contains("stale"),
            "Stale observation fails immediately");

        var delayed = new TrackerMarkerCalibrationSession();
        delayed.Select(TestSerial);
        delayed.Observe(Frame(trackerPose, 1), null, 0.1d);
        var movedTracker = new Pose(trackerPose.position + Vector3.right * 0.04f, trackerPose.rotation);
        delayed.Observe(Frame(movedTracker, 2), null, 0.2d);
        delayed.Observe(Frame(movedTracker, 3), Observation(markerPose,
            new Pose(Vector3.up, Quaternion.Euler(20f, 0f, 0f)), 1, 0.15d), 0.3d);
        delayed.BeginCapture(0.3d);
        Require(delayed.SampleCount == 1 && !delayed.Capturing &&
            PoseNear(delayed.Samples[0].WorldAnker,
                new Pose(trackerPose.position + Vector3.right * 0.02f, trackerPose.rotation), 0.0001f, 0.05f),
            "Moving tracker is interpolated at image local receive time without waiting for stillness");
        delayed.BeginCapture(0.3d);
        Require(delayed.SampleCount == 1 && delayed.Message.Contains("already captured"),
            "Repeated button press cannot capture the same camera observation");

        delayed.Observe(null, Observation(markerPose, Pose.identity, 2, 0.31d), 0.31d);
        delayed.BeginCapture(0.31d);
        Require(delayed.SampleCount == 1 && delayed.Message.Contains("WorldAnker"), "Tracker loss fails immediately");
        delayed.Observe(Frame(trackerPose, 4, "stream", "standing", "OTHER", "WorldAnker"),
            Observation(markerPose, Pose.identity, 2, 0.32d), 0.32d);
        delayed.BeginCapture(0.32d);
        Require(delayed.SampleCount == 1 && delayed.Message.Contains("WorldAnker"), "Other serial cannot substitute");

        delayed.Observe(Frame(trackerPose, 5, "new-stream"), Observation(markerPose, Pose.identity, 3, 0.32d), 0.4d);
        delayed.BeginCapture(0.4d);
        Require(delayed.SampleCount == 0 && delayed.Message.Contains("history"),
            "Stream change resets samples and rejects images predating new tracker history");

        var gap = new TrackerMarkerCalibrationSession();
        gap.Select(TestSerial);
        gap.Observe(Frame(trackerPose, 1), null, 0d);
        gap.Observe(Frame(movedTracker, 2), Observation(markerPose, Pose.identity, 1, 0.1d), 0.3d);
        gap.BeginCapture(0.3d);
        Require(gap.SampleCount == 0 && gap.Message.Contains("history"), "History gap still rejects capture");

        var similar = new TrackerMarkerCalibrationSession();
        similar.Select(TestSerial);
        now = 0d; cameraSequence = 0; trackerSequence = 0;
        for (var i = 0; i < 41; i++)
            CaptureSessionPose(similar, markerPose, Pose.identity, trackerPose,
                ref now, ref cameraSequence, ref trackerSequence);
        Require(similar.SampleCount == 41, "Fresh observations accept repeated poses without 12 quota or 40 cap");
        Require(!similar.Solve(), "Solve still rejects unobservable identical poses");
    }

    private static partial void CheckCameraContract()
    {
        var selectLargest = typeof(TrackerMarkerCamera).GetMethod("SelectLargestResolution",
            BindingFlags.Static | BindingFlags.NonPublic);
        var selected = (Vector2Int)selectLargest.Invoke(null, new object[]
        {
            new[]
            {
                new Vector2Int(1280, 960), Vector2Int.zero, new Vector2Int(1920, 1080),
                new Vector2Int(-1, 4096), new Vector2Int(2048, 1536), new Vector2Int(1600, 1200)
            }
        });
        Require(selected == new Vector2Int(2048, 1536),
            "Maximum camera resolution is selected by pixel count from unordered supported sizes while unavailable sizes are ignored");
        Require((Vector2Int)selectLargest.Invoke(null, new object[] { Array.Empty<Vector2Int>() }) == Vector2Int.zero,
            "No supported camera resolution remains explicitly unavailable");

        var compose = typeof(TrackerMarkerCamera).GetMethod("Compose", BindingFlags.Static | BindingFlags.NonPublic);
        var worldCamera = new Pose(new Vector3(0.4f, 1.3f, -0.2f), Quaternion.Euler(10f, 35f, -6f));
        var cameraMarker = new Pose(new Vector3(0.1f, -0.04f, 0.7f), Quaternion.Euler(-12f, 7f, 16f));
        var actual = (Pose)compose.Invoke(null, new object[] { worldCamera, cameraMarker });
        Require(PoseNear(actual, Compose(worldCamera, cameraMarker)),
            "Camera-local marker composes with the capture-time world camera pose");
        var moved = typeof(TrackerMarkerCamera).GetMethod("CameraMoved", BindingFlags.Static | BindingFlags.NonPublic);
        Require(!(bool)moved.Invoke(null, new object[]
            { worldCamera, new Pose(worldCamera.position + Vector3.right * 0.005f, worldCamera.rotation) }),
            "Camera motion guard accepts motion below the 6 mm / 1 degree bound");
        Require((bool)moved.Invoke(null, new object[]
            { worldCamera, new Pose(worldCamera.position + Vector3.right * 0.007f, worldCamera.rotation) }) &&
            (bool)moved.Invoke(null, new object[]
            { worldCamera, new Pose(worldCamera.position, worldCamera.rotation * Quaternion.Euler(0f, 1.1f, 0f)) }),
            "Camera motion guard rejects image-capture to detection-completion motion above either bound");

#pragma warning disable SYSLIB0050
        var camera = (TrackerMarkerCamera)FormatterServices.GetUninitializedObject(typeof(TrackerMarkerCamera));
#pragma warning restore SYSLIB0050
        Set(camera, "m_latest", Observation(actual, worldCamera, 7, 20d));
        Set(camera, "m_hasLatest", true);
        Require(camera.TryGetLatest(20.49d, out var fresh) && fresh.Sequence == 7,
            "Synthetic adapter state returns a capture inside the 0.5 s freshness bound");
        Require(!camera.TryGetLatest(20.51d, out _), "Synthetic adapter state rejects a stale marker result");
        camera.Invalidate();
        Require(!camera.TryGetLatest(20.1d, out _), "Invalidate epoch clears a previously queued/latest result");

        CheckCameraCompletionGap(worldCamera, cameraMarker);

        var owner = new GameObject("TrackerMarkerCameraDisposeFixture");
        TrackerMarkerCamera disposable = null;
        try
        {
            disposable = new TrackerMarkerCamera(owner.transform);
            disposable.Dispose();
            disposable.Dispose();
            disposable.Update();
            Require(!disposable.TryGetLatest(Time.realtimeSinceStartupAsDouble, out _),
                "Dispose is idempotent and cannot publish a later worker result");
        }
        finally
        {
            disposable?.Dispose();
            Object.DestroyImmediate(owner);
        }
        Report.AppendLine("PASS Camera marker-loss behavior is exercised through invalid/no-observation session and alignment fixtures");
    }

    private static partial void CheckHandInputContract()
    {
        var rigObject = new GameObject("TrackerMarkerHandInputRig");
        TrackerMarkerHandInput input = null;
        try
        {
            var rig = rigObject.AddComponent<OVRCameraRig>();
            rig.EnsureGameObjectIntegrity();
            input = new TrackerMarkerHandInput(rig.centerEyeAnchor);
            var released = ValidHandState(false);
            var pinched = ValidHandState(true);

            Invoke(input, "ApplyState", 0, true, released);
            Require(input.Left != null && !input.LeftPressed,
                "Tracked high-confidence hand exposes its aim ray without synthesizing a press");
            Invoke(input, "ApplyState", 0, true, pinched);
            Require(input.LeftPressed, "Index pinch emits one press after a tracked release");
            Invoke(input, "ApplyState", 0, true, pinched);
            Require(!input.LeftPressed, "Held index pinch is debounced instead of repeating");
            Invoke(input, "ApplyState", 0, true, released);
            Require(!input.LeftPressed, "Index release rearms without emitting a press");
            Invoke(input, "ApplyState", 0, true, pinched);
            Require(input.LeftPressed, "A second release-to-pinch edge emits a second press");

            Invoke(input, "ApplyState", 0, false, pinched);
            Require(input.Left == null && !input.LeftPressed, "Tracking loss rejects the hand and clears a pending press");
            Invoke(input, "ApplyState", 0, true, pinched);
            Require(input.Left != null && !input.LeftPressed,
                "Reacquiring a hand already pinched is rejected until a fresh release");
            Invoke(input, "ApplyState", 0, true, released);
            Invoke(input, "ApplyState", 0, true, pinched);
            Require(input.LeftPressed, "Reacquired hand accepts pinch only after a fresh release edge");

            var systemGesture = pinched;
            systemGesture.Status |= OVRPlugin.HandStatus.SystemGestureInProgress;
            Invoke(input, "ApplyState", 0, true, systemGesture);
            Require(input.Left == null && !input.LeftPressed, "System gesture suppresses hand aim and pinch input");
        }
        finally
        {
            input?.Dispose();
            Object.DestroyImmediate(rigObject);
        }
    }

    private static OVRPlugin.HandState ValidHandState(bool pinched) => new OVRPlugin.HandState
    {
        Status = OVRPlugin.HandStatus.HandTracked | OVRPlugin.HandStatus.InputStateValid,
        HandConfidence = OVRPlugin.TrackingConfidence.High,
        PointerPose = OVRPlugin.Posef.identity,
        Pinches = pinched ? OVRPlugin.HandFingerPinch.Index : (OVRPlugin.HandFingerPinch)0
    };

    private static void CheckCameraCompletionGap(Pose worldCamera, Pose cameraMarker)
    {
        var cameraType = typeof(TrackerMarkerCamera);
        var inputType = cameraType.GetNestedType("DetectionInput", BindingFlags.NonPublic);
        var resultType = cameraType.GetNestedType("DetectionResult", BindingFlags.NonPublic);
        var workerType = typeof(ArucoDetectionWorker<,>).MakeGenericType(inputType, resultType);
        var delegateType = typeof(Func<,>).MakeGenericType(inputType, resultType);
        var detect = Delegate.CreateDelegate(delegateType,
            cameraType.GetMethod("Detect", BindingFlags.Static | BindingFlags.NonPublic));
        var worker = Activator.CreateInstance(workerType, detect);
        var result = Activator.CreateInstance(resultType, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic,
            null, new object[] { 4L, 12L, 30d, "gap-fixture", worldCamera, true, cameraMarker }, null);
        var completedType = typeof(ArucoDetectionCompleted<>).MakeGenericType(resultType);
        var completed = Activator.CreateInstance(completedType,
            BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic, null,
            new[] { (object)ArucoDetectionJobKind.Normal, result, null }, null);
        var queue = workerType.GetField("m_completed", BindingFlags.Instance | BindingFlags.NonPublic).GetValue(worker);
        queue.GetType().GetMethod("Enqueue").Invoke(queue, new[] { completed });

#pragma warning disable SYSLIB0050
        var camera = (TrackerMarkerCamera)FormatterServices.GetUninitializedObject(cameraType);
#pragma warning restore SYSLIB0050
        Set(camera, "m_worker", worker);
        Set(camera, "m_epoch", 4L);
        Set(camera, "m_hasInFlightCapture", true);
        Set(camera, "m_inFlightEpoch", 4L);
        Set(camera, "m_inFlightSequence", 12L);
        Set(camera, "m_inFlightCamera", worldCamera);
        Set(camera, "m_inFlightLastCameraSampleAt", Time.realtimeSinceStartupAsDouble - 0.21d);
        Set(camera, "m_hasLatest", true);
        Set(camera, "m_latest", Observation(Pose.identity, Pose.identity, 11, Time.realtimeSinceStartupAsDouble));
        Invoke(camera, "TrackInFlightCameraMotion");
        Require(Get<bool>(camera, "m_inFlightCameraSamplingGap"),
            "Synthetic in-flight camera fixture detects a greater-than-0.2 s Unity sampling gap at the same pose");
        Invoke(camera, "ApplyCompletedDetections");
        Require(!camera.TryGetLatest(Time.realtimeSinceStartupAsDouble, out _) &&
            camera.Status == "Tracker marker camera sampling gap before detection completed",
            "Matching delayed completion follows the production rejection path and clears the prior latest result");
        Set(camera, "m_inFlightCameraSamplingGap", false);
        Set(camera, "m_hasInFlightCapture", true);
        Set(camera, "m_inFlightCameraMoved", true);
        queue.GetType().GetMethod("Enqueue").Invoke(queue, new[] { completed });
        Invoke(camera, "ApplyCompletedDetections");
        Require(!camera.TryGetLatest(30.1d, out _), "Default camera still rejects motion for Calibration2");
        Set(camera, "m_allowMotionDuringDetection", true);
        Set(camera, "m_hasInFlightCapture", true);
        queue.GetType().GetMethod("Enqueue").Invoke(queue, new[] { completed });
        Invoke(camera, "ApplyCompletedDetections");
        Require(camera.TryGetLatest(30.1d, out var moving) &&
            PoseNear(moving.WorldMarker, Compose(worldCamera, cameraMarker)),
            "Immediate scene accepts camera motion using the original image camera pose");
        Set(camera, "m_hasInFlightCapture", true);
        Set(camera, "m_inFlightCameraSamplingGap", true);
        queue.GetType().GetMethod("Enqueue").Invoke(queue, new[] { completed });
        Invoke(camera, "ApplyCompletedDetections");
        Require(!camera.TryGetLatest(30.1d, out _), "Immediate camera keeps the sampling-gap safety guard");
        camera.Dispose();
    }

    private static partial void CheckPersistence()
    {
        var root = Path.Combine(Output, "fixture-store-" + Guid.NewGuid().ToString("N"));
        var legacyRoot = Path.Combine(Output, "fixture-legacy-mount-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var x = new Pose(new Vector3(0.06f, -0.02f, 0.08f), Quaternion.Euler(9f, 21f, -7f));
            var y = new Pose(new Vector3(1f, 0.2f, -0.4f), Quaternion.Euler(2f, 33f, 1f));
            var result = new TrackerMarkerCalibrationResult
            {
                MarkerFromWorldAnker = x,
                QuestFromSteamVr = y,
                PositionRmsMeters = 0.001f,
                RotationRmsDegrees = 0.1f,
                MaxPositionErrorMeters = 0.002f,
                MaxRotationErrorDegrees = 0.2f,
                ExcitationRatio = 0.3d
            };
            var samples = new[] { new TrackerMarkerPosePair(Pose.identity, Pose.identity, 1, 2, "fixture") };
            var mountPath = TrackerMarkerCalibrationStore.SaveMount(root, result, TestSerial, "stream-a", "standing", samples);
            var mountBytes = File.ReadAllBytes(mountPath);
            Require(TrackerMarkerCalibrationStore.LoadLatestMount(root, out var mount, out var mountStatus) &&
                mountStatus.Contains("LOADED") && PoseNear(mount.MarkerFromWorldAnker, x), "Mount X save/load roundtrip");

            var legacyDir = Path.Combine(legacyRoot, "latest");
            Directory.CreateDirectory(legacyDir);
            var legacyData = JObject.Parse(File.ReadAllText(mountPath));
            legacyData["marker_size_m"] = 0.10f;
            var legacyPath = Path.Combine(legacyDir, "calibration.json");
            File.WriteAllText(legacyPath, legacyData.ToString());
            var legacyBytes = File.ReadAllBytes(legacyPath);
            Require(TrackerMarkerCalibrationStore.LoadLatestMount(legacyRoot, out var legacyMount,
                        out var legacyStatus) && legacyStatus.Contains("LOADED") &&
                    PoseNear(legacyMount.MarkerFromWorldAnker, x) &&
                    File.ReadAllBytes(legacyPath).SequenceEqual(legacyBytes),
                "Existing 100 mm mount X loads unchanged after detection switches to 80 mm");
            var k = new Pose(new Vector3(-0.5f, 1.1f, 0.9f), Quaternion.Euler(-4f, 18f, 3f));
            var fixedPath = TrackerMarkerCalibrationStore.SaveFixedMarker(root, mount, k, "stream-a", "standing");
            Require(File.ReadAllBytes(mountPath).SequenceEqual(mountBytes), "Saving K does not modify the X calibration file");
            Require(TrackerMarkerCalibrationStore.TryLoadFixedMarker(root, mount, out var fixedMarker, out _) &&
                PoseNear(fixedMarker.SteamVrFromMarker, k), "Fixed-marker K save/load roundtrip");
            var mismatchedMount = new TrackerMarkerMountRecord
            {
                MountId = "different", TrackerSerial = mount.TrackerSerial, MarkerFromWorldAnker = mount.MarkerFromWorldAnker
            };
            Require(!TrackerMarkerCalibrationStore.TryLoadFixedMarker(root, mismatchedMount, out _, out _),
                "K cannot load against a different X mount ID");

            var corruptRoot = Path.Combine(Output, "fixture-corrupt-" + Guid.NewGuid().ToString("N"));
            Directory.CreateDirectory(Path.Combine(corruptRoot, "latest"));
            File.WriteAllText(Path.Combine(corruptRoot, "latest", "calibration.json"), "{not-json");
            Require(!TrackerMarkerCalibrationStore.LoadLatestMount(corruptRoot, out _, out var corruptStatus) &&
                corruptStatus.Contains("invalid"), "Corrupt mount JSON remains NOT APPLIED");
            Directory.Delete(corruptRoot, true);

            var mismatchRoot = Path.Combine(Output, "fixture-mismatch-" + Guid.NewGuid().ToString("N"));
            var mismatchDir = Path.Combine(mismatchRoot, "latest");
            Directory.CreateDirectory(mismatchDir);
            var data = JObject.Parse(File.ReadAllText(mountPath));
            data["marker_id"] = 1;
            File.WriteAllText(Path.Combine(mismatchDir, "calibration.json"), data.ToString());
            Require(!TrackerMarkerCalibrationStore.LoadLatestMount(mismatchRoot, out _, out var mismatchStatus) &&
                mismatchStatus.Contains("invalid"), "Marker configuration mismatch remains NOT APPLIED");
            Directory.Delete(mismatchRoot, true);
            Require(File.Exists(fixedPath), "X and K use distinct non-destructive JSON files");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
            if (Directory.Exists(legacyRoot)) Directory.Delete(legacyRoot, true);
        }
    }

    private static partial void CheckAlignment()
    {
        var stable = typeof(TrackerMarkerAlignment).GetMethod("Stable", BindingFlags.Static | BindingFlags.NonPublic);
        Require(stable != null &&
                (bool)stable.Invoke(null, new object[] { Pose.identity,
                    new Pose(new Vector3(0.0099f, 0f, 0f), Quaternion.Euler(2.9f, 0f, 0f)) }) &&
                !(bool)stable.Invoke(null, new object[] { Pose.identity,
                    new Pose(new Vector3(0.0101f, 0f, 0f), Quaternion.identity) }) &&
                !(bool)stable.Invoke(null, new object[] { Pose.identity,
                    new Pose(Vector3.zero, Quaternion.Euler(3.1f, 0f, 0f)) }),
            "Coordinate Calibration accepts 10 mm / 3 deg jitter and rejects larger movement");
        Require(typeof(TrackerMarkerAlignment).GetMethod("CaptureRegistrationSample") != null &&
                typeof(TrackerMarkerAlignment).GetMethod("RegisterAndApply", Type.EmptyTypes) != null,
            "Coordinate Calibration separates one-click sample capture from register and apply");
        Require(typeof(TrackerMarkerAlignment).GetMethod("AdjustRotation") != null &&
                typeof(TrackerMarkerAlignment).GetMethod("ResetRotationAdjustment") != null &&
                typeof(TrackerMarkerAlignment).GetProperty("RotationAdjustmentDegrees") != null,
            "Coordinate Calibration exposes a separate runtime rotation-trim overlay");
        var root = Path.Combine(Output, "fixture-alignment-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var x = new Pose(new Vector3(0.08f, -0.04f, 0.05f), Quaternion.Euler(8f, -17f, 12f));
            var savedY = new Pose(new Vector3(0.7f, 0.1f, -1.2f), Quaternion.Euler(2f, 25f, -1f));
            var result = new TrackerMarkerCalibrationResult
            {
                MarkerFromWorldAnker = x, QuestFromSteamVr = savedY, PositionRmsMeters = 0.001f,
                RotationRmsDegrees = 0.1f, MaxPositionErrorMeters = 0.002f,
                MaxRotationErrorDegrees = 0.2f, ExcitationRatio = 0.25d
            };
            TrackerMarkerCalibrationStore.SaveMount(root, result, TestSerial, "mount-stream", "standing",
                new[] { new TrackerMarkerPosePair(Pose.identity, Pose.identity, 1, 1, "fixture") });
            var alignment = new TrackerMarkerAlignment();
            alignment.LoadLatest(root);
            Require(alignment.HasMount && !alignment.IsApplied && !alignment.HasFixedMarker,
                "Alignment loads X without blindly applying saved Quest Y");

            var expectedY = new Pose(new Vector3(1.4f, -0.1f, 0.6f), Quaternion.Euler(-3f, 41f, 4f));
            var markerA = new Pose(new Vector3(0.2f, 1.0f, 1.1f), Quaternion.Euler(6f, -11f, 2f));
            var trackerB = Compose(Compose(Inverse(expectedY), markerA), x);
            FeedRegistration(alignment, markerA, trackerB, "live-a", "standing", 0d);
            var registeredY = alignment.WorldFromSteamVr.Value;
            Require(Vector3.Angle(registeredY.rotation * Vector3.up, Vector3.up) < 0.05f,
                "Initial registration aligns SteamVR up with Quest gravity");
            Require(Vector3.Distance(registeredY.position + registeredY.rotation * trackerB.position,
                    Compose(markerA, x).position) < 0.0001f,
                "Initial registration preserves the WorldAnker anchor position");
            Require(Vector3.Angle(Vector3.ProjectOnPlane(registeredY.rotation * Vector3.forward, Vector3.up),
                    Vector3.ProjectOnPlane(expectedY.rotation * Vector3.forward, Vector3.up)) < 0.05f,
                "Initial registration preserves the unconstrained yaw heading");
            Require(alignment.HasFixedMarker, "Initial registration saves K=B*inverse(X)");
            Require(TrackerMarkerCalibrationStore.LoadLatestMount(root, out var mount, out _),
                "Registered mount remains loadable");
            Require(TrackerMarkerCalibrationStore.TryLoadFixedMarker(root, mount, out var fixedMarker, out _) &&
                PoseNear(fixedMarker.SteamVrFromMarker, Compose(trackerB, Inverse(x))),
                "Saved fixed marker equals K=B*inverse(X)");

            var robustAlignment = new TrackerMarkerAlignment();
            robustAlignment.LoadLatest(root);
            for (var index = 0; index < 5; index++)
            {
                var now = 1d + index / 10d;
                Require(robustAlignment.CaptureRegistrationSample(
                        Observation(markerA, Pose.identity, 100 + index, now),
                        Frame(trackerB, 100 + index, "live-a", "standing"), now),
                    "Manual registration keeps each valid inlier sample");
            }
            var outlierMarker = new Pose(markerA.position + new Vector3(0.25f, -0.18f, 0.2f),
                Quaternion.Euler(25f, -20f, 18f) * markerA.rotation);
            Require(robustAlignment.CaptureRegistrationSample(
                    Observation(outlierMarker, Pose.identity, 105, 1.5d),
                    Frame(trackerB, 105, "live-a", "standing"), 1.5d) &&
                    robustAlignment.RegistrationSampleCount == 6,
                "Manual registration stores a fresh outlier for filtering at Register + apply");
            Require(robustAlignment.RegisterAndApply() &&
                    Vector3.Distance(robustAlignment.WorldFromSteamVr.Value.position, registeredY.position) < 0.0001f &&
                    Quaternion.Angle(robustAlignment.WorldFromSteamVr.Value.rotation, registeredY.rotation) < 0.005f &&
                    robustAlignment.Status.Contains("1 outlier excluded"),
                "Register + apply excludes only the transform candidate far from the median");

            var mountJson = File.ReadAllText(mount.FilePath);
            var fixedJson = File.ReadAllText(fixedMarker.FilePath);
            var untrimmed = alignment.WorldFromSteamVr.Value;
            var questAnchor = Compose(markerA, x).position;
            Require(alignment.AdjustRotation(Vector3.right, 0.1f),
                "Rotation trim applies immediately after registration");
            var trimmed = alignment.WorldFromSteamVr.Value;
            var relativeRotation = trimmed.rotation * Quaternion.Inverse(untrimmed.rotation);
            var rotationDelta = Mathf.Abs(Mathf.DeltaAngle(0f, relativeRotation.eulerAngles.x));
            var anchorError = Vector3.Distance(trimmed.position + trimmed.rotation * trackerB.position, questAnchor);
            Require(anchorError < 0.0001f,
                $"Rotation trim preserves the registered WorldAnker anchor; error={anchorError:F8} m");
            Require(Mathf.Abs(rotationDelta - 0.1f) < 0.005f,
                $"Rotation trim changes the requested world-axis angle; actual={rotationDelta:F6} deg");
            Require(File.Exists(Path.Combine(root, TrackerMarkerCalibrationStore.RotationTrimFileName)) &&
                    File.ReadAllText(mount.FilePath) == mountJson && File.ReadAllText(fixedMarker.FilePath) == fixedJson,
                "Rotation trim writes only its separate JSON and preserves existing calibration JSON files");
            var trimReloaded = new TrackerMarkerAlignment();
            trimReloaded.LoadLatest(root);
            Require(trimReloaded.HasRotationTrim &&
                    Vector3.Distance(trimReloaded.RotationAdjustmentDegrees, new Vector3(0.1f, 0f, 0f)) < 0.0001f,
                "Coordinate Calibration entry distinguishes and reloads a saved rotation trim");
            Require(trimReloaded.AdjustRotation(Vector3.up, -0.1f) &&
                    trimReloaded.AdjustRotation(Vector3.forward, 0.1f) &&
                    Vector3.Distance(trimReloaded.RotationAdjustmentDegrees,
                        new Vector3(0.1f, -0.1f, 0.1f)) < 0.0001f,
                "Rotation trim independently adjusts Quest-world X, Y, and Z axes");
            Require(alignment.ResetRotationAdjustment() && alignment.RotationAdjustmentDegrees == Vector3.zero &&
                    Quaternion.Angle(alignment.WorldFromSteamVr.Value.rotation, untrimmed.rotation) < 0.005f &&
                    File.ReadAllText(mount.FilePath) == mountJson && File.ReadAllText(fixedMarker.FilePath) == fixedJson,
                "Rotation trim reset restores the computed rotation without changing X or K JSON");

            alignment.ClearAlignment();
            var movedQuestMarker = Compose(new Pose(new Vector3(0.3f, 0.05f, -0.2f), Quaternion.Euler(0f, 12f, 0f)), markerA);
            FeedMarkerOnly(alignment, movedQuestMarker, 3d);
            var markerOnlyExpected = Compose(movedQuestMarker, Inverse(fixedMarker.SteamVrFromMarker));
            Require(alignment.IsApplied && AlignmentIsLevelAtAnchor(alignment.WorldFromSteamVr.Value,
                    markerOnlyExpected, fixedMarker.SteamVrFromMarker.position, movedQuestMarker.position),
                "Marker-only reapply removes global pitch/roll while preserving the marker anchor and yaw");
            alignment.Update(null, FrameWithTrackers(500, "live-a", "standing", null), 4d);
            Require(alignment.IsApplied, "Marker loss after apply preserves Y instead of falsely changing applied state");
            alignment.Update(null, FrameWithTrackers(501, "live-a", "standing", null,
                ("OTHER", "WorldAnker", Pose.identity, true)), 4.1d);
            Require(alignment.IsApplied, "Missing saved WorldAnker after apply preserves Y; visualization can hide missing trackers individually");

            alignment.ObserveFrame(FrameWithTrackers(1, "live-b", "standing", null));
            Require(!alignment.IsApplied && alignment.Status.Contains("confirm"),
                "Stream change invalidates Y and requests explicit fixed-origin confirmation");
            Require(!alignment.ReapplyFromMarker(Observation(movedQuestMarker, Pose.identity, 900, 5d), 5d),
                "Stream-changed K cannot reapply before confirmation");
            Require(alignment.ConfirmFixedOrigin("live-b", "standing"),
                "Explicit confirmation accepts the current unchanged Lighthouse source");
            FeedMarkerOnly(alignment, movedQuestMarker, 5.1d, 1000);
            Require(alignment.IsApplied, "Confirmed stream can use K without WorldAnker");

            alignment.InvalidateQuestOrigin();
            Require(!alignment.IsApplied && alignment.Status.Contains("recentered"),
                "Quest recenter invalidates only the in-memory Y");
            FeedMarkerOnly(alignment, movedQuestMarker, 7d, 1200);
            Require(alignment.IsApplied && alignment.HasMount && alignment.HasFixedMarker,
                "Same Lighthouse source marker reapply remains permitted after Quest recenter");

            var noSubstitute = new TrackerMarkerAlignment();
            noSubstitute.LoadLatest(root);
            var wrongFrame = FrameWithTrackers(1, "live-a", "standing", null,
                ("OTHER", "WorldAnker", trackerB, true));
            noSubstitute.CaptureRegistrationSample(Observation(markerA, Pose.identity, 1, 0d), wrongFrame, 0d);
            Require(!noSubstitute.IsApplied && noSubstitute.RegistrationSampleCount == 0 &&
                    noSubstitute.Status.Contains("serial-pinned"),
                "Another WorldAnker serial cannot register or apply the saved mount");

            var startup = new TrackerMarkerAlignment();
            startup.LoadLatest(root);
            startup.ObserveFrame(FrameWithTrackers(1, "live-a", "standing", null));
            FeedMarkerOnly(startup, movedQuestMarker, 10d, 1500);
            Require(startup.IsApplied, "Startup with the registered same stream/origin permits marker-only reanchor without WorldAnker");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static void CaptureSessionPose(TrackerMarkerCalibrationSession session, Pose marker, Pose camera,
        Pose tracker, ref double now, ref long cameraSequence, ref long trackerSequence)
    {
        now += 1d / 30d;
        session.Observe(Frame(tracker, ++trackerSequence),
            Observation(marker, camera, ++cameraSequence, now), now);
        session.BeginCapture(now);
    }

    private static void FeedRegistration(TrackerMarkerAlignment alignment, Pose marker, Pose tracker,
        string stream, string origin, double start)
    {
        for (var index = 0; index < 3; index++)
        {
            var now = start + index / 10d;
            var observation = Observation(marker, Pose.identity, index + 1, now);
            var frame = Frame(tracker, index + 1, stream, origin);
            Require(alignment.CaptureRegistrationSample(observation, frame, now),
                "Manual capture stores one fresh Marker/WorldAnker pair per button press");
            if (index == 0)
            {
                Require(!alignment.CaptureRegistrationSample(observation, frame, now) &&
                        alignment.RegistrationSampleCount == 1,
                    "Manual capture rejects duplicate marker/tracker frames");
                Require(!alignment.IsApplied && alignment.RegistrationSampleCount == 1,
                    "A manually captured sample waits for explicit Register + apply");
            }
        }
        Require(!alignment.IsApplied && alignment.RegistrationSampleCount == 3,
            "Manual samples remain unapplied until Register + apply is pressed");
        Require(alignment.RegisterAndApply(), "Register + apply uses all manually captured samples");
    }

    private static void FeedMarkerOnly(TrackerMarkerAlignment alignment, Pose marker, double start, long sequenceBase = 700)
    {
        for (var index = 0; index < 29; index++)
        {
            var now = start + index / 30d;
            var observation = Observation(marker, Pose.identity, sequenceBase + index, now);
            if (index == 0) alignment.ReapplyFromMarker(observation, now);
            else alignment.Update(observation, null, now);
        }
    }

    private static bool AlignmentIsLevelAtAnchor(Pose actual, Pose unconstrained, Vector3 sourceAnchor,
        Vector3 worldAnchor)
    {
        var actualForward = Vector3.ProjectOnPlane(actual.rotation * Vector3.forward, Vector3.up);
        var expectedForward = Vector3.ProjectOnPlane(unconstrained.rotation * Vector3.forward, Vector3.up);
        return Vector3.Angle(actual.rotation * Vector3.up, Vector3.up) < 0.05f &&
            Vector3.Distance(actual.position + actual.rotation * sourceAnchor, worldAnchor) < 0.0001f &&
            Vector3.Angle(actualForward, expectedForward) < 0.05f;
    }

    private static TrackerMarkerObservation Observation(Pose marker, Pose camera, long sequence, double receivedAt) =>
        new TrackerMarkerObservation(marker, camera, sequence, receivedAt, "camera-" + sequence);

    private static ViveTrackerStatusFrame Frame(Pose tracker, long sequence, string stream = "stream",
        string origin = "standing", string serial = TestSerial, string role = "WorldAnker") =>
        FrameWithTrackers(sequence, stream, origin, null, (serial, role, tracker, true));

    private static ViveTrackerStatusFrame FrameWithTrackers(long sequence, string stream, string origin, string ignored,
        params (string serial, string role, Pose pose, bool valid)[] entries)
    {
        var trackers = new JObject();
        foreach (var entry in entries)
        {
            var p = entry.pose.position;
            var q = entry.pose.rotation;
            trackers[entry.serial] = new JObject
            {
                ["role"] = entry.role,
                ["connected"] = entry.valid,
                ["pose_valid"] = entry.valid,
                ["tracking_state"] = entry.valid ? "OK" : "LOST",
                ["position_m"] = entry.valid ? new JArray(p.x, p.y, -p.z) : null,
                ["quaternion_xyzw"] = entry.valid ? new JArray(-q.x, -q.y, q.z, q.w) : null
            };
        }
        return ViveTrackerStatusFrame.Parse(new JObject
        {
            ["schema_version"] = 1,
            ["stream_id"] = stream,
            ["sequence"] = sequence,
            ["origin"] = origin,
            ["trackers"] = trackers
        }.ToString());
    }
}
