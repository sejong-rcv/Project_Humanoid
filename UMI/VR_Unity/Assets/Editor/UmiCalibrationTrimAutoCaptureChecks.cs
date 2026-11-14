using PassthroughCameraSamples.CoordinateCalibration;
using System;
using System.IO;
using System.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEditor;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class MarkerBoardCalibrationChecks
{
    private const string AutoTrimOutput = "Temp/UMICalibrationTrimChecks";
    private const float Box265PalmContactEeGapMeters = 0.286208765f;

    [InitializeOnLoadMethod]
    private static void RunRequestedAutoTrimChecks()
    {
        if (File.Exists(AutoTrimOutput + "/run.request"))
            EditorApplication.delayCall += VerifyUmiTrim;
    }

    public static void VerifyUmiTrim()
    {
        if (EditorApplication.isPlayingOrWillChangePlaymode || EditorApplication.isCompiling) return;
        Directory.CreateDirectory(Output);
        Directory.CreateDirectory(AutoTrimOutput);
        File.Delete(AutoTrimOutput + "/run.request");
        Report.Clear();
        s_failures = 0;
        Report.AppendLine(DateTime.UtcNow.ToString("O") + " Unity " + Application.unityVersion);
        Report.AppendLine("SYNTHETIC Editor checks; no physical calibration or Quest validation.");
        Section("UMI Calibration Trim transform and persistence", CheckUmiCalibrationTrim);
        Section("Trim controls and captured auto workflow", CheckUmiCalibrationTrimScene);
        Section("Shared view default behavior", CheckExistingBaselines);
        Section("MarkerBoard scene shared input", CheckCalibrationSceneUi);
        Section("Coordinate scene shared input", CheckAlignmentSceneUi);
        foreach (var path in Directory.GetFiles(Output, "umi_*trim*.png"))
            File.Copy(path, Path.Combine(AutoTrimOutput, Path.GetFileName(path)), true);
        Report.AppendLine(s_failures == 0 ? "PASS ALL" : $"FAIL TOTAL {s_failures}");
        File.WriteAllText(AutoTrimOutput + "/results.txt", Report.ToString());
        Debug.Log(Report.ToString());
    }

    private static void CheckCapturedAutoTrim(UMICalibrationTrimManager manager,
        HmdViveCalibrationView view, Transform head, Scene scene,
        UmiMarkerCalibrationRecord right, UmiMarkerCalibrationRecord left,
        Pose capturedRight, Pose capturedLeft)
    {
        var buttons = Get<Collider[]>(view, "m_buttons");
        var pointer = new GameObject("AutoTrimPointer").transform;
        SceneManager.MoveGameObjectToScene(pointer.gameObject, scene);
        Action<int> actionHandler = action => Invoke(manager, "HandleAction", action);
        view.Clicked += actionHandler;
        var receiver = Get<ViveTrackerStatusReceiver>(manager, "m_receiver");
        Set(manager, "m_receiver", receiver);
        try
        {
            Invoke(view, "PollControllerButtons", false, false, false, true);
            Require(Get<TextMesh[]>(view, "m_labels")[0].text == "Target: LeftUMI",
                "B cycles Target from RightUMI to LeftUMI");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "umi_trim_left_manual");
            Invoke(view, "PollControllerButtons", false, false, false, true);
            Invoke(manager, "UpdateStatus");
            Require(Get<TextMesh[]>(view, "m_labels")[0].text == "Target: Auto" &&
                    Enumerable.Range(1, 6).All(index => !buttons[index].enabled) &&
                    buttons[8].enabled && buttons[9].enabled && !buttons[10].enabled,
                "Auto target disables manual controls and requires both captures before solving");
            var before = Get<UmiCalibrationTrimSet>(manager, "m_trims");
            var beforePosition = before.Right.TranslationMeters;
            var beforeRotation = before.Right.RotationDegrees;
            PressTrimButton(view, pointer, head, buttons[5]);
            Invoke(manager, "HandleAction", 1);
            Invoke(manager, "HandleAction", 5);
            Invoke(manager, "HandleAction", 6);
            Invoke(manager, "HandleThumbstickAdjustment", false, true);
            Require(before.Right.TranslationMeters == beforePosition && before.Right.RotationDegrees == beforeRotation,
                "Disabled pointer buttons, controller actions and thumbstick leave manual trims unchanged in Auto");
            Capture(scene, head, "umi_trim_auto_empty");

            Set(manager, "m_frame", AutoTrimFrame(2, right, left, capturedRight, capturedLeft, false, true));
            Invoke(view, "PollControllerButtons", false, true, false, false);
            Require(!buttons[10].enabled && !(bool)Invoke(manager, "AutoCalibrate") &&
                    ReferenceEquals(before, Get<UmiCalibrationTrimSet>(manager, "m_trims")),
                "A captures Left without a live right tracker and an incomplete pair cannot change trims");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "umi_trim_auto_left_captured");

            Set(manager, "m_frame", AutoTrimFrame(3, right, left, capturedRight, capturedLeft, true, false));
            Invoke(view, "PollControllerButtons", true, false, false, false);
            Require(buttons[10].enabled, "X captures Right separately and enables Auto calibrate");
            var yAction = -1;
            Action<int> observeY = action => yAction = action;
            view.Clicked -= actionHandler;
            view.Clicked += observeY;
            try
            {
                Invoke(view, "PollControllerButtons", false, false, true, false);
                Require(yAction == 10, "Y selects the combined calculate-and-save action");
            }
            finally
            {
                view.Clicked -= observeY;
                view.Clicked += actionHandler;
            }
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "umi_trim_auto_both_captured");

            var movedRight = new Pose(new Vector3(1.3f, 0.7f, -0.6f), Quaternion.Euler(65f, -48f, 27f));
            var movedLeft = new Pose(new Vector3(-0.7f, 1.8f, 1.2f), Quaternion.Euler(-33f, 12f, 81f));
            Set(manager, "m_frame", AutoTrimFrame(4, right, left, movedRight, movedLeft, true, true));
            Require((bool)Invoke(manager, "AutoCalibrate"), "Auto solve accepts the complete captured pair");
            CheckCapturedEeTargets(manager, right, left, capturedRight, capturedLeft);
            Require(Get<bool>(manager, "m_dirty"), "Computed auto trims are active before persistence");

            Set(manager, "m_frame", AutoTrimFrame(5, right, left, capturedRight, capturedLeft, true, true));
            Invoke(manager, "UpdatePreview");
            Invoke(manager, "UpdateStatus");
            Capture(scene, head, "umi_trim_auto_calibrated");
            var savedLeftPose = Get<Pose?>(manager, "m_autoLeftTracker").Value;
            Set(manager, "m_frame", AutoTrimFrame(6, right, left, movedRight, movedLeft, false, true));
            Invoke(manager, "HandleAction", 9);
            Require(PoseNear(Get<Pose?>(manager, "m_autoLeftTracker").Value, savedLeftPose) && buttons[10].enabled,
                "An unavailable recapture does not discard the previously valid captured pair");

            Set(manager, "m_frame", AutoTrimFrame(7, right, left, movedRight, capturedLeft, true, true));
            PressTrimButton(view, pointer, head, buttons[9]);
            Require((bool)Invoke(manager, "AutoCalibrate"), "Recapturing one side keeps the other capture usable");
            CheckCapturedEeTargets(manager, right, left, movedRight, capturedLeft);

            CoordinateCalibrationRuntimeAlignment.Publish(Pose.identity, Pose.identity, "trim-live", "standing");
            Invoke(manager, "UpdatePreview");
            Require(!buttons[10].enabled && !Get<Pose?>(manager, "m_autoLeftTracker").HasValue &&
                    !Get<Pose?>(manager, "m_autoRightTracker").HasValue,
                "Reapplying coordinate calibration clears both captured poses");
            PressTrimButton(view, pointer, head, buttons[9]);
            Invoke(manager, "UpdateStatus");
            Require(!buttons[10].enabled, "A right-only capture also keeps Auto calibrate disabled");
            Capture(scene, head, "umi_trim_auto_right_captured");
            Set(manager, "m_frame", FrameWithTrackers(8, "trim-restarted", "standing", null));
            Invoke(manager, "UpdatePreview");
            Require(!Get<Pose?>(manager, "m_autoRightTracker").HasValue,
                "A changed sender stream invalidates captured poses before reuse");
            Invoke(view, "PollControllerButtons", false, false, false, true);
            Require(Get<TextMesh[]>(view, "m_labels")[0].text == "Target: RightUMI" &&
                    Enumerable.Range(1, 6).All(index => buttons[index].enabled) &&
                    !buttons[8].enabled && !buttons[9].enabled && !buttons[10].enabled,
                "Cycling Auto back to RightUMI restores manual controls and locks auto actions");
            Invoke(manager, "UpdateStatus");
        }
        finally
        {
            view.Clicked -= actionHandler;
            receiver.Dispose();
            Set(manager, "m_receiver", null);
            UnityEngine.Object.DestroyImmediate(pointer.gameObject);
        }
    }

    private static ViveTrackerStatusFrame AutoTrimFrame(long sequence,
        UmiMarkerCalibrationRecord right, UmiMarkerCalibrationRecord left,
        Pose rightPose, Pose leftPose, bool rightValid, bool leftValid) =>
        FrameWithTrackers(sequence, "trim-live", "standing", null,
            ("TRIM-ANKER", "WorldAnker", Pose.identity, true),
            (right.TrackerSerial, "RightUMI", rightPose, rightValid),
            (left.TrackerSerial, "LeftUMI", leftPose, leftValid));

    private static void PressTrimButton(HmdViveCalibrationView view, Transform pointer,
        Transform head, Collider button)
    {
        pointer.position = head.position;
        pointer.rotation = Quaternion.LookRotation(button.transform.position - pointer.position, head.up);
        Physics.SyncTransforms();
        view.Poll(pointer, null, false, false, true, false);
    }

    private static void CheckCapturedEeTargets(UMICalibrationTrimManager manager,
        UmiMarkerCalibrationRecord right, UmiMarkerCalibrationRecord left,
        Pose rightPose, Pose leftPose)
    {
        var trims = Get<UmiCalibrationTrimSet>(manager, "m_trims");
        var rightEe = Compose(rightPose, UmiCalibrationTrimStore.Apply(right, trims.Right).TrackerFromMarker);
        var leftEe = Compose(leftPose, UmiCalibrationTrimStore.Apply(left, trims.Left).TrackerFromMarker);
        Require(Mathf.Abs(Vector3.Distance(rightEe.position, leftEe.position) - Box265PalmContactEeGapMeters) < 0.00001f,
            "Captured poses resolve to the 265 mm box palm-contact EE spacing after live trackers move");
        var robotBase = (Transform)HmdStatic("FindChild", Get<Transform>(manager, "m_robotRoot"), "base_link");
        var basePose = new Pose(robotBase.position, robotBase.rotation);
        var assembly = typeof(DataCollectionManager).Assembly;
        var poseType = assembly.GetType("PassthroughCameraSamples.RealTrajectorySend.PoseValue");
        var toUrdf = assembly.GetType("PassthroughCameraSamples.RealTrajectorySend.RealTrajectorySendControllerPoseService")
            .GetMethod("UnityRobotBasePoseToUrdfPose", System.Reflection.BindingFlags.Static | System.Reflection.BindingFlags.NonPublic);
        var eePoses = new[] { rightEe, leftEe };
        var targetRotations = new[] { Source175Frame228Rotation(true), Source175Frame228Rotation(false) };
        for (var i = 0; i < eePoses.Length; i++)
        {
            var relative = Compose(Inverse(basePose), eePoses[i]);
            var wirePose = toUrdf.Invoke(null, new[] { Activator.CreateInstance(poseType, relative.position, relative.rotation) });
            Require(Quaternion.Angle((Quaternion)poseType.GetField("rotation").GetValue(wirePose), targetRotations[i]) < 0.05f,
                (i == 0 ? "Right" : "Left") + " captured EE matches its waist-neutral URDF rotation");
        }
    }

    private static Quaternion Source175Frame228Rotation(bool right)
    {
        // Source 175/228 arms, waist yaw/roll/pitch zero; independent MuJoCo FK columns Z, Y.
        return right
            ? Quaternion.LookRotation(new Vector3(-0.942742140f, -0.333512453f, 0.002588728f),
                new Vector3(-0.333473165f, 0.942440797f, -0.024515139f))
            : Quaternion.LookRotation(new Vector3(-0.936586846f, 0.350371783f, -0.006685365f),
                new Vector3(0.350367888f, 0.936610465f, 0.001783542f));
    }
}
