using System;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using PassthroughCameraSamples.DataCollection;
using UnityEditor;
using UnityEngine;

public static class DataCollectionPlacementStepChecks
{
    private const string Output = "DataCollectionPlacementStepEvidence";
    private static readonly Type Service = typeof(DataCollectionManager).Assembly.GetType(
        "PassthroughCameraSamples.RobotPlacement.RobotPlacementAdjustmentService");
    private static readonly Type PoseValue = typeof(DataCollectionManager).Assembly.GetType(
        "PassthroughCameraSamples.RobotPlacement.PoseValue");
    private static readonly List<string> Results = new List<string>();
    private static readonly Vector3 InitialPosition = new Vector3(1f, 0.86f, 2f);

    [MenuItem("Tools/Data Collection/Verify placement steps")]
    public static void Verify()
    {
        Directory.CreateDirectory(Output);
        Results.Clear();
        var controllers = OVRInput.controllers;
        var active = OVRInput.activeControllerType;
        try
        {
            var touch = new OVRInput.OVRControllerTouch();
            OVRInput.controllers = new List<OVRInput.OVRControllerBase> { touch };
            OVRInput.activeControllerType = OVRInput.Controller.Touch;
            CheckSteps(touch, OVRInput.RawButton.None, 0.001f);
            CheckSteps(touch, OVRInput.RawButton.LHandTrigger, 0.03f);
            CheckSteps(touch, OVRInput.RawButton.RHandTrigger, 0.03f);
            CheckAxisAndReset(touch);
            CheckContinuousMode(touch);
            Results.Add("PASS ALL; synthetic controller states through the real OVRInput and placement Poll. No device or robot motion.");
        }
        catch (Exception error)
        {
            Results.Add("FAIL " + error);
            throw;
        }
        finally
        {
            OVRInput.controllers = controllers;
            OVRInput.activeControllerType = active;
            File.WriteAllLines(Path.Combine(Output, "results.txt"), Results);
            Debug.Log(string.Join("\n", Results));
        }
    }

    private static void CheckSteps(OVRInput.OVRControllerTouch touch, OVRInput.RawButton grip, float meters)
    {
        var service = CreateService();
        EnterTranslation(service, touch);
        var update = Poll(service, touch, OVRInput.RawButton.A | grip);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.back * meters) < 0.000001f &&
              Flag(update, "poseChanged") && Flag(update, "saveRequested"),
            $"{grip}: A moves exactly {meters * 1000f:F0} mm along robot X and requests an immediate save");
        update = Poll(service, touch, OVRInput.RawButton.A | grip);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.back * meters) < 0.000001f &&
              !Flag(update, "poseChanged") && !Flag(update, "saveRequested"),
            $"{grip}: holding A does not repeat the step");
        update = Poll(service, touch, grip);
        Check(Flag(update, "saveRequested") &&
              Vector3.Distance(Position(service), InitialPosition + Vector3.back * meters) < 0.000001f,
            $"{grip}: release preserves the position and saves");
        Poll(service, touch, OVRInput.RawButton.B | grip);
        Check(Vector3.Distance(Position(service), InitialPosition) < 0.000001f,
            $"{grip}: B reverses exactly one step");
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.A);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.back * 0.001f) < 0.000001f,
            $"{grip}: a fresh press without squeeze uses 1 mm");
    }

    private static void CheckAxisAndReset(OVRInput.OVRControllerTouch touch)
    {
        var service = CreateService();
        EnterTranslation(service, touch);
        Poll(service, touch, OVRInput.RawButton.X);
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.A | OVRInput.RawButton.RHandTrigger);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.up * 0.03f) < 0.000001f,
            "Left X selects translation Y; squeeze raises the robot exactly 30 mm");
        Poll(service, touch, OVRInput.RawButton.A | OVRInput.RawButton.RHandTrigger);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.up * 0.03f) < 0.000001f,
            "Holding A on Y does not repeat a translation step");
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.B);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.up * 0.029f) < 0.000001f,
            "B without squeeze lowers the robot exactly 1 mm");
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.X);
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.A | OVRInput.RawButton.RHandTrigger);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.up * 0.029f + Vector3.right * 0.03f) < 0.000001f,
            "Next X selects robot Z; horizontal trim preserves the Y trim");
        var update = Poll(service, touch, OVRInput.RawButton.A | OVRInput.RawButton.B);
        Check(Flag(update, "resetRequested") && Vector3.Distance(Position(service), InitialPosition) < 0.000001f,
            "A+B still resets placement");
        update = Poll(service, touch, OVRInput.RawButton.A);
        Check(!Flag(update, "poseChanged") && Vector3.Distance(Position(service), InitialPosition) < 0.000001f,
            "Releasing only B after reset does not move the robot");
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.A);
        Check(Vector3.Distance(Position(service), InitialPosition + Vector3.right * 0.001f) < 0.000001f,
            "After both buttons are released, a new A press moves one step");
        Poll(service, touch, OVRInput.RawButton.Y | OVRInput.RawButton.A);
        Poll(service, touch, OVRInput.RawButton.Y | OVRInput.RawButton.A);
        Poll(service, touch, OVRInput.RawButton.A);
        Poll(service, touch, OVRInput.RawButton.Y | OVRInput.RawButton.A);
        update = Poll(service, touch, OVRInput.RawButton.A);
        Check(!Flag(update, "poseChanged"), "Switching back to translation while A is held does not create a press");
    }

    private static void CheckContinuousMode(OVRInput.OVRControllerTouch touch)
    {
        var service = CreateService(false);
        EnterTranslation(service, touch);
        Poll(service, touch, OVRInput.RawButton.A);
        Check(Flag(Poll(service, touch, OVRInput.RawButton.A), "poseChanged"),
            "The separate Robot Placement scene retains held-button continuous adjustment");
        service = CreateService();
        touch.previousState = default;
        touch.currentState = default;
        Poll(service, touch, OVRInput.RawButton.X);
        Check((string)Service.GetProperty("AxisName").GetValue(service) == "Y",
            "Rotation stays on vertical Y when cycling axes");
        Poll(service, touch, OVRInput.RawButton.None);
        Poll(service, touch, OVRInput.RawButton.A);
        Check(Flag(Poll(service, touch, OVRInput.RawButton.A), "poseChanged"),
            "Rotation retains held-button continuous adjustment");
    }

    private static object CreateService(bool discrete = true) =>
        Activator.CreateInstance(Service, true, 2f, 0.005f, true, discrete);

    private static object InitialPose() => Activator.CreateInstance(PoseValue,
        InitialPosition, Quaternion.Euler(0f, 90f, 0f));

    private static void EnterTranslation(object service, OVRInput.OVRControllerTouch touch)
    {
        touch.previousState = default;
        touch.currentState = default;
        Poll(service, touch, OVRInput.RawButton.Y);
        Poll(service, touch, OVRInput.RawButton.None);
    }

    private static object Poll(object service, OVRInput.OVRControllerTouch touch, OVRInput.RawButton buttons)
    {
        touch.previousState = touch.currentState;
        touch.currentState = new OVRPlugin.ControllerState6 { Buttons = (uint)buttons };
        return Service.GetMethod("Poll").Invoke(service, new[] { InitialPose() });
    }

    private static Vector3 Position(object service)
    {
        var pose = Service.GetMethod("CurrentPose").Invoke(service, new[] { InitialPose() });
        return (Vector3)PoseValue.GetField("position").GetValue(pose);
    }

    private static bool Flag(object update, string field) => (bool)update.GetType().GetField(field).GetValue(update);

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
        Results.Add("PASS " + message);
    }
}
