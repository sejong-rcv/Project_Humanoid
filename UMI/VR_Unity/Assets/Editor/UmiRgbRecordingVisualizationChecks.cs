using System.Linq;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.UMIRgbRecording;
using UnityEditor.SceneManagement;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckRgbRecordingVisualization()
    {
        var scene = EditorSceneManager.OpenScene(UmiRgbRecordingSceneBuilder.ScenePath, OpenSceneMode.Additive);
        UmiRecordingVisualization visual = null;
        UmiRecordingView view = null;
        try
        {
            var roots = scene.GetRootGameObjects();
            var manager = roots.SelectMany(root => root.GetComponentsInChildren<UmiRgbRecordingManager>(true)).Single();
            var head = roots.SelectMany(root => root.GetComponentsInChildren<Transform>(true))
                .First(item => item.name == "CenterEyeAnchor");
            head.SetPositionAndRotation(new Vector3(0f, 1.6f, 0f), Quaternion.identity);
            visual = new UmiRecordingVisualization(manager.transform, head);
            view = new UmiRecordingView(head);
            view.Show("REC  90 frames / 30 Hz target\nBoth calibrated UMI EE poses ready\nLeft Y: stop", new Color(1f, 0.5f, 0.4f));
            var message = new JObject
            {
                ["schema_version"] = 1, ["stream_id"] = "rgb-visual-fixture", ["sequence"] = 1,
                ["origin"] = "standing", ["trackers"] = new JObject
                {
                    ["TEST-LEFT"] = RgbVisualTracker(-0.22f),
                    ["TEST-RIGHT"] = RgbVisualTracker(0.22f)
                }
            };
            var frame = ViveTrackerStatusFrame.Parse(message.ToString());
            var leftPose = new Pose(new Vector3(-0.18f, 1.37f, 0.62f), Quaternion.Euler(-20f, -25f, 20f));
            var rightPose = new Pose(new Vector3(0.18f, 1.37f, 0.62f), Quaternion.Euler(20f, 25f, -20f));
            visual.UpdateTrackers(frame, Pose.identity);
            visual.UpdateEe(leftPose, rightPose);
            var origin = manager.transform.Find("ViveTrackingOrigin (calibrated)");
            var axes = manager.transform.Find("UmiRecordingEeAxes");
            var left = axes.Find("LeftEE");
            var right = axes.Find("RightEE");
            Require(origin.childCount == 2 && origin.GetComponentsInChildren<MeshFilter>().Length >= 2 &&
                    left.GetComponentsInChildren<LineRenderer>().Length == 3 && right.GetComponentsInChildren<LineRenderer>().Length == 3,
                "Recording scene renders both imported tracker meshes and both EE three-axis frames");
            Require(Vector3.Distance(left.position, leftPose.position) < 1e-5f &&
                    Vector3.Distance(right.position, rightPose.position) < 1e-5f &&
                    Quaternion.Angle(right.rotation, rightPose.rotation) < 0.001f &&
                    !manager.GetComponentsInChildren<TextMesh>(true).Any(text => text.gameObject.activeInHierarchy),
                "EE frames follow calibrated world poses without left/right or serial labels");
            var x = left.Find("+X").GetComponent<LineRenderer>();
            var y = left.Find("+Y").GetComponent<LineRenderer>();
            var z = left.Find("+Z").GetComponent<LineRenderer>();
            Require(x.startColor == Color.red && y.startColor == Color.green && z.startColor == Color.blue &&
                    Vector3.Distance(x.transform.TransformPoint(x.GetPosition(1)),
                        leftPose.position + leftPose.rotation * Vector3.right * 0.14f) < 1e-5f,
                "EE RGB axes retain the existing Trim scene basis, scale and endpoint geometry");
            CaptureRgbVisualState(manager.transform, head, "live");
            rightPose.position += Vector3.right * 0.10f;
            rightPose.rotation = Quaternion.Euler(45f, -30f, 35f);
            visual.UpdateEe(leftPose, rightPose);
            Require(Vector3.Distance(right.position, rightPose.position) < 1e-5f &&
                    Quaternion.Angle(right.rotation, rightPose.rotation) < 0.001f,
                "EE position and orientation update during recording preview");
            CaptureRgbVisualState(manager.transform, head, "moved");
            message["trackers"]["TEST-LEFT"]["pose_valid"] = false;
            frame = ViveTrackerStatusFrame.Parse(message.ToString());
            visual.UpdateTrackers(frame, Pose.identity);
            visual.UpdateEe(null, rightPose);
            view.Show("REC  90 frames / 30 Hz target\nTracking missing: WorldAnker / LeftUMI / RightUMI\nLeft Y: stop", new Color(1f, 0.5f, 0.4f));
            Require(!left.gameObject.activeSelf && right.gameObject.activeSelf &&
                    !origin.Find("ViveTracker TEST-LEFT").gameObject.activeSelf &&
                    origin.Find("ViveTracker TEST-RIGHT").gameObject.activeSelf,
                "A missing left tracker hides only its mesh and EE frame");
            CaptureRgbVisualState(manager.transform, head, "left_missing");
            visual.UpdateTrackers(null, Pose.identity);
            visual.UpdateEe(null, null);
            view.Show("REC  90 frames / 30 Hz target\nWaiting for live VIVE trackers\nLeft Y: stop", new Color(1f, 0.5f, 0.4f));
            Require(!manager.GetComponentsInChildren<MeshFilter>().Any() &&
                    !axes.GetComponentsInChildren<LineRenderer>().Any(),
                "Lost/focus-gated input hides stale tracker meshes and EE frames");
            CaptureRgbVisualState(manager.transform, head, "tracking_missing");
            visual.UpdateTrackers(frame, null);
            visual.UpdateEe(null, null);
            view.Show("UMI RGB RECORDING\nApply Coordinate Calibration first\nLeft X: start   Left Y: stop", Color.white);
            Require(!manager.GetComponentsInChildren<MeshFilter>().Any(),
                "No tracker mesh is previewed without Coordinate Calibration alignment");
            CaptureRgbVisualState(manager.transform, head, "alignment_missing");
        }
        finally
        {
            visual?.Dispose();
            view?.Dispose();
            EditorSceneManager.CloseScene(scene, true);
        }
    }

    private static JObject RgbVisualTracker(float x) => new JObject
    {
        ["connected"] = true, ["pose_valid"] = true, ["tracking_state"] = "OK",
        ["position_m"] = new JArray(x, 1.30f, -0.66f),
        ["quaternion_xyzw"] = new JArray(0f, 0f, 0f, 1f)
    };

    private static void CaptureRgbVisualState(Transform owner, Transform head, string state)
    {
        foreach (var item in owner.GetComponentsInChildren<Transform>(true)) item.gameObject.layer = 31;
        foreach (var item in head.GetComponentsInChildren<Transform>(true)) item.gameObject.layer = 31;
        CaptureRecordingUi(head, "umi_rgb_preview_" + state);
    }
}
