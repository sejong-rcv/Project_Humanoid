using System;
using System.IO;
using System.Linq;
using System.Reflection;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.UMICalibration1Trim;
using PassthroughCameraSamples.UMICalibration2;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static partial class TrackerMarkerCalibrationChecks
{
    private static partial void CheckUmiCalibration1Trim()
    {
        var asset = Resources.Load<TextAsset>(UmiCalibration1Loader.ResourcePath);
        Require(UmiCalibration1Loader.TryLoad(asset, out var right, out var left, out var baseStatus),
            "Calibration1 trim loads the immutable packaged base: " + baseStatus);
        var original = asset.text;
        var trims = new UmiCalibration1TrimSet();
        trims.Right.TranslationMeters = new Vector3(0.001f, -0.002f, 0.003f);
        trims.Right.RotationDegrees = new Vector3(0.1f, -0.2f, 0.3f);
        trims.Left.TranslationMeters = new Vector3(-0.004f, 0.005f, -0.006f);
        trims.Left.RotationDegrees = new Vector3(-0.4f, 0.5f, -0.6f);
        var adjustedRight = UmiCalibration1TrimStore.Apply(right, trims.Right);
        var adjustedLeft = UmiCalibration1TrimStore.Apply(left, trims.Left);
        Require(Vector3.Distance(adjustedRight.TrackerFromMarker.position,
                    right.TrackerFromMarker.position + trims.Right.TranslationMeters) < 0.000001f &&
                Quaternion.Angle(adjustedRight.TrackerFromMarker.rotation,
                    Quaternion.Euler(trims.Right.RotationDegrees) * right.TrackerFromMarker.rotation) < 0.001f,
            "RightUMI applies tracker-local translation and rotation trim to T_Tracker_EE");
        Require(Vector3.Distance(adjustedLeft.TrackerFromMarker.position,
                    left.TrackerFromMarker.position + trims.Left.TranslationMeters) < 0.000001f &&
                PoseNear(adjustedLeft.MarkerFromTracker, Inverse(adjustedLeft.TrackerFromMarker)),
            "LeftUMI applies its independent trim and keeps the inverse transform consistent");

        var worldEe = new Pose(new Vector3(0.32f, 0.94f, -0.18f), Quaternion.Euler(9f, -24f, 13f));
        var resolver = typeof(UmiTrackerMarkerPoseResolver).GetMethod(
            "TryResolveWorldTrackerFromEe", BindingFlags.Public | BindingFlags.Static);
        Require(resolver != null,
            "Calibration1 exposes the rigid robot-EE to mounted-tracker pose resolver");
        if (resolver != null)
        {
            var arguments = new object[] { worldEe, adjustedRight, default(Pose) };
            Require((bool)resolver.Invoke(null, arguments) &&
                    PoseNear((Pose)arguments[2], Compose(worldEe, adjustedRight.MarkerFromTracker)),
                "Mounted tracker pose is T_World_EE * inverse(T_Tracker_EE)");
        }

        var root = Path.Combine(Output, "umi-calibration1-trim-" + Guid.NewGuid().ToString("N"));
        try
        {
            var path = UmiCalibration1TrimStore.Save(root, trims);
            var loadedOk = UmiCalibration1TrimStore.TryLoad(root, out var loaded, out var loadStatus);
            Require(Path.GetFileName(path) == UmiCalibration1TrimStore.FileName && loadedOk &&
                    Vector3.Distance(loaded.Right.TranslationMeters, trims.Right.TranslationMeters) < 0.000001f &&
                    Vector3.Distance(loaded.Left.RotationDegrees, trims.Left.RotationDegrees) < 0.000001f,
                "Both arm trims round-trip through one separate JSON: " + loadStatus);
            Require(asset.text == original,
                "Saving trims never modifies the packaged Calibration1 JSON");
        }
        finally
        {
            if (Directory.Exists(root)) Directory.Delete(root, true);
        }
    }

    private static partial void CheckUmiCalibration1TrimScene()
    {
        Require(File.Exists(UmiCalibration1TrimScene), "Calibration1 trim scene exists");
        Require(UMICalibration1TrimManager.ButtonTitles.Length == 9 &&
                UMICalibration1TrimManager.ButtonTitles[3] == "Fine -0.1 deg" &&
                UMICalibration1TrimManager.ButtonTitles[5] == "Coarse -1 deg" &&
                UMICalibration1TrimManager.ButtonTitles[8] == "Save both trims",
            "Calibration1 trim exposes separate fine and coarse adjustment controls");
        var scene = EditorSceneManager.OpenPreviewScene(UmiCalibration1TrimScene);
        HmdViveCalibrationView view = null;
        Texture2D rawCameraTexture = null;
        try
        {
            var managers = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<UMICalibration1TrimManager>(true)).ToArray();
            Require(managers.Length == 1, "Calibration1 trim scene contains exactly one manager");
            var head = FindHead(scene);
            var spawnHeadPose = new Pose(new Vector3(0.35f, 1.45f, -0.25f),
                Quaternion.Euler(0f, 24f, 0f));
            head.SetPositionAndRotation(spawnHeadPose.position, spawnHeadPose.rotation);
            Set(managers[0], "m_head", head);
            Invoke(managers[0], "LoadCalibrations");
            var prefab = Resources.Load<GameObject>("Robots/igris_c");
            var qpos = HmdStatic("ParseQpos", File.ReadAllText(
                Application.streamingAssetsPath + "/RobotMarkerCalibrationInputs/igris_c/robot_qpos.json"));
            Require((bool)Invoke(managers[0], "CreateRobotAtHmdPose", prefab,
                    File.ReadAllText(Application.streamingAssetsPath + "/Robots/igris_c/igris_c.urdf"), qpos),
                "Calibration1 trim scene creates the IGRIS-C HOME robot");
            Invoke(managers[0], "UpdateRobotVisualization");
            var robot = Get<Transform>(managers[0], "m_robotRoot");
            var pelvis = (Transform)HmdStatic("FindChild", robot, "pelvis");
            Require(robot != null && robot.gameObject.activeSelf && pelvis != null &&
                    Mathf.Abs(pelvis.position.x - spawnHeadPose.position.x) < 0.00001f &&
                    Mathf.Abs(pelvis.position.z - spawnHeadPose.position.z) < 0.00001f &&
                    Mathf.Abs(pelvis.position.y - 0.86f) < 0.00001f &&
                    Quaternion.Angle(pelvis.rotation, Quaternion.Euler(0f, 24f, 0f)) < 0.01f &&
                    robot.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null),
                "Calibration1 trim spawns the HOME robot at HMD XZ/yaw with pelvis Y fixed to 0.86m");
            var leftAxes = Get<LineRenderer[]>(managers[0], "m_robotLeftEeAxes");
            var rightAxes = Get<LineRenderer[]>(managers[0], "m_robotRightEeAxes");
            Require(leftAxes.All(axis => axis.positionCount == 2) &&
                    rightAxes.All(axis => axis.positionCount == 2),
                "Calibration1 trim renders RGB axes on both robot end effectors");
            var mountedRight = managers[0].GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "ViveTracker Robot-mounted RightUMI");
            var mountedLeft = managers[0].GetComponentsInChildren<Transform>(true)
                .Single(item => item.name == "ViveTracker Robot-mounted LeftUMI");
            Require(mountedRight.gameObject.activeInHierarchy && mountedLeft.gameObject.activeInHierarchy &&
                    mountedRight.GetComponentsInChildren<MeshFilter>(true).Any(mesh => mesh.sharedMesh != null) &&
                    mountedRight.GetComponentsInChildren<LineRenderer>(true).Length == 3 &&
                    mountedLeft.GetComponentsInChildren<LineRenderer>(true).Length == 3,
                "Calibration1 trim renders both rigid mounted tracker meshes and RGB axes");
            Invoke(managers[0], "CreateResolvedEeAxes");
            Invoke(managers[0], "UpdateResolvedEePreview",
                new Pose?(new Pose(pelvis.position + new Vector3(0.55f, 0.25f, 0.15f), Quaternion.identity)),
                new Pose?(new Pose(pelvis.position + new Vector3(-0.55f, 0.25f, 0.15f), Quaternion.identity)));
            Require(Get<LineRenderer[]>(managers[0], "m_rightResolvedEeAxes")
                        .All(axis => axis.positionCount == 2) &&
                    Get<LineRenderer[]>(managers[0], "m_leftResolvedEeAxes")
                        .All(axis => axis.positionCount == 2) &&
                    managers[0].GetComponentsInChildren<Transform>(true)
                        .All(item => item.name != "ViveTracker Right EE" && item.name != "ViveTracker Left EE"),
                "Tracker-resolved Right/Left EE previews use RGB axes only, with no tracker mesh");
            var activeTrims = Get<UmiCalibration1TrimSet>(managers[0], "m_trims");
            activeTrims.Right.RotationDegrees = Vector3.zero;
            activeTrims.Right.TranslationMeters = Vector3.zero;
            Set(managers[0], "m_rightTarget", true);
            Set(managers[0], "m_rotationMode", true);
            Set(managers[0], "m_axis", 0);
            Invoke(managers[0], "Adjust", 1f, false);
            Invoke(managers[0], "Adjust", 1f, true);
            Require(Mathf.Abs(activeTrims.Right.RotationDegrees.x - 1.1f) < 0.0001f,
                "Calibration1 trim combines +0.1 degree fine and +1 degree coarse rotation steps");
            Set(managers[0], "m_rotationMode", false);
            Invoke(managers[0], "Adjust", 1f, false);
            Invoke(managers[0], "Adjust", 1f, true);
            Require(Mathf.Abs(activeTrims.Right.TranslationMeters.x - 0.011f) < 0.000001f,
                "Calibration1 trim combines +1 mm fine and +10 mm coarse translation steps");
            var light = new GameObject("UMITrimFixtureLight");
            SceneManager.MoveGameObjectToScene(light, scene);
            light.AddComponent<Light>().type = LightType.Directional;
            light.transform.rotation = Quaternion.Euler(35f, -25f, 0f);
            head.SetPositionAndRotation(spawnHeadPose.position + spawnHeadPose.rotation * new Vector3(0f, 0f, -2.35f),
                Quaternion.LookRotation(pelvis.position + Vector3.up * 0.25f -
                                        (spawnHeadPose.position + spawnHeadPose.rotation * new Vector3(0f, 0f, -2.35f))));
            view = new HmdViveCalibrationView(head, UMICalibration1TrimManager.ButtonTitles,
                "UMICalibration1TrimCheckUI", 0.06f, 0.12f, true, true);
            view.RequireSelection = true;
            Require(Vector3.Distance(Get<GameObject>(view, "m_root").transform.localPosition, Vector3.zero) < 0.00001f,
                "Calibration1 trim keeps the button UI centered on the HMD view");
            view.SetStatus("UMI CALIBRATION1 TRIM\n" +
                           "Tracker-local T_Tracker_EE adjustment\n" +
                           "RightUMI ROT [0.1,-0.2,0.3] deg  POS [1,-2,3] mm\n" +
                           "LeftUMI ROT [-0.4,0.5,-0.6] deg  POS [-4,5,-6] mm\n" +
                           "TRIM JSON SAVED\nCoordinate: APPLIED\nRight EE + Left EE preview");
            Capture(scene, head, "umi_calibration1_trim_scene");

            rawCameraTexture = new Texture2D(4, 3, TextureFormat.RGB24, false);
            rawCameraTexture.SetPixels(Enumerable.Repeat(new Color(0.12f, 0.62f, 0.78f), 12).ToArray());
            rawCameraTexture.Apply();
            view.SetCameraPreview(rawCameraTexture);
            Invoke(view, "ToggleCameraPreview");
            var rawCameraImage = Get<UnityEngine.UI.RawImage>(view, "m_cameraImage");
            Require(rawCameraImage.enabled && rawCameraImage.texture == rawCameraTexture &&
                    Vector2.Distance(rawCameraImage.rectTransform.sizeDelta, new Vector2(720f, 540f)) < 0.01f,
                "Calibration1 trim shows the large 4:3 raw-camera panel when toggled on");
            Capture(scene, head, "umi_calibration1_trim_raw_camera_on");
        }
        finally
        {
            view?.Dispose();
            if (rawCameraTexture != null) UnityEngine.Object.DestroyImmediate(rawCameraTexture);
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }
}
