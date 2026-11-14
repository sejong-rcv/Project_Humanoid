using System;
using System.Collections.Generic;
using System.Linq;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMICalibrationTrim;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class MarkerBoardCalibrationSceneBuilder
{
    public const string MarkerBoardCalibrationScenePath =
        "Assets/PassthroughCameraApiSamples/MarkerBoardCalibration/MarkerBoard Calibration.unity";
    public const string CoordinateCalibrationScenePath =
        "Assets/PassthroughCameraApiSamples/CoordinateCalibration/Coordinate Calibration.unity";
    public const string UmiCalibrationTrimScenePath =
        "Assets/PassthroughCameraApiSamples/UMICalibrationTrim/UMI Calibration Trim.unity";
    private const string TemplateScenePath =
        "Assets/PassthroughCameraApiSamples/HmdViveCalibration/HmdViveCalibration.unity";

    [MenuItem("Tools/MarkerBoard Calibration/Prepare Scenes")]
    public static void PrepareScenes()
    {
        PrepareScene<MarkerBoardCalibrationManager>(MarkerBoardCalibrationScenePath, "MarkerBoardCalibrationManager");
        PrepareScene<CoordinateCalibrationManager>(CoordinateCalibrationScenePath, "CoordinateCalibrationManager");
        PrepareScene<UMICalibrationTrimManager>(UmiCalibrationTrimScenePath, "UMICalibrationTrimManager");
        AddBuildEntries();
        AssetDatabase.SaveAssets();
        Debug.Log("Tracker marker scenes prepared: " + MarkerBoardCalibrationScenePath + ", " + CoordinateCalibrationScenePath);
    }

    private static void PrepareScene<T>(string targetPath, string managerName) where T : MonoBehaviour
    {
        var scene = EditorSceneManager.OpenScene(TemplateScenePath, OpenSceneMode.Additive);
        try
        {
            foreach (var manager in scene.GetRootGameObjects()
                         .SelectMany(root => root.GetComponentsInChildren<HmdViveCalibrationManager>(true)))
                UnityEngine.Object.DestroyImmediate(manager.gameObject);
            var managerObject = new GameObject(managerName);
            SceneManager.MoveGameObjectToScene(managerObject, scene);
            managerObject.AddComponent<T>();
            EnablePassthroughCameraPermission(scene);
            if (!EditorSceneManager.SaveScene(scene, targetPath, true))
                throw new InvalidOperationException("Failed to save " + targetPath);
        }
        finally
        {
            if (scene.IsValid()) EditorSceneManager.CloseScene(scene, true);
        }
    }

    private static void EnablePassthroughCameraPermission(Scene scene)
    {
        foreach (var manager in scene.GetRootGameObjects().SelectMany(root => root.GetComponentsInChildren<OVRManager>(true)))
        {
            var serialized = new SerializedObject(manager);
            var permission = serialized.FindProperty("requestPassthroughCameraAccessPermissionOnStartup");
            if (permission == null) throw new InvalidOperationException("OVRManager camera permission property missing");
            permission.boolValue = true;
            serialized.ApplyModifiedPropertiesWithoutUndo();
        }
    }

    private static void AddBuildEntries()
    {
        var scenes = new List<EditorBuildSettingsScene>(EditorBuildSettings.scenes);
        AddOrEnable(scenes, MarkerBoardCalibrationScenePath);
        AddOrEnable(scenes, CoordinateCalibrationScenePath);
        AddOrEnable(scenes, UmiCalibrationTrimScenePath);
        EditorBuildSettings.scenes = scenes.ToArray();
    }

    private static void AddOrEnable(List<EditorBuildSettingsScene> scenes, string path)
    {
        var existing = scenes.FindIndex(scene => scene.path == path);
        var entry = new EditorBuildSettingsScene(path, true);
        if (existing >= 0) scenes[existing] = entry;
        else scenes.Add(entry);
    }
}
