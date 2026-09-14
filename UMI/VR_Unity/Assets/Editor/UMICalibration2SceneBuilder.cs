using System;
using System.Collections.Generic;
using System.Linq;
using PassthroughCameraSamples.UMICalibration;
using PassthroughCameraSamples.UMICalibration2;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

public static class UMICalibration2SceneBuilder
{
    public const string SourceScene =
        "Assets/PassthroughCameraApiSamples/UMICalibration/UMICalibration.unity";
    public const string TargetScene =
        "Assets/PassthroughCameraApiSamples/UMICalibration2/UMI-EE Marker Calibration.unity";

    [MenuItem("Tools/UMI-EE Marker Calibration/Prepare Scene")]
    public static void PrepareScene()
    {
        if (!AssetDatabase.LoadAssetAtPath<SceneAsset>(TargetScene))
        {
            if (!AssetDatabase.CopyAsset(SourceScene, TargetScene))
                throw new InvalidOperationException("Failed to copy UMICalibration scene");
            AssetDatabase.ImportAsset(TargetScene, ImportAssetOptions.ForceSynchronousImport);
        }
        var scene = EditorSceneManager.OpenScene(TargetScene, OpenSceneMode.Additive);
        try
        {
            var oldManagers = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<UMICalibrationManager>(true)).ToArray();
            var host = oldManagers.FirstOrDefault()?.gameObject;
            foreach (var manager in oldManagers) UnityEngine.Object.DestroyImmediate(manager);
            var managers = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<UMICalibration2Manager>(true)).ToArray();
            if (managers.Length == 0)
            {
                if (host == null) host = new GameObject("UMICalibration2Manager");
                host.name = "UMICalibration2Manager";
                host.AddComponent<UMICalibration2Manager>();
            }
            else
            {
                managers[0].gameObject.name = "UMICalibration2Manager";
                foreach (var duplicate in managers.Skip(1)) UnityEngine.Object.DestroyImmediate(duplicate);
            }
            if (!EditorSceneManager.SaveScene(scene)) throw new InvalidOperationException("Failed to save UMICalibration2");
        }
        finally
        {
            if (scene.IsValid()) EditorSceneManager.CloseScene(scene, true);
        }
        var scenes = new List<EditorBuildSettingsScene>(EditorBuildSettings.scenes);
        var index = scenes.FindIndex(entry => entry.path == TargetScene);
        var buildEntry = new EditorBuildSettingsScene(TargetScene, true);
        if (index >= 0) scenes[index] = buildEntry; else scenes.Add(buildEntry);
        EditorBuildSettings.scenes = scenes.ToArray();
        AssetDatabase.SaveAssets();
        Debug.Log("Prepared copied UMI Calibration2 scene: " + TargetScene);
    }
}
