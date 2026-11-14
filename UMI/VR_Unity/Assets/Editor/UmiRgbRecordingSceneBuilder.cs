using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Meta.XR;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.UMIRgbRecording;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;

public static class UmiRgbRecordingSceneBuilder
{
    public const string ScenePath = "Assets/PassthroughCameraApiSamples/UMIRgbRecording/UMI RGB Recording.unity";
    private const string Template = "Assets/PassthroughCameraApiSamples/HmdViveCalibration/HmdViveCalibration.unity";

    [MenuItem("Tools/UMI RGB Recording/Prepare Scene")]
    public static void PrepareScene()
    {
        if (!File.Exists(ScenePath))
        {
            var scene = EditorSceneManager.OpenScene(Template, OpenSceneMode.Additive);
            try
            {
                foreach (var manager in scene.GetRootGameObjects().SelectMany(root =>
                             root.GetComponentsInChildren<HmdViveCalibrationManager>(true)))
                    UnityEngine.Object.DestroyImmediate(manager.gameObject);
                foreach (var camera in scene.GetRootGameObjects().SelectMany(root =>
                             root.GetComponentsInChildren<PassthroughCameraAccess>(true)))
                    UnityEngine.Object.DestroyImmediate(camera);
                var host = new GameObject("UmiRgbRecordingManager");
                SceneManager.MoveGameObjectToScene(host, scene);
                host.AddComponent<UmiRgbRecordingManager>();
                foreach (var manager in scene.GetRootGameObjects().SelectMany(root =>
                             root.GetComponentsInChildren<OVRManager>(true)))
                {
                    var serialized = new SerializedObject(manager);
                    serialized.FindProperty("requestPassthroughCameraAccessPermissionOnStartup").boolValue = true;
                    serialized.ApplyModifiedPropertiesWithoutUndo();
                }
                if (!EditorSceneManager.SaveScene(scene, ScenePath, true))
                    throw new IOException("Failed to save UMI RGB Recording scene");
            }
            finally { EditorSceneManager.CloseScene(scene, true); }
        }
        var entries = new List<EditorBuildSettingsScene>(EditorBuildSettings.scenes);
        var existing = entries.FindIndex(entry => entry.path == ScenePath);
        var enabled = new EditorBuildSettingsScene(ScenePath, true);
        if (existing < 0) entries.Add(enabled); else entries[existing] = enabled;
        EditorBuildSettings.scenes = entries.ToArray();
        AssetDatabase.SaveAssets();
    }
}
