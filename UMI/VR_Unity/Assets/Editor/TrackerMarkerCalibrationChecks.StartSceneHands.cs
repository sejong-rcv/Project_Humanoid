using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using PassthroughCameraSamples.StartScene;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.SceneManagement;
using UnityEngine.UI;
using Object = UnityEngine.Object;

public static partial class TrackerMarkerCalibrationChecks
{
    private static partial void CheckStartSceneHandSelection()
    {
        var orderMethod = typeof(StartSceneManager).GetMethod("OrderSceneMenu",
            BindingFlags.Static | BindingFlags.NonPublic);
        Require(orderMethod != null, "StartScene exposes its requested scene-menu ordering");
        var unorderedScenes = new[]
        {
            Tuple.Create(4, CalibrationScene),
            Tuple.Create(5, UmiEeCalibrationScene),
            Tuple.Create(2, TrajectorySendScene),
            Tuple.Create(1, AlignmentScene),
            Tuple.Create(3, UmiCalibration1TrimScene)
        };
        var orderedScenes = (IReadOnlyList<Tuple<int, string>>)orderMethod.Invoke(null,
            new object[] { unorderedScenes });
        Require(orderedScenes.Select(scene => Path.GetFileNameWithoutExtension(scene.Item2)).SequenceEqual(
                new[]
                {
                    "Coordinate Calibration", "Trajectory Send", "UMI Calibration1 Trim",
                    "MarkerBoard Calibration", "UMI-EE Marker Calibration"
                }),
            "StartScene prioritizes Coordinate, Trajectory, UMI trim, then MarkerBoard without dropping other scenes");

        var hoverType = typeof(StartSceneHoverUpdate).Assembly.GetType(
            "PassthroughCameraSamples.StartScene.StartSceneHoverService");
        var poll = hoverType?.GetMethod("Poll", BindingFlags.Instance | BindingFlags.Public);
        Require(hoverType != null && poll != null, "StartScene exposes its hover-selection contract");

        var handHover = Activator.CreateInstance(hoverType, 2f);
        poll.Invoke(handHover, new object[] { 3, 0f, false });
        var heldHandHover = (StartSceneHoverUpdate)poll.Invoke(handHover, new object[] { 3, 3f, false });
        Require(!heldHandHover.activated && heldHandHover.sceneIndex == 3,
            "StartScene hand aim waits for an index pinch instead of auto-loading after dwell");

        var controllerHover = Activator.CreateInstance(hoverType, 2f);
        poll.Invoke(controllerHover, new object[] { 4, 0f, true });
        var heldControllerHover = (StartSceneHoverUpdate)poll.Invoke(
            controllerHover, new object[] { 4, 2.01f, true });
        Require(heldControllerHover.activated && heldControllerHover.sceneIndex == 4,
            "StartScene controller hover dwell remains unchanged");

        var managerSource = File.ReadAllText(
            "Assets/PassthroughCameraApiSamples/StartScene/Scripts/StartSceneManager.cs");
        Require(managerSource.Contains("new TrackerMarkerHandInput(head)") &&
                managerSource.Contains("m_hands.LeftPressed") &&
                managerSource.Contains("m_hands.RightPressed") &&
                managerSource.Contains("m_view.SetHandPointer"),
            "StartScene routes tracked-hand aim rays and index-pinch edges to menu selection");

        var scene = EditorSceneManager.OpenPreviewScene(
            "Assets/PassthroughCameraApiSamples/StartScene/StartScene.unity");
        Transform hand = null;
        try
        {
            StartSceneView.Instance = null;
            var view = scene.GetRootGameObjects().SelectMany(root =>
                root.GetComponentsInChildren<StartSceneView>(true)).Single();
            var head = FindHead(scene);
            var helpers = Object.Instantiate(AssetDatabase.LoadAssetAtPath<GameObject>(
                "Assets/PassthroughCameraApiSamples/StartScene/Prefabs/UIHelpers.prefab"));
            SceneManager.MoveGameObjectToScene(helpers, scene);
            Set(view, "m_uiHelpersToInstantiate", null);
            view.Awake();
            GetMethod(view, "BuildMenu").Invoke(view, new object[]
            {
                null, null,
                orderedScenes,
                null, (Action<int>)(_ => { })
            });
            view.Show();

            var sceneLabels = view.GetComponentsInChildren<Text>(true).Select(label => label.text).ToArray();
            Require(new[]
                {
                    "Coordinate Calibration", "Trajectory Send", "UMI Calibration1 Trim",
                    "MarkerBoard Calibration", "UMI-EE Marker Calibration"
                }.All(name => sceneLabels.Contains(name)),
                "StartScene shows the four requested entries and preserves the remaining enabled scene");

            hand = new GameObject("StartSceneHandPreview").transform;
            SceneManager.MoveGameObjectToScene(hand.gameObject, scene);
            hand.SetPositionAndRotation(head.position + head.right * 0.12f, head.rotation);
            var pointer = helpers.GetComponentInChildren<LaserPointer>(true);
            Set(view, "m_lp", pointer);
            Require(pointer != null, "StartScene creates its laser-pointer helper");
            view.SetHandPointer(hand);
            GetMethod(pointer, "Awake").Invoke(pointer, null);
            GetMethod(pointer, "LateUpdate").Invoke(pointer, null);
            var ray = pointer.GetComponent<LineRenderer>();
            Require(ray.enabled && pointer.CursorVisual.activeSelf &&
                    Get<Transform>(pointer, "m_pointerOverride") == hand,
                "StartScene renders its visible ray from the tracked hand aim pose");
            Require(view.GetComponentsInChildren<Text>(true).Any(label =>
                    label.text.Contains("Hands: point + index pinch")),
                "StartScene menu visibly explains the hand index-pinch action");
            Capture(scene, head, "startscene_hand_menu");
        }
        finally
        {
            if (hand != null) Object.DestroyImmediate(hand.gameObject);
            StartSceneView.Instance = null;
            if (scene.IsValid()) EditorSceneManager.ClosePreviewScene(scene);
        }
    }

    private static MethodInfo GetMethod(object target, string name) => target.GetType().GetMethod(
        name, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
}
