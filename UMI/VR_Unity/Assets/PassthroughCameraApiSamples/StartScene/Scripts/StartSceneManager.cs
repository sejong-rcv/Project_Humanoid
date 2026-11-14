// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using System;
using System.Collections;
using System.Collections.Generic;
using Meta.XR.Samples;
using PassthroughCameraSamples;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.StartScene
{
    // Create menu of all scenes included in the build.
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class StartSceneManager : MonoBehaviour
    {
        private static readonly string[] SceneMenuOrder =
        {
            "MarkerBoard Calibration", "Coordinate Calibration", "UMI Calibration Trim",
            "UMI Marker Calibration", "Data Collection"
        };

        private StartSceneView m_view;
        private StartSceneHoverService m_hoverService;
        private StartSceneHoverService m_robotHoverService;
        private OVRCameraRig m_rig;
        private MarkerBoardCalibrationHandInput m_hands;
        private bool m_isLoading;

        private IEnumerator Start()
        {
            List<RobotProfile> robotProfiles = null;
            yield return RobotProfileService.LoadAvailableProfiles(profiles => robotProfiles = profiles);

            var scenes = new List<Tuple<int, string>>();
            var n = UnityEngine.SceneManagement.SceneManager.sceneCountInBuildSettings;
            for (var sceneIndex = 1; sceneIndex < n; ++sceneIndex)
            {
                var path = UnityEngine.SceneManagement.SceneUtility.GetScenePathByBuildIndex(sceneIndex);
                scenes.Add(new Tuple<int, string>(sceneIndex, path));
            }

            scenes = OrderSceneMenu(scenes);
            var selectedRobotId = ResolveSelectedRobotId(robotProfiles);
            var view = StartSceneView.Instance;
            view.BuildMenu(robotProfiles, selectedRobotId, scenes, SelectRobotProfile, LoadScene);
            m_view = view;
            m_hoverService = new StartSceneHoverService(2f);
            m_robotHoverService = new StartSceneHoverService(2f);
            m_rig = FindFirstObjectByType<OVRCameraRig>();
            var head = m_rig != null ? m_rig.centerEyeAnchor : null;
            head ??= GameObject.Find("CenterEyeAnchor")?.transform;
            if (head != null) m_hands = new MarkerBoardCalibrationHandInput(head);
            view.Show();
        }

        private void Update()
        {
            if (m_view == null || m_hoverService == null || m_robotHoverService == null)
            {
                return;
            }

            var headTracked = OVRPlugin.GetNodePositionTracked(OVRPlugin.Node.Head) &&
                OVRPlugin.GetNodeOrientationTracked(OVRPlugin.Node.Head) && OVRManager.hasVrFocus;
            m_hands?.Update(headTracked);
            var leftUsesHand = !ControllerTracked(OVRInput.Controller.LTouch) && m_hands?.Left != null;
            var rightUsesHand = !ControllerTracked(OVRInput.Controller.RTouch) && m_hands?.Right != null;
            var leftPointer = leftUsesHand ? m_hands.Left : m_rig?.leftHandAnchor;
            var rightPointer = rightUsesHand ? m_hands.Right : m_rig?.rightHandAnchor;
            m_view.SetHandPointer(rightUsesHand ? rightPointer : leftUsesHand ? leftPointer : null);

            var hasRightRobot = m_view.TryGetHoveredRobot(rightPointer, out var rightRobotIndex);
            var hasLeftRobot = m_view.TryGetHoveredRobot(leftPointer, out var leftRobotIndex);
            var hasRobotTarget = hasRightRobot || hasLeftRobot;
            var robotIndex = hasRightRobot ? rightRobotIndex : leftRobotIndex;
            var robotHandHover = hasRightRobot ? rightUsesHand : hasLeftRobot && leftUsesHand;
            var robotPressed = (hasRightRobot && rightUsesHand && m_hands.RightPressed) ||
                               (hasLeftRobot && leftUsesHand && m_hands.LeftPressed);
            var robotUpdate = m_robotHoverService.Poll(
                hasRobotTarget ? robotIndex : (int?)null,
                Time.unscaledTime,
                !robotHandHover);
            m_view.ShowRobotHoverProgress(robotUpdate);
            if (robotPressed)
            {
                m_robotHoverService.Reset();
                m_view.ActivateHoveredRobot(robotIndex);
            }
            else if (robotUpdate.activated)
            {
                m_view.ActivateHoveredRobot(robotUpdate.sceneIndex.Value);
            }

            var hasRightScene = m_view.TryGetHoveredScene(rightPointer, out var rightSceneIndex);
            var hasLeftScene = m_view.TryGetHoveredScene(leftPointer, out var leftSceneIndex);
            var hasTarget = hasRightScene || hasLeftScene;
            var sceneIndex = hasRightScene ? rightSceneIndex : leftSceneIndex;
            var sceneHandHover = hasRightScene ? rightUsesHand : hasLeftScene && leftUsesHand;
            var scenePressed = (hasRightScene && rightUsesHand && m_hands.RightPressed) ||
                               (hasLeftScene && leftUsesHand && m_hands.LeftPressed);
            var update = m_hoverService.Poll(
                hasTarget ? sceneIndex : (int?)null,
                Time.unscaledTime,
                !sceneHandHover);
            m_view.ShowSceneHoverProgress(update);
            if (!robotPressed && scenePressed)
            {
                m_hoverService.Reset();
                LoadScene(sceneIndex);
            }
            else if (update.activated)
            {
                LoadScene(update.sceneIndex.Value);
            }
        }

        private static bool ControllerTracked(OVRInput.Controller controller)
        {
            return OVRInput.IsControllerConnected(controller) &&
                OVRInput.GetControllerPositionTracked(controller) &&
                OVRInput.GetControllerOrientationTracked(controller);
        }

        private static List<Tuple<int, string>> OrderSceneMenu(IReadOnlyList<Tuple<int, string>> scenes)
        {
            var ordered = scenes == null ? new List<Tuple<int, string>>() : new List<Tuple<int, string>>(scenes);
            ordered.Sort((left, right) =>
            {
                var priority = ScenePriority(left.Item2).CompareTo(ScenePriority(right.Item2));
                return priority != 0 ? priority : left.Item1.CompareTo(right.Item1);
            });
            return ordered;
        }

        private static int ScenePriority(string path)
        {
            var name = System.IO.Path.GetFileNameWithoutExtension(path);
            for (var index = 0; index < SceneMenuOrder.Length; ++index)
            {
                if (name == SceneMenuOrder[index]) return index;
            }
            return SceneMenuOrder.Length;
        }

        private void OnDestroy()
        {
            m_view?.SetHandPointer(null);
            m_hands?.Dispose();
        }

        private static string ResolveSelectedRobotId(IReadOnlyList<RobotProfile> robotProfiles)
        {
            if (robotProfiles == null || robotProfiles.Count == 0)
            {
                return null;
            }

            var selectedRobotId = RobotProfileService.SelectedRobotId;
            var hasSelectedProfile = false;
            foreach (var profile in robotProfiles)
            {
                hasSelectedProfile |= profile.robot_id == selectedRobotId;
            }

            if (!hasSelectedProfile)
            {
                selectedRobotId = robotProfiles[0].robot_id;
                RobotProfileService.SelectedRobotId = selectedRobotId;
            }

            return selectedRobotId;
        }

        private static void SelectRobotProfile(string robotId)
        {
            RobotProfileService.SelectedRobotId = robotId;
            Debug.Log($"Selected robot profile: {robotId}");
        }

        private void LoadScene(int idx)
        {
            if (m_isLoading)
            {
                return;
            }

            StartCoroutine(LoadSceneAsync(idx));
        }

        private IEnumerator LoadSceneAsync(int idx)
        {
            m_isLoading = true;
            var scenePath = SceneUtility.GetScenePathByBuildIndex(idx);
            m_view.ShowLoading($"Loading {System.IO.Path.GetFileNameWithoutExtension(scenePath)}...");
            Debug.Log("Load scene: " + idx);

            // Let Unity render the status before the target scene begins loading.
            yield return null;
            yield return SceneManager.LoadSceneAsync(idx);
        }
    }
}
