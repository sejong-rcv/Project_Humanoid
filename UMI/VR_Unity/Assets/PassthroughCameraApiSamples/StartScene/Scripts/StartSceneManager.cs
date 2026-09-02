// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using System;
using System.Collections;
using System.Collections.Generic;
using Meta.XR.Samples;
using PassthroughCameraSamples;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.StartScene
{
    // Create menu of all scenes included in the build.
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class StartSceneManager : MonoBehaviour
    {
        private StartSceneView m_view;
        private StartSceneHoverService m_hoverService;
        private StartSceneHoverService m_robotHoverService;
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

            var selectedRobotId = ResolveSelectedRobotId(robotProfiles);
            var view = StartSceneView.Instance;
            view.BuildMenu(robotProfiles, selectedRobotId, scenes, SelectRobotProfile, LoadScene);
            m_view = view;
            m_hoverService = new StartSceneHoverService(2f);
            m_robotHoverService = new StartSceneHoverService(2f);
            view.Show();
        }

        private void Update()
        {
            if (m_view == null || m_hoverService == null || m_robotHoverService == null)
            {
                return;
            }

            var hasRobotTarget = m_view.TryGetHoveredRobot(out var robotIndex);
            var robotUpdate = m_robotHoverService.Poll(
                hasRobotTarget ? robotIndex : (int?)null,
                Time.unscaledTime);
            m_view.ShowRobotHoverProgress(robotUpdate);
            if (robotUpdate.activated)
            {
                m_view.ActivateHoveredRobot(robotUpdate.sceneIndex.Value);
            }

            var hasTarget = m_view.TryGetHoveredScene(out var sceneIndex);
            var update = m_hoverService.Poll(
                hasTarget ? sceneIndex : (int?)null,
                Time.unscaledTime);
            m_view.ShowSceneHoverProgress(update);
            if (update.activated)
            {
                LoadScene(update.sceneIndex.Value);
            }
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
