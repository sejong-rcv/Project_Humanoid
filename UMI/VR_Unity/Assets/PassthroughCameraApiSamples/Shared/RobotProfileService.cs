using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using UnityEngine.Networking;

namespace PassthroughCameraSamples
{
    internal static class RobotProfileService
    {
        public const string DefaultRobotId = "rcv_worker";
        public const string PlayerPrefsKey = "PassthroughCameraSamples.SelectedRobotProfileId";

        private const string ProfileIndexPath = "RobotProfiles/index.json";
        private const string ProfileDirectoryPath = "RobotProfiles";

        public static string SelectedRobotId
        {
            get
            {
                return PlayerPrefs.GetString(PlayerPrefsKey, DefaultRobotId);
            }
            set
            {
                PlayerPrefs.SetString(
                    PlayerPrefsKey,
                    string.IsNullOrWhiteSpace(value) ? DefaultRobotId : value);
                PlayerPrefs.Save();
            }
        }

        public static IEnumerator LoadSelected(Action<RobotProfile> onLoaded)
        {
            var selectedId = SelectedRobotId;
            RobotProfile selectedProfile = null;
            yield return LoadProfile(selectedId, profile => selectedProfile = profile);

            if (selectedProfile == null && selectedId != DefaultRobotId)
            {
                Debug.LogWarning($"Robot profile '{selectedId}' not found. Falling back to '{DefaultRobotId}'.");
                SelectedRobotId = DefaultRobotId;
                yield return LoadProfile(DefaultRobotId, profile => selectedProfile = profile);
            }

            selectedProfile ??= RobotProfile.Default();
            onLoaded?.Invoke(selectedProfile);
        }

        public static IEnumerator LoadById(string robotId, Action<RobotProfile> onLoaded)
        {
            yield return LoadProfile(robotId, onLoaded);
        }

        public static IEnumerator LoadAvailableProfiles(Action<List<RobotProfile>> onLoaded)
        {
            var profiles = new List<RobotProfile>();
            RobotProfileIndex index = null;
            yield return LoadJson(ProfileIndexPath, text =>
            {
                if (!string.IsNullOrWhiteSpace(text))
                {
                    index = JsonUtility.FromJson<RobotProfileIndex>(text);
                }
            });

            var profileIds = index?.profiles;
            if (profileIds == null || profileIds.Length == 0)
            {
                profileIds = new[] { DefaultRobotId };
            }

            foreach (var profileId in profileIds)
            {
                RobotProfile profile = null;
                yield return LoadProfile(profileId, loaded => profile = loaded);
                if (profile != null)
                {
                    profiles.Add(profile);
                }
            }

            if (profiles.Count == 0)
            {
                profiles.Add(RobotProfile.Default());
            }

            onLoaded?.Invoke(profiles);
        }

        private static IEnumerator LoadProfile(string robotId, Action<RobotProfile> onLoaded)
        {
            if (string.IsNullOrWhiteSpace(robotId))
            {
                onLoaded?.Invoke(null);
                yield break;
            }

            var profilePath = $"{ProfileDirectoryPath}/{robotId}.json";
            yield return LoadJson(profilePath, text =>
            {
                if (string.IsNullOrWhiteSpace(text))
                {
                    onLoaded?.Invoke(null);
                    return;
                }

                try
                {
                    var profile = JsonUtility.FromJson<RobotProfile>(text);
                    onLoaded?.Invoke(profile?.Normalized());
                }
                catch (Exception e)
                {
                    Debug.LogWarning($"Failed to parse robot profile '{profilePath}': {e}");
                    onLoaded?.Invoke(null);
                }
            });
        }

        private static IEnumerator LoadJson(string relativePath, Action<string> onLoaded)
        {
            var path = CombineStreamingPath(Application.streamingAssetsPath, relativePath);
            string text = null;
            if (IsWebPath(path))
            {
                using var request = UnityWebRequest.Get(path);
                yield return request.SendWebRequest();
                if (request.result == UnityWebRequest.Result.Success)
                {
                    text = request.downloadHandler.text;
                }
                else
                {
                    Debug.LogWarning($"Failed to load robot profile data: {path}, {request.error}");
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }
            else
            {
                Debug.LogWarning($"Robot profile data not found: {path}");
            }

            onLoaded?.Invoke(text);
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }
    }

    [Serializable]
    internal sealed class RobotProfileIndex
    {
        public string[] profiles = Array.Empty<string>();
    }

    [Serializable]
    internal sealed class RobotProfile
    {
        public string robot_id;
        public string display_name;
        public string qpos_streaming_relative_path;
        public string urdf_streaming_relative_path;
        public string robot_base_to_right_ee_relative_path;
        public string robot_marker_capture_directory_name;
        public string robot_placement_log_directory_name;
        public string robot_placement_trajectory_directory_name;
        public string robot_root_name;
        public string robot_base_transform_name;
        public string robot_marker_transform_name;
        public string left_robot_base_transform_name;
        public string right_robot_base_transform_name;
        public float visual_ground_offset_meters;
        public bool use_table_marker_only_placement = false;
        public Vector3 table_marker_frame_euler_degrees = Vector3.zero;
        public Vector3 table_marker_to_robot_base_position_meters = Vector3.zero;
        public Quaternion table_marker_to_robot_base_rotation_xyzw = Quaternion.identity;
        public Vector3 right_tcp_to_detected_marker_position_meters;
        public Vector3 right_tcp_to_detected_marker_euler_degrees;

        public string DisplayName => string.IsNullOrWhiteSpace(display_name) ? robot_id : display_name;

        public static RobotProfile Default()
        {
            return new RobotProfile
            {
                robot_id = RobotProfileService.DefaultRobotId,
                display_name = "rcv_worker",
                qpos_streaming_relative_path = "RobotMarkerCalibrationInputs/rcv_worker/robot_qpos.json",
                urdf_streaming_relative_path = "Robots/rcv_worker/rcv_worker.urdf",
                robot_base_to_right_ee_relative_path = "RobotMarkerCalibrationInputs/rcv_worker/T_RobotBase_RightEE.json",
                robot_marker_capture_directory_name = "RobotMarkerCalibrationCaptures/rcv_worker",
                robot_placement_log_directory_name = "RobotPlacementLogs/rcv_worker",
                robot_placement_trajectory_directory_name = "RobotPlacementTrajectories/rcv_worker",
                robot_root_name = "rcv_worker",
                robot_base_transform_name = "base_link",
                robot_marker_transform_name = "right_tcp",
                left_robot_base_transform_name = "arm_base_link",
                right_robot_base_transform_name = "arm_base_link",
                visual_ground_offset_meters = 0f,
                right_tcp_to_detected_marker_position_meters = Vector3.zero,
                right_tcp_to_detected_marker_euler_degrees = new Vector3(0f, -90f, 0f)
            };
        }

        public RobotProfile Normalized()
        {
            var fallback = Default();
            robot_id = ValueOrFallback(robot_id, fallback.robot_id);
            display_name = ValueOrFallback(display_name, robot_id);
            qpos_streaming_relative_path = ValueOrFallback(qpos_streaming_relative_path, fallback.qpos_streaming_relative_path);
            urdf_streaming_relative_path = ValueOrFallback(urdf_streaming_relative_path, fallback.urdf_streaming_relative_path);
            robot_base_to_right_ee_relative_path = ValueOrFallback(robot_base_to_right_ee_relative_path, fallback.robot_base_to_right_ee_relative_path);
            robot_marker_capture_directory_name = ValueOrFallback(robot_marker_capture_directory_name, fallback.robot_marker_capture_directory_name);
            robot_placement_log_directory_name = ValueOrFallback(robot_placement_log_directory_name, fallback.robot_placement_log_directory_name);
            robot_placement_trajectory_directory_name = ValueOrFallback(robot_placement_trajectory_directory_name, fallback.robot_placement_trajectory_directory_name);
            robot_root_name = ValueOrFallback(robot_root_name, fallback.robot_root_name);
            robot_base_transform_name = ValueOrFallback(robot_base_transform_name, fallback.robot_base_transform_name);
            robot_marker_transform_name = ValueOrFallback(robot_marker_transform_name, fallback.robot_marker_transform_name);
            left_robot_base_transform_name = ValueOrFallback(left_robot_base_transform_name, fallback.left_robot_base_transform_name);
            right_robot_base_transform_name = ValueOrFallback(right_robot_base_transform_name, fallback.right_robot_base_transform_name);
            return this;
        }

        public Quaternion RightTcpToDetectedMarkerRotation()
        {
            return Quaternion.Euler(right_tcp_to_detected_marker_euler_degrees);
        }

        public Quaternion TableMarkerToRobotBaseRotation()
        {
            return table_marker_to_robot_base_rotation_xyzw;
        }

        public Quaternion TableMarkerFrameCorrection()
        {
            return Quaternion.Euler(table_marker_frame_euler_degrees);
        }

        private static string ValueOrFallback(string value, string fallback)
        {
            return string.IsNullOrWhiteSpace(value) ? fallback : value;
        }
    }
}
