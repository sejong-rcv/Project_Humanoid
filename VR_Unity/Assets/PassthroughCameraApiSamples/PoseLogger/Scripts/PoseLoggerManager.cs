// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Globalization;
using System.Text;
using Meta.XR;
using Meta.XR.Samples;
using UnityEngine;

namespace PassthroughCameraSamples.PoseLogger
{
    [MetaCodeSample("PassthroughCameraApiSamples-PoseLogger")]
    public class PoseLoggerManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_leftCameraAccess;
        [SerializeField] private PassthroughCameraAccess m_rightCameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private float m_poseLogIntervalSeconds = 0.2f;

        private static readonly ButtonBinding[] s_buttonBindings =
        {
            new("left_x", OVRInput.RawButton.X),
            new("left_y", OVRInput.RawButton.Y),
            new("left_index_trigger", OVRInput.RawButton.LIndexTrigger),
            new("left_hand_trigger", OVRInput.RawButton.LHandTrigger),
            new("left_thumbstick", OVRInput.RawButton.LThumbstick),
            new("right_a", OVRInput.RawButton.A),
            new("right_b", OVRInput.RawButton.B),
            new("right_index_trigger", OVRInput.RawButton.RIndexTrigger),
            new("right_hand_trigger", OVRInput.RawButton.RHandTrigger),
            new("right_thumbstick", OVRInput.RawButton.RThumbstick),
            new("menu", OVRInput.RawButton.Start)
        };

        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private float m_nextPoseLogTime;
        private int m_poseSampleIndex;
        private TextMesh m_statusText;

        private void Awake()
        {
            m_head = FindTransform("CenterEyeAnchor");
            m_leftController = FindTransform("LeftControllerAnchor");
            m_rightController = FindTransform("RightControllerAnchor");
            m_leftCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Left, m_leftCameraAccess);
            m_rightCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Right, m_rightCameraAccess);
            CreateStatusText();
            Debug.Log("POSE_LOG PoseLogger started. Filter adb logcat for POSE_LOG or POSE_EVENT.");
        }

        private void Update()
        {
            LogControllerEvents();

            if (Time.unscaledTime < m_nextPoseLogTime)
            {
                return;
            }

            m_nextPoseLogTime = Time.unscaledTime + Mathf.Max(0.02f, m_poseLogIntervalSeconds);
            LogPoses();
        }

        private static Transform FindTransform(string objectName)
        {
            var go = GameObject.Find(objectName);
            return go == null ? null : go.transform;
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType position, PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                configured.CameraPosition = position;
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == position)
                {
                    return cameraAccess;
                }
            }

            var go = new GameObject($"PoseLogger{position}CameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            created.CameraPosition = position;
            created.RequestedResolution = m_requestedResolution;
            created.MaxFramerate = m_maxFramerate;
            created.enabled = true;
            go.SetActive(true);
            return created;
        }

        private void LogControllerEvents()
        {
            foreach (var binding in s_buttonBindings)
            {
                if (OVRInput.GetDown(binding.Button))
                {
                    Debug.Log($"POSE_EVENT button={binding.Name} action=down unity_time={FormatFloat(Time.time)}");
                }

                if (OVRInput.GetUp(binding.Button))
                {
                    Debug.Log($"POSE_EVENT button={binding.Name} action=up unity_time={FormatFloat(Time.time)}");
                }
            }
        }

        private void LogPoses()
        {
            m_poseSampleIndex++;
            var sb = new StringBuilder(1024);
            sb.Append("POSE_LOG ");
            sb.Append("sample=").Append(m_poseSampleIndex.ToString(CultureInfo.InvariantCulture));
            sb.Append(" unity_time=").Append(FormatFloat(Time.time));
            AppendTransformPose(sb, "head", m_head);
            AppendTransformPose(sb, "left_controller", m_leftController);
            AppendTransformPose(sb, "right_controller", m_rightController);
            AppendCameraPose(sb, "left_camera", m_leftCameraAccess);
            AppendCameraPose(sb, "right_camera", m_rightCameraAccess);
            Debug.Log(sb.ToString());
        }

        private static void AppendTransformPose(StringBuilder sb, string label, Transform transform)
        {
            if (transform == null)
            {
                sb.Append(' ').Append(label).Append(".valid=0");
                return;
            }

            AppendPose(sb, label, transform.position, transform.rotation, true);
        }

        private static void AppendCameraPose(StringBuilder sb, string label, PassthroughCameraAccess cameraAccess)
        {
            if (cameraAccess == null || !cameraAccess.enabled || !cameraAccess.IsPlaying)
            {
                sb.Append(' ').Append(label).Append(".valid=0");
                return;
            }

            var pose = cameraAccess.GetCameraPose();
            AppendPose(sb, label, pose.position, pose.rotation, true);
        }

        private static void AppendPose(StringBuilder sb, string label, Vector3 position, Quaternion rotation, bool valid)
        {
            sb.Append(' ').Append(label).Append(".valid=").Append(valid ? "1" : "0");
            sb.Append(' ').Append(label).Append(".pos=(");
            AppendVector3(sb, position);
            sb.Append(')');
            sb.Append(' ').Append(label).Append(".quat_xyzw=(");
            AppendQuaternion(sb, rotation);
            sb.Append(')');
        }

        private static void AppendVector3(StringBuilder sb, Vector3 value)
        {
            sb.Append(FormatFloat(value.x)).Append(',');
            sb.Append(FormatFloat(value.y)).Append(',');
            sb.Append(FormatFloat(value.z));
        }

        private static void AppendQuaternion(StringBuilder sb, Quaternion value)
        {
            sb.Append(FormatFloat(value.x)).Append(',');
            sb.Append(FormatFloat(value.y)).Append(',');
            sb.Append(FormatFloat(value.z)).Append(',');
            sb.Append(FormatFloat(value.w));
        }

        private static string FormatFloat(float value)
        {
            return value.ToString("F6", CultureInfo.InvariantCulture);
        }

        private void CreateStatusText()
        {
            if (m_head == null)
            {
                return;
            }

            var go = new GameObject("PoseLoggerStatusText");
            go.transform.SetParent(m_head, false);
            go.transform.localPosition = new Vector3(0f, -0.22f, 1.1f);
            go.transform.localRotation = Quaternion.identity;
            go.transform.localScale = Vector3.one * 0.01f;

            m_statusText = go.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 48;
            m_statusText.color = Color.green;
            m_statusText.text = "Logging poses";
        }

        private readonly struct ButtonBinding
        {
            public ButtonBinding(string name, OVRInput.RawButton button)
            {
                Name = name;
                Button = button;
            }

            public string Name { get; }
            public OVRInput.RawButton Button { get; }
        }
    }
}
