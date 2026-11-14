using System;
using PassthroughCameraSamples.DataCollection;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingVisualization : IDisposable
    {
        private readonly ViveTrackerVisualization m_trackers;
        private readonly GameObject m_axesRoot;
        private readonly Material m_material;
        private readonly Transform m_left;
        private readonly Transform m_right;

        public UmiRecordingVisualization(Transform owner, Transform head)
        {
            m_trackers = new ViveTrackerVisualization(owner, head);
            m_axesRoot = new GameObject("UmiRecordingEeAxes");
            m_axesRoot.transform.SetParent(owner, false);
            m_material = new Material(Resources.Load<Shader>("ViveTracker/ViveTrackerPreview"));
            m_material.SetFloat("_Shading", 0f);
            m_left = CreateAxes("LeftEE");
            m_right = CreateAxes("RightEE");
        }

        public void UpdateTrackers(ViveTrackerStatusFrame frame, Pose? worldFromSteamVr)
        {
            m_trackers.Update(frame, worldFromSteamVr, true);
            m_trackers.SetLabelsVisible(false);
        }

        public void UpdateEe(Pose? left, Pose? right)
        {
            UpdatePose(m_left, left);
            UpdatePose(m_right, right);
        }

        private Transform CreateAxes(string name)
        {
            var root = new GameObject(name).transform;
            root.SetParent(m_axesRoot.transform, false);
            var directions = new[] { Vector3.right, Vector3.up, Vector3.forward };
            var colors = new[] { Color.red, Color.green, Color.blue };
            var names = new[] { "+X", "+Y", "+Z" };
            for (var i = 0; i < 3; i++)
            {
                var line = new GameObject(names[i]).AddComponent<LineRenderer>();
                line.transform.SetParent(root, false);
                line.sharedMaterial = m_material;
                line.useWorldSpace = false;
                line.positionCount = 2;
                line.SetPosition(0, Vector3.zero);
                line.SetPosition(1, directions[i] * 0.14f);
                line.widthMultiplier = 0.012f;
                line.startColor = line.endColor = colors[i];
            }
            root.gameObject.SetActive(false);
            return root;
        }

        private static void UpdatePose(Transform target, Pose? pose)
        {
            target.gameObject.SetActive(pose.HasValue);
            if (pose.HasValue) target.SetPositionAndRotation(pose.Value.position, pose.Value.rotation);
        }

        public void Dispose()
        {
            m_trackers.Dispose();
            if (Application.isPlaying)
            {
                UnityEngine.Object.Destroy(m_axesRoot);
                UnityEngine.Object.Destroy(m_material);
            }
            else
            {
                UnityEngine.Object.DestroyImmediate(m_axesRoot);
                UnityEngine.Object.DestroyImmediate(m_material);
            }
        }
    }
}
