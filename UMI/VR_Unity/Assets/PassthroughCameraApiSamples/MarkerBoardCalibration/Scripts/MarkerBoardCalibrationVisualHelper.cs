using System;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public sealed class MarkerBoardCalibrationVisualHelper : IDisposable
    {
        private readonly Transform m_axis;
        private readonly Material m_material;

        public MarkerBoardCalibrationVisualHelper(Transform owner, string name = "DetectedMarkerAxes")
        {
            m_axis = new GameObject(name).transform;
            m_axis.SetParent(owner, false);
            m_material = new Material(Resources.Load<Shader>("ViveTracker/ViveTrackerPreview"));
            m_material.SetFloat("_Shading", 0f);
            var colors = new[] { Color.red, Color.green, Color.blue };
            var directions = new[] { Vector3.right, Vector3.up, Vector3.forward };
            var names = new[] { "+X", "+Y", "+Z" };
            for (var i = 0; i < 3; i++)
            {
                var line = new GameObject(names[i]).AddComponent<LineRenderer>();
                line.transform.SetParent(m_axis, false);
                line.sharedMaterial = m_material;
                line.useWorldSpace = false;
                line.startColor = line.endColor = colors[i];
                line.widthMultiplier = 0.004f;
                line.positionCount = 2;
                line.SetPosition(0, Vector3.zero);
                line.SetPosition(1, directions[i] * 0.10f);
            }
            m_axis.gameObject.SetActive(false);
        }

        public void Update(Pose? pose)
        {
            m_axis.gameObject.SetActive(pose.HasValue);
            if (pose.HasValue) m_axis.SetPositionAndRotation(pose.Value.position, pose.Value.rotation);
        }

        public void Dispose()
        {
            if (Application.isPlaying)
            {
                UnityEngine.Object.Destroy(m_axis.gameObject);
                UnityEngine.Object.Destroy(m_material);
            }
            else
            {
                UnityEngine.Object.DestroyImmediate(m_axis.gameObject);
                UnityEngine.Object.DestroyImmediate(m_material);
            }
        }
    }
}
