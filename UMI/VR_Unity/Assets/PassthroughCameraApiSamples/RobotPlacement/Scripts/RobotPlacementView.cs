// Copyright (c) Meta Platforms, Inc. and affiliates.

using UnityEngine;

namespace PassthroughCameraSamples.RobotPlacement
{
    internal sealed class RobotPlacementView
    {
        private readonly Transform m_head;
        private readonly Vector3 m_statusLocalPosition;
        private readonly float m_axisLengthMeters;

        private TextMesh m_statusText;
        private LineRenderer[] m_tableMarkerAxes;
        private LineRenderer[] m_robotMarkerAxes;
        private LineRenderer[] m_robotBaseAxes;

        public RobotPlacementView(
            Transform head,
            Vector3 statusLocalPosition,
            float axisLengthMeters)
        {
            m_head = head;
            m_statusLocalPosition = statusLocalPosition;
            m_axisLengthMeters = axisLengthMeters;

            CreateStatusText();
        }

        public void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }
        }

        public void UpdateTableMarkerAxes(PoseValue pose)
        {
            m_tableMarkerAxes ??= CreatePoseAxes("TableMarker");
            SetPoseAxes(m_tableMarkerAxes, pose);
        }

        public void UpdateRobotMarkerAxes(PoseValue pose)
        {
            m_robotMarkerAxes ??= CreatePoseAxes("RobotMarker");
            SetPoseAxes(m_robotMarkerAxes, pose);
        }

        public void UpdateRobotBaseAxes(PoseValue pose)
        {
            m_robotBaseAxes ??= CreatePoseAxes("RobotBase");
            SetPoseAxes(m_robotBaseAxes, pose);
        }

        private void CreateStatusText()
        {
            var root = new GameObject("RobotPlacementStatus");
            if (m_head != null)
            {
                root.transform.SetParent(m_head, false);
                root.transform.localPosition = m_statusLocalPosition;
                root.transform.localRotation = Quaternion.identity;
            }
            else
            {
                root.transform.position = new Vector3(0f, 1.4f, 1.2f);
            }

            m_statusText = root.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.012f;
            m_statusText.color = Color.green;
        }

        private LineRenderer[] CreatePoseAxes(string name)
        {
            return new[]
            {
                CreateAxis($"{name} +X", Color.red),
                CreateAxis($"{name} +Y", Color.green),
                CreateAxis($"{name} +Z", Color.blue)
            };
        }

        private void SetPoseAxes(LineRenderer[] axes, PoseValue pose)
        {
            if (axes == null || axes.Length < 3)
            {
                return;
            }

            SetAxis(axes[0], pose.position, pose.position + pose.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(axes[1], pose.position, pose.position + pose.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(axes[2], pose.position, pose.position + pose.rotation * Vector3.forward * m_axisLengthMeters);
        }

        private static LineRenderer CreateAxis(string name, Color color)
        {
            var lineGo = new GameObject(name);
            var line = lineGo.AddComponent<LineRenderer>();
            line.material = CreateMaterial(color);
            line.widthMultiplier = 0.01f;
            line.useWorldSpace = true;
            line.positionCount = 2;
            return line;
        }

        private static void SetAxis(LineRenderer line, Vector3 start, Vector3 end)
        {
            if (line == null)
            {
                return;
            }

            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private static Material CreateMaterial(Color color)
        {
            var material = new Material(FindDefaultShader());
            material.color = color;
            return material;
        }

        private static Shader FindDefaultShader()
        {
            return Shader.Find("Standard") ??
                   Shader.Find("Universal Render Pipeline/Lit") ??
                   Shader.Find("Sprites/Default");
        }
    }
}
