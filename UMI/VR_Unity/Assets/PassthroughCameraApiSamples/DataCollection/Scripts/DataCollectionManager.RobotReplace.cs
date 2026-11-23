using System;
using System.IO;
using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.RealTrajectorySend;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    public sealed partial class DataCollectionManager
    {
        private DataCollectionRobotReplace m_robotReplace;
        private Collider m_robotReplaceButtonCollider;
        private Renderer m_robotReplaceButtonRenderer;
        private TextMesh m_robotReplaceButtonText;
        private float m_robotReplaceHoverStartedAt = -1f;
        private bool m_robotReplaceHoverConsumed;
        private string m_robotReplaceFeedback;

        private void UpdateRobotReplaceHover()
        {
            if (m_robotReplaceButtonCollider == null) return;
            var left = IsHovering(m_leftRaySource, m_robotReplaceButtonCollider);
            var right = IsHovering(m_rightRaySource, m_robotReplaceButtonCollider);
            if (!left && !right)
            {
                m_robotReplaceHoverStartedAt = -1f;
                m_robotReplaceHoverConsumed = false;
                SetRobotReplaceButtonVisual(false, 0f);
                return;
            }
            if (m_robotReplaceHoverStartedAt < 0f) m_robotReplaceHoverStartedAt = Time.unscaledTime;
            var elapsed = Time.unscaledTime - m_robotReplaceHoverStartedAt;
            var clicked = left && m_leftSelectPressed || right && m_rightSelectPressed;
            if (!m_robotReplaceHoverConsumed && (clicked || elapsed >= HoverSeconds))
            {
                m_robotReplaceHoverConsumed = true;
                ToggleRobotReplace();
            }
            SetRobotReplaceButtonVisual(true, elapsed);
        }

        private void ToggleRobotReplace()
        {
            m_robotReplaceFeedback = null;
            if (!m_ready || m_robotReplace == null)
            {
                m_robotReplaceFeedback = "Wait for robot";
                return;
            }
            if (!m_robotReplace.IsEnabled)
            {
                m_robotReplace.Start();
                return;
            }
            if (!m_robotPlaced || !CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment))
            {
                m_robotReplaceFeedback = "Calibration required";
                return;
            }
            try
            {
                m_robotReplace.SaveAndStop(alignment.WorldMarker,
                    new Pose(m_robotPelvis.position, m_robotPelvis.rotation), m_pelvisHeightTrimMeters);
                m_currentWorldMarker = alignment.WorldMarker;
                m_robotPlacementAdjustment?.Initialize(PlacementPose(m_defaultWorldPelvis),
                    PlacementPose(new PoseValue(m_robotPelvis.position, m_robotPelvis.rotation)));
                m_robotPlacementStatus = "robot placement: Goal marker offset SAVED";
                m_robotReplaceFeedback = "Saved";
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is ArgumentException)
            {
                m_robotReplaceFeedback = "Save failed";
                m_robotPlacementStatus = "robot placement: save failed (" + error.GetType().Name + ")";
            }
        }

        private void SetRobotReplaceButtonVisual(bool hovering, float elapsed)
        {
            if (m_robotReplaceButtonRenderer == null || m_robotReplaceButtonText == null) return;
            var enabled = m_robotReplace?.IsEnabled == true;
            m_robotReplaceButtonRenderer.material.color = hovering ? Color.cyan :
                enabled ? new Color(0.10f, 0.45f, 0.32f) : new Color(0.10f, 0.18f, 0.26f);
            var detail = m_robotReplaceFeedback ?? (enabled && !m_robotReplace.HasGoal ? "Waiting for Goal" : null);
            var label = enabled ? "Robot Replace: ON" : "Robot Replace: OFF";
            if (hovering && !m_robotReplaceHoverConsumed)
                label += $"\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0";
            else if (detail != null) label += "\n" + detail;
            m_robotReplaceButtonText.text = label;
        }
    }
}
