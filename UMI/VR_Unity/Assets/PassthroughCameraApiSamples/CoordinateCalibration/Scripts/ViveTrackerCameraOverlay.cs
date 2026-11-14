using System;
using System.Collections.Generic;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.CoordinateCalibration
{
    public sealed class ViveTrackerCameraOverlay : IDisposable
    {
        private static readonly Vector3 RenderOrigin = new Vector3(10000f, 10000f, 10000f);
        private const float NearClip = 0.02f;
        private const float FarClip = 20f;
        private const int MaximumTextureWidth = 1024;

        private readonly GameObject m_root;
        private readonly Camera m_camera;
        private readonly ViveTrackerVisualization m_visualization;
        private readonly LineRenderer[] m_leftEeAxes;
        private readonly LineRenderer[] m_rightEeAxes;
        private RenderTexture m_texture;

        public Texture Texture { get; private set; }

        public ViveTrackerCameraOverlay(Transform owner)
        {
            m_root = new GameObject("VIVE Raw Camera Overlay");
            m_root.transform.SetParent(owner, false);
            m_camera = new GameObject("VIVE Raw Camera Overlay Camera").AddComponent<Camera>();
            m_camera.transform.SetParent(m_root.transform, false);
            m_camera.scene = owner.gameObject.scene;
            m_camera.transform.SetPositionAndRotation(RenderOrigin, Quaternion.identity);
            m_camera.enabled = false;
            m_camera.clearFlags = CameraClearFlags.SolidColor;
            m_camera.backgroundColor = Color.clear;
            m_camera.nearClipPlane = NearClip;
            m_camera.farClipPlane = FarClip;
            m_camera.allowHDR = false;
            m_camera.allowMSAA = false;
            m_camera.useOcclusionCulling = false;
            m_camera.stereoTargetEye = StereoTargetEyeMask.None;
            m_visualization = new ViveTrackerVisualization(m_root.transform, m_camera.transform);
            m_leftEeAxes = CreateAxes("Raw Camera UMI EE Left");
            m_rightEeAxes = CreateAxes("Raw Camera UMI EE Right");
        }

        public void Update(ViveTrackerStatusFrame frame, Pose? worldFromSteamVr,
            MarkerBoardCalibrationCameraProjection projection, bool visible)
        {
            Update(frame, worldFromSteamVr, projection, visible, null, null);
        }

        public void Update(ViveTrackerStatusFrame frame, Pose? worldFromSteamVr,
            MarkerBoardCalibrationCameraProjection projection, bool visible, Pose? leftEe, Pose? rightEe,
            IReadOnlyCollection<string> includedRoles = null)
        {
            if (!visible || frame == null || !worldFromSteamVr.HasValue ||
                projection.Resolution.x <= 0 || projection.Resolution.y <= 0)
            {
                Hide();
                return;
            }

            EnsureTexture(projection.Resolution);
            var cameraFromWorld = Inverse(projection.WorldCamera);
            var isolatedFromWorld = new Pose(RenderOrigin, Quaternion.identity);
            var isolatedFromSteamVr = Compose(isolatedFromWorld,
                Compose(cameraFromWorld, worldFromSteamVr.Value));
            m_visualization.Update(frame, isolatedFromSteamVr, true, includedRoles);
            m_visualization.SetLabelsVisible(false);
            var isolatedFromQuestWorld = Compose(isolatedFromWorld, cameraFromWorld);
            UpdateAxes(m_leftEeAxes, leftEe.HasValue
                ? Compose(isolatedFromQuestWorld, leftEe.Value) : (Pose?)null);
            UpdateAxes(m_rightEeAxes, rightEe.HasValue
                ? Compose(isolatedFromQuestWorld, rightEe.Value) : (Pose?)null);
            m_camera.projectionMatrix = ProjectionMatrix(projection, NearClip, FarClip);
            m_camera.Render();
            Texture = m_texture;
        }

        public void Hide()
        {
            Texture = null;
            m_visualization.Hide();
            UpdateAxes(m_leftEeAxes, null);
            UpdateAxes(m_rightEeAxes, null);
        }

        private LineRenderer[] CreateAxes(string name)
        {
            return new[]
            {
                CreateAxis(name + " +X", Color.red),
                CreateAxis(name + " +Y", Color.green),
                CreateAxis(name + " +Z", Color.blue)
            };
        }

        private LineRenderer CreateAxis(string name, Color color)
        {
            var axisObject = new GameObject(name);
            axisObject.transform.SetParent(m_root.transform, false);
            var line = axisObject.AddComponent<LineRenderer>();
            var shader = Shader.Find("Sprites/Default") ??
                         Shader.Find("Universal Render Pipeline/Unlit") ??
                         Shader.Find("Standard");
            line.material = new Material(shader) { color = color };
            line.startColor = color;
            line.endColor = color;
            line.widthMultiplier = 0.012f;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private static void UpdateAxes(LineRenderer[] axes, Pose? pose)
        {
            foreach (var axis in axes) axis.positionCount = pose.HasValue ? 2 : 0;
            if (!pose.HasValue) return;
            const float length = 0.14f;
            var value = pose.Value;
            axes[0].SetPosition(0, value.position);
            axes[0].SetPosition(1, value.position + value.rotation * Vector3.right * length);
            axes[1].SetPosition(0, value.position);
            axes[1].SetPosition(1, value.position + value.rotation * Vector3.up * length);
            axes[2].SetPosition(0, value.position);
            axes[2].SetPosition(1, value.position + value.rotation * Vector3.forward * length);
        }

        public static Matrix4x4 ProjectionMatrix(MarkerBoardCalibrationCameraProjection projection,
            float nearClip = NearClip, float farClip = FarClip)
        {
            var left = -projection.Cx * nearClip / projection.Fx;
            var right = (projection.Resolution.x - projection.Cx) * nearClip / projection.Fx;
            var bottom = -projection.Cy * nearClip / projection.Fy;
            var top = (projection.Resolution.y - projection.Cy) * nearClip / projection.Fy;
            return Matrix4x4.Frustum(left, right, bottom, top, nearClip, farClip);
        }

        private void EnsureTexture(Vector2Int sourceResolution)
        {
            var width = Mathf.Min(MaximumTextureWidth, sourceResolution.x);
            var height = Mathf.Max(1, Mathf.RoundToInt(width * (float)sourceResolution.y / sourceResolution.x));
            if (m_texture != null && m_texture.width == width && m_texture.height == height)
            {
                return;
            }

            if (m_texture != null)
            {
                m_camera.targetTexture = null;
                m_texture.Release();
                Release(m_texture);
            }
            m_texture = new RenderTexture(width, height, 24, RenderTextureFormat.ARGB32)
            {
                name = "VIVE Raw Camera Overlay Texture",
                filterMode = FilterMode.Bilinear,
                wrapMode = TextureWrapMode.Clamp
            };
            m_texture.Create();
            m_camera.targetTexture = m_texture;
        }

        private static Pose Compose(Pose parent, Pose child) => new Pose(
            parent.position + parent.rotation * child.position,
            parent.rotation * child.rotation);

        private static Pose Inverse(Pose pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new Pose(inverseRotation * -pose.position, inverseRotation);
        }

        public void Dispose()
        {
            Hide();
            m_visualization.Dispose();
            if (m_texture != null)
            {
                m_texture.Release();
                Release(m_texture);
            }
            Release(m_root);
        }

        private static void Release(UnityEngine.Object value)
        {
            if (value == null) return;
            if (Application.isPlaying) UnityEngine.Object.Destroy(value);
            else UnityEngine.Object.DestroyImmediate(value);
        }
    }
}
