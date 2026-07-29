// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Reflection;
using Meta.XR;
using Unity.Collections;
using UnityEngine;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    internal sealed class RealTrajectorySendCameraService
    {
        private static readonly FieldInfo s_cameraTimestampNsMonotonicField = typeof(PassthroughCameraAccess).GetField(
            "_timestampNsMonotonic",
            BindingFlags.Instance | BindingFlags.NonPublic);

        private readonly Vector2Int m_requestedResolution;
        private readonly int m_maxFramerate;

        private readonly PassthroughCameraAccess m_configuredCamera;

        public PassthroughCameraAccess Camera { get; private set; }

        public RealTrajectorySendCameraService(
            PassthroughCameraAccess configuredCamera,
            Vector2Int requestedResolution,
            int maxFramerate)
        {
            m_configuredCamera = configuredCamera;
            m_requestedResolution = requestedResolution;
            m_maxFramerate = maxFramerate;
        }

        public void Initialize()
        {
            Camera = FindOrCreateCameraAccess(m_configuredCamera);
        }

        public bool IsReady()
        {
            return Camera != null &&
                   Camera.enabled &&
                   Camera.GetTexture() != null &&
                   Camera.CurrentResolution.x > 0 &&
                   Camera.CurrentResolution.y > 0 &&
                   Camera.GetColors().IsCreated;
        }

        public bool TryGetMonotonicTimestampNs(out long timestampNs)
        {
            timestampNs = 0;
            if (!IsReady() || s_cameraTimestampNsMonotonicField == null)
            {
                return false;
            }

            var value = s_cameraTimestampNsMonotonicField.GetValue(Camera);
            if (value is not long fieldValue || fieldValue <= 0)
            {
                return false;
            }

            timestampNs = fieldValue;
            return true;
        }

        public bool TryCopyFrame(
            bool rgb,
            out byte[] image,
            out int width,
            out int height,
            out int channels)
        {
            image = null;
            width = 0;
            height = 0;
            channels = 0;
            if (!IsReady())
            {
                return false;
            }

            var resolution = Camera.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = Camera.GetColors();
            width = resolution.x;
            height = resolution.y;
            channels = rgb ? 3 : 4;
            image = rgb
                ? CopyRgbBytes(pixels, pixelCount)
                : CopyRgbaBytes(pixels, pixelCount);
            return true;
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCameraAccess(configured);
                return configured;
            }

            foreach (var cameraAccess in Object.FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == PassthroughCameraAccess.CameraPositionType.Left)
                {
                    ConfigureCameraAccess(cameraAccess);
                    return cameraAccess;
                }
            }

            var go = new GameObject("RobotPlacementCameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created);
            created.enabled = true;
            go.SetActive(true);
            return created;
        }

        private void ConfigureCameraAccess(PassthroughCameraAccess cameraAccess)
        {
            if (cameraAccess.enabled)
            {
                Debug.Log($"Using running {nameof(PassthroughCameraAccess)} with resolution {cameraAccess.CurrentResolution}.");
                return;
            }

            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
        }

        private static byte[] CopyRgbaBytes(NativeArray<Color32> pixels, int pixelCount)
        {
            var copyCount = Mathf.Min(pixels.Length, pixelCount);
            var bytes = new byte[pixelCount * 4];
            for (var i = 0; i < copyCount; i++)
            {
                var offset = i * 4;
                var pixel = pixels[i];
                bytes[offset] = pixel.r;
                bytes[offset + 1] = pixel.g;
                bytes[offset + 2] = pixel.b;
                bytes[offset + 3] = pixel.a;
            }

            return bytes;
        }

        private static byte[] CopyRgbBytes(NativeArray<Color32> pixels, int pixelCount)
        {
            var copyCount = Mathf.Min(pixels.Length, pixelCount);
            var bytes = new byte[pixelCount * 3];
            for (var i = 0; i < copyCount; i++)
            {
                var offset = i * 3;
                var pixel = pixels[i];
                bytes[offset] = pixel.r;
                bytes[offset + 1] = pixel.g;
                bytes[offset + 2] = pixel.b;
            }

            return bytes;
        }
    }
}
