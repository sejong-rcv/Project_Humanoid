// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Globalization;
using Meta.XR;
using UnityEngine;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    internal sealed class RobotMarkerCalibrationCameraService
    {
        private readonly Vector2Int m_requestedResolution;
        private readonly int m_maxFramerate;

        public PassthroughCameraAccess Camera { get; }

        public RobotMarkerCalibrationCameraService(
            PassthroughCameraAccess configuredCamera,
            Vector2Int requestedResolution,
            int maxFramerate)
        {
            m_requestedResolution = requestedResolution;
            m_maxFramerate = maxFramerate;
            Camera = FindOrCreateCameraAccess(configuredCamera);
        }

        public bool IsReady()
        {
            return Camera != null &&
                   Camera.enabled &&
                   Camera.IsPlaying &&
                   Camera.CurrentResolution == m_requestedResolution;
        }

        public void LogInputConfiguration(Texture texture, bool overlayFlipX, bool overlayFlipY)
        {
            var resolution = Camera.CurrentResolution;
            var textureInfo = texture == null
                ? "texture=null"
                : $"texture={texture.GetType().Name} {texture.width}x{texture.height}";
            var intrinsics = Camera.Intrinsics;
            Debug.Log(
                $"RobotMarkerCalibration camera input: camera={Camera.CameraPosition} " +
                $"currentResolution={resolution.x}x{resolution.y} requested={m_requestedResolution.x}x{m_requestedResolution.y} " +
                $"{textureInfo} focal=({intrinsics.FocalLength.x.ToString("F3", CultureInfo.InvariantCulture)}, {intrinsics.FocalLength.y.ToString("F3", CultureInfo.InvariantCulture)}) " +
                $"principal=({intrinsics.PrincipalPoint.x.ToString("F3", CultureInfo.InvariantCulture)}, {intrinsics.PrincipalPoint.y.ToString("F3", CultureInfo.InvariantCulture)}) " +
                $"overlayFlip=({overlayFlipX}, {overlayFlipY})");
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

            var cameraObject = new GameObject("RobotMarkerCalibrationCameraAccess");
            cameraObject.SetActive(false);
            var created = cameraObject.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created);
            created.enabled = true;
            cameraObject.SetActive(true);
            return created;
        }

        private void ConfigureCameraAccess(PassthroughCameraAccess cameraAccess)
        {
            var wasEnabled = cameraAccess.enabled;
            var requiresRestart = wasEnabled &&
                                  (cameraAccess.CameraPosition != PassthroughCameraAccess.CameraPositionType.Left ||
                                   cameraAccess.RequestedResolution != m_requestedResolution ||
                                   cameraAccess.MaxFramerate != m_maxFramerate ||
                                   (cameraAccess.CurrentResolution != Vector2Int.zero &&
                                    cameraAccess.CurrentResolution != m_requestedResolution));
            if (wasEnabled && !requiresRestart)
            {
                return;
            }

            if (wasEnabled)
            {
                cameraAccess.enabled = false;
            }

            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
            if (wasEnabled)
            {
                cameraAccess.enabled = true;
            }
        }
    }
}
