// Copyright (c) Meta Platforms, Inc. and affiliates.

using Meta.XR;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration
{
    internal sealed class UMICalibrationCameraService
    {
        private readonly Vector2Int m_requestedResolution;
        private readonly int m_maxFramerate;

        public PassthroughCameraAccess LeftCamera { get; }
        public PassthroughCameraAccess RightCamera { get; }

        public UMICalibrationCameraService(
            PassthroughCameraAccess configuredLeftCamera,
            PassthroughCameraAccess configuredRightCamera,
            Vector2Int requestedResolution,
            int maxFramerate)
        {
            m_requestedResolution = requestedResolution;
            m_maxFramerate = maxFramerate;
            LeftCamera = FindOrCreateCameraAccess(
                PassthroughCameraAccess.CameraPositionType.Left,
                configuredLeftCamera);
            RightCamera = FindOrCreateCameraAccess(
                PassthroughCameraAccess.CameraPositionType.Right,
                configuredRightCamera);
        }

        public bool IsReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.GetTexture() != null &&
                   cameraAccess.CurrentResolution == m_requestedResolution &&
                   cameraAccess.GetColors().IsCreated;
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(
            PassthroughCameraAccess.CameraPositionType position,
            PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCameraAccess(configured, position);
                return configured;
            }

            foreach (var cameraAccess in Object.FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == position)
                {
                    ConfigureCameraAccess(cameraAccess, position);
                    return cameraAccess;
                }
            }

            var cameraObject = new GameObject($"UMICalibration{position}CameraAccess");
            cameraObject.SetActive(false);
            var created = cameraObject.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created, position);
            created.enabled = true;
            cameraObject.SetActive(true);
            return created;
        }

        private void ConfigureCameraAccess(
            PassthroughCameraAccess cameraAccess,
            PassthroughCameraAccess.CameraPositionType position)
        {
            var wasEnabled = cameraAccess.enabled;
            var requiresRestart = wasEnabled &&
                                  (cameraAccess.CameraPosition != position ||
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

            cameraAccess.CameraPosition = position;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
            if (wasEnabled)
            {
                cameraAccess.enabled = true;
            }
        }
    }
}
