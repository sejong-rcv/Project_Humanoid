// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Globalization;
using Meta.XR;
using UnityEngine;

namespace PassthroughCameraSamples.TableCalibration
{
    internal sealed class TableCalibrationCameraService
    {
        private readonly Vector2Int m_requestedResolution;
        private readonly int m_maxFramerate;

        public PassthroughCameraAccess Camera { get; }

        public TableCalibrationCameraService(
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

        public Vector2 CurrentFieldOfView()
        {
            var leftRay = Camera.ViewportPointToRay(new Vector2(0f, 0.5f));
            var rightRay = Camera.ViewportPointToRay(new Vector2(1f, 0.5f));
            var bottomRay = Camera.ViewportPointToRay(new Vector2(0.5f, 0f));
            var topRay = Camera.ViewportPointToRay(new Vector2(0.5f, 1f));
            return new Vector2(
                Vector3.Angle(leftRay.direction, rightRay.direction),
                Vector3.Angle(bottomRay.direction, topRay.direction));
        }

        public void LogInputConfiguration(Texture texture, bool overlayFlipX, bool overlayFlipY)
        {
            var resolution = Camera.CurrentResolution;
            var textureInfo = texture == null
                ? "texture=null"
                : $"texture={texture.GetType().Name} {texture.width}x{texture.height}";
            var intrinsics = Camera.Intrinsics;
            Debug.Log(
                $"TableCalibration camera input: camera={Camera.CameraPosition} " +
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

            var cameraObject = new GameObject("TableCalibrationCameraAccess");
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
                Debug.Log($"Using running {nameof(PassthroughCameraAccess)} with resolution {cameraAccess.CurrentResolution}.");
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
