// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.UMICalibration
{
    internal sealed class UMICalibrationView
    {
        private readonly Vector2 m_previewSize;
        private readonly RectTransform m_markerOverlayRoot;
        private readonly RawImage m_cameraRawImage;
        private readonly MarkerOverlay m_markerOverlay;
        private readonly TextMesh m_statusText;
        private LineRenderer[] m_projectedMarkerBorderLines;
        private LineRenderer[] m_projectedMarkerAxisLines;
        private bool m_previewVisible;

        public event Action<UMICalibrationManager.TargetController> SaveRequested;
        public bool HasStatus => m_statusText != null;

        public UMICalibrationView(
            Vector3 previewLocalPosition,
            Vector2 previewSize,
            float previewScale,
            Vector3 statusLocalPosition)
        {
            m_previewSize = previewSize;
            (m_cameraRawImage, m_markerOverlayRoot, m_markerOverlay) = CreateCameraPreview(
                previewLocalPosition,
                previewSize,
                previewScale);
            m_statusText = CreateStatusText(statusLocalPosition);
        }

        public void PollSaveInput()
        {
            if (OVRInput.GetDown(OVRInput.RawButton.Y))
            {
                SaveRequested?.Invoke(UMICalibrationManager.TargetController.Right);
            }
            else if (OVRInput.GetDown(OVRInput.RawButton.B))
            {
                SaveRequested?.Invoke(UMICalibrationManager.TargetController.Left);
            }
        }

        public bool PollPreviewInput()
        {
            m_previewVisible = OVRInput.Get(OVRInput.RawButton.LIndexTrigger) ||
                               OVRInput.Get(OVRInput.RawButton.RIndexTrigger);
            return m_previewVisible;
        }

        public void UpdateRawCameraPreview(
            Texture cameraTexture,
            Vector2Int resolution,
            bool cameraReady,
            bool hasVisualMarker)
        {
            if (m_cameraRawImage == null)
            {
                return;
            }

            if (m_previewVisible && cameraReady)
            {
                m_cameraRawImage.texture = cameraTexture;
                SetPreviewAspect(resolution);
            }

            m_cameraRawImage.enabled = m_previewVisible && m_cameraRawImage.texture != null;
            m_markerOverlay.SetVisible(m_previewVisible && hasVisualMarker);
            SetLinesVisible(m_projectedMarkerBorderLines, !m_previewVisible && hasVisualMarker);
            SetLinesVisible(m_projectedMarkerAxisLines, !m_previewVisible && hasVisualMarker);
        }

        public void UpdateMarkerVisual(
            UMICalibrationMarkerObservation observation,
            int markerId,
            float markerSizeMeters,
            float axisLengthMeters)
        {
            UpdateMarkerOverlay(
                markerId,
                observation.markerCorners,
                observation.axisPoints,
                observation.resolution.x,
                observation.resolution.y);
            UpdateProjectedMarkerVisual(observation.worldMarker, markerSizeMeters, axisLengthMeters);
        }

        public void HideMarkerVisual()
        {
            m_markerOverlay.SetVisible(false);
            SetLinesVisible(m_projectedMarkerBorderLines, false);
            SetLinesVisible(m_projectedMarkerAxisLines, false);
        }

        public void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }
        }

        public void UpdateIdleStatus(UMICalibrationViewState state)
        {
            if (m_statusText != null)
            {
                m_statusText.text = BuildIdleStatus(state);
            }
        }

        private static (RawImage image, RectTransform overlayRoot, MarkerOverlay overlay) CreateCameraPreview(
            Vector3 localPosition,
            Vector2 previewSize,
            float previewScale)
        {
            var centerEye = GameObject.Find("CenterEyeAnchor");
            var canvasObject = new GameObject("UMICalibrationCameraPreview");
            if (centerEye != null)
            {
                canvasObject.transform.SetParent(centerEye.transform, false);
            }
            canvasObject.transform.localPosition = localPosition;
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one * previewScale;

            var canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvasObject.AddComponent<CanvasScaler>();
            var canvasRect = canvasObject.GetComponent<RectTransform>();
            canvasRect.sizeDelta = previewSize;

            var imageObject = new GameObject("RawCameraImage");
            imageObject.transform.SetParent(canvasObject.transform, false);
            var imageRect = imageObject.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            var cameraRawImage = imageObject.AddComponent<RawImage>();
            cameraRawImage.raycastTarget = false;
            cameraRawImage.enabled = false;

            var markerRootObject = new GameObject("MarkerOverlay");
            markerRootObject.transform.SetParent(imageObject.transform, false);
            var markerOverlayRoot = markerRootObject.AddComponent<RectTransform>();
            markerOverlayRoot.anchorMin = Vector2.zero;
            markerOverlayRoot.anchorMax = Vector2.one;
            markerOverlayRoot.offsetMin = Vector2.zero;
            markerOverlayRoot.offsetMax = Vector2.zero;
            var markerOverlay = MarkerOverlay.Create(markerOverlayRoot, "DetectedMarker", 3f);
            return (cameraRawImage, markerOverlayRoot, markerOverlay);
        }

        private static TextMesh CreateStatusText(Vector3 localPosition)
        {
            var centerEye = GameObject.Find("CenterEyeAnchor");
            if (centerEye == null)
            {
                return null;
            }

            var statusObject = new GameObject("UMICalibrationStatusText");
            statusObject.transform.SetParent(centerEye.transform, false);
            statusObject.transform.localPosition = localPosition;
            statusObject.transform.localRotation = Quaternion.identity;

            var statusText = statusObject.AddComponent<TextMesh>();
            statusText.anchor = TextAnchor.UpperLeft;
            statusText.alignment = TextAlignment.Left;
            statusText.fontSize = 42;
            statusText.characterSize = 0.006f;
            statusText.color = Color.green;
            return statusText;
        }

        private void SetPreviewAspect(Vector2Int resolution)
        {
            if (resolution.x <= 0 || resolution.y <= 0)
            {
                return;
            }

            var canvasRect = m_markerOverlayRoot.GetComponentInParent<Canvas>().GetComponent<RectTransform>();
            canvasRect.sizeDelta = new Vector2(m_previewSize.y * resolution.x / resolution.y, m_previewSize.y);
        }

        private void UpdateMarkerOverlay(
            int markerId,
            float[] markerCorners,
            float[] axisPoints,
            int imageWidth,
            int imageHeight)
        {
            var overlaySize = m_markerOverlayRoot.rect.size;
            var p0 = PixelToOverlayPoint(markerCorners[0], markerCorners[1], imageWidth, imageHeight, overlaySize);
            var p1 = PixelToOverlayPoint(markerCorners[2], markerCorners[3], imageWidth, imageHeight, overlaySize);
            var p2 = PixelToOverlayPoint(markerCorners[4], markerCorners[5], imageWidth, imageHeight, overlaySize);
            var p3 = PixelToOverlayPoint(markerCorners[6], markerCorners[7], imageWidth, imageHeight, overlaySize);
            var origin = PixelToOverlayPoint(axisPoints[0], axisPoints[1], imageWidth, imageHeight, overlaySize);
            var axisX = PixelToOverlayPoint(axisPoints[2], axisPoints[3], imageWidth, imageHeight, overlaySize);
            var axisY = PixelToOverlayPoint(axisPoints[4], axisPoints[5], imageWidth, imageHeight, overlaySize);
            var axisZ = PixelToOverlayPoint(axisPoints[6], axisPoints[7], imageWidth, imageHeight, overlaySize);
            m_markerOverlay.SetMarker(markerId, p0, p1, p2, p3, origin, axisX, axisY, axisZ);
        }

        private static Vector2 PixelToOverlayPoint(
            float x,
            float y,
            int imageWidth,
            int imageHeight,
            Vector2 overlaySize)
        {
            return new Vector2(
                (x / Mathf.Max(1, imageWidth) - 0.5f) * overlaySize.x,
                (y / Mathf.Max(1, imageHeight) - 0.5f) * overlaySize.y);
        }

        private void UpdateProjectedMarkerVisual(
            UMICalibrationPose worldMarker,
            float markerSizeMeters,
            float axisLengthMeters)
        {
            m_projectedMarkerBorderLines ??= CreateMarkerBorderLines(
                "UMICalibrationProjectedMarkerBorder",
                CreateMaterial(Color.yellow),
                0.002f);
            m_projectedMarkerAxisLines ??= new[]
            {
                CreateLineRenderer("UMICalibrationProjectedMarkerX", CreateMaterial(Color.red), 0.0025f),
                CreateLineRenderer("UMICalibrationProjectedMarkerY", CreateMaterial(Color.green), 0.0025f),
                CreateLineRenderer("UMICalibrationProjectedMarkerZ", CreateMaterial(Color.blue), 0.0025f)
            };

            var half = markerSizeMeters * 0.5f;
            var right = worldMarker.rotation * Vector3.right * half;
            var up = worldMarker.rotation * Vector3.up * half;
            var p0 = worldMarker.position - right + up;
            var p1 = worldMarker.position + right + up;
            var p2 = worldMarker.position + right - up;
            var p3 = worldMarker.position - right - up;
            SetWorldLine(m_projectedMarkerBorderLines[0], p0, p1);
            SetWorldLine(m_projectedMarkerBorderLines[1], p1, p2);
            SetWorldLine(m_projectedMarkerBorderLines[2], p2, p3);
            SetWorldLine(m_projectedMarkerBorderLines[3], p3, p0);

            var origin = worldMarker.position;
            SetWorldLine(m_projectedMarkerAxisLines[0], origin, origin + worldMarker.rotation * Vector3.right * axisLengthMeters);
            SetWorldLine(m_projectedMarkerAxisLines[1], origin, origin + worldMarker.rotation * Vector3.up * axisLengthMeters);
            SetWorldLine(m_projectedMarkerAxisLines[2], origin, origin + worldMarker.rotation * Vector3.forward * axisLengthMeters);
            SetLinesVisible(m_projectedMarkerBorderLines, !m_previewVisible);
            SetLinesVisible(m_projectedMarkerAxisLines, !m_previewVisible);
        }

        private static LineRenderer[] CreateMarkerBorderLines(string prefix, Material material, float width)
        {
            return new[]
            {
                CreateLineRenderer($"{prefix}_0", material, width),
                CreateLineRenderer($"{prefix}_1", material, width),
                CreateLineRenderer($"{prefix}_2", material, width),
                CreateLineRenderer($"{prefix}_3", material, width)
            };
        }

        private static Material CreateMaterial(Color color)
        {
            var material = new Material(Shader.Find("Sprites/Default"));
            material.color = color;
            return material;
        }

        private static LineRenderer CreateLineRenderer(string name, Material material, float width)
        {
            var lineObject = new GameObject(name);
            var line = lineObject.AddComponent<LineRenderer>();
            line.material = material;
            line.widthMultiplier = width;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private static void SetWorldLine(LineRenderer line, Vector3 start, Vector3 end)
        {
            line.enabled = true;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private static void SetLinesVisible(LineRenderer[] lines, bool visible)
        {
            if (lines == null)
            {
                return;
            }

            foreach (var line in lines)
            {
                if (line != null)
                {
                    line.enabled = visible;
                }
            }
        }

        private static string BuildIdleStatus(UMICalibrationViewState state)
        {
            var status =
                $"Y: save right  B: save left  samples: {state.sampleCount}\n" +
                "trigger: raw camera\n" +
                $"L {ControllerPoseSummary(state.leftController)}\n" +
                $"R {ControllerPoseSummary(state.rightController)}";
            if (state.hasLeftFirstCapturePose)
            {
                status += $"\nL first {PoseSummary(state.leftFirstCapturePose)}";
            }
            if (state.hasRightFirstCapturePose)
            {
                status += $"\nR first {PoseSummary(state.rightFirstCapturePose)}";
            }
            return status;
        }

        private static string ControllerPoseSummary(Transform controller)
        {
            if (controller == null)
            {
                return "pose: unavailable";
            }

            return PoseSummary(new UMICalibrationPose(controller.position, controller.rotation));
        }

        private static string PoseSummary(UMICalibrationPose pose)
        {
            return
                $"p({pose.position.x:F3},{pose.position.y:F3},{pose.position.z:F3}) " +
                $"q({pose.rotation.x:F3},{pose.rotation.y:F3},{pose.rotation.z:F3},{pose.rotation.w:F3})";
        }

        private sealed class MarkerOverlay
        {
            private readonly GameObject m_root;
            private readonly RectTransform[] m_borderLines;
            private readonly RectTransform[] m_axisLines;
            private readonly Text m_idLabel;
            private readonly float m_thickness;

            private MarkerOverlay(
                GameObject root,
                RectTransform[] borderLines,
                RectTransform[] axisLines,
                Text idLabel,
                float thickness)
            {
                m_root = root;
                m_borderLines = borderLines;
                m_axisLines = axisLines;
                m_idLabel = idLabel;
                m_thickness = thickness;
                SetVisible(false);
            }

            public static MarkerOverlay Create(Transform parent, string name, float thickness)
            {
                var root = new GameObject(name);
                root.transform.SetParent(parent, false);
                var rootRect = root.AddComponent<RectTransform>();
                rootRect.anchorMin = Vector2.zero;
                rootRect.anchorMax = Vector2.one;
                rootRect.offsetMin = Vector2.zero;
                rootRect.offsetMax = Vector2.zero;

                var borderLines = new RectTransform[4];
                for (var i = 0; i < borderLines.Length; i++)
                {
                    borderLines[i] = CreateUiLine(root.transform, $"Border_{i}", Color.yellow);
                }

                var axisLines = new[]
                {
                    CreateUiLine(root.transform, "Axis_X", Color.red),
                    CreateUiLine(root.transform, "Axis_Y", Color.green),
                    CreateUiLine(root.transform, "Axis_Z", Color.blue)
                };

                var labelObject = new GameObject("MarkerId");
                labelObject.transform.SetParent(root.transform, false);
                var labelRect = labelObject.AddComponent<RectTransform>();
                labelRect.sizeDelta = new Vector2(120f, 36f);
                var label = labelObject.AddComponent<Text>();
                label.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
                label.fontSize = 30;
                label.alignment = TextAnchor.MiddleCenter;
                label.color = Color.yellow;
                return new MarkerOverlay(root, borderLines, axisLines, label, thickness);
            }

            public void SetVisible(bool visible)
            {
                m_root.SetActive(visible);
            }

            public void SetMarker(
                int id,
                Vector2 p0,
                Vector2 p1,
                Vector2 p2,
                Vector2 p3,
                Vector2 origin,
                Vector2 axisX,
                Vector2 axisY,
                Vector2 axisZ)
            {
                SetLine(m_borderLines[0], p0, p1);
                SetLine(m_borderLines[1], p1, p2);
                SetLine(m_borderLines[2], p2, p3);
                SetLine(m_borderLines[3], p3, p0);
                SetLine(m_axisLines[0], origin, axisX);
                SetLine(m_axisLines[1], origin, axisY);
                SetLine(m_axisLines[2], origin, axisZ);
                m_idLabel.text = id.ToString();
                m_idLabel.rectTransform.anchoredPosition = (p0 + p1 + p2 + p3) * 0.25f;
                SetVisible(true);
            }

            private static RectTransform CreateUiLine(Transform parent, string name, Color color)
            {
                var lineObject = new GameObject(name);
                lineObject.transform.SetParent(parent, false);
                var line = lineObject.AddComponent<RectTransform>();
                lineObject.AddComponent<Image>().color = color;
                return line;
            }

            private void SetLine(RectTransform line, Vector2 start, Vector2 end)
            {
                var delta = end - start;
                line.anchoredPosition = (start + end) * 0.5f;
                line.sizeDelta = new Vector2(delta.magnitude, m_thickness);
                line.localRotation = Quaternion.Euler(0f, 0f, Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg);
            }
        }
    }

    internal readonly struct UMICalibrationViewState
    {
        public readonly int sampleCount;
        public readonly Transform leftController;
        public readonly Transform rightController;
        public readonly UMICalibrationPose leftFirstCapturePose;
        public readonly UMICalibrationPose rightFirstCapturePose;
        public readonly bool hasLeftFirstCapturePose;
        public readonly bool hasRightFirstCapturePose;

        public UMICalibrationViewState(
            int sampleCount,
            Transform leftController,
            Transform rightController,
            UMICalibrationPose leftFirstCapturePose,
            UMICalibrationPose rightFirstCapturePose,
            bool hasLeftFirstCapturePose,
            bool hasRightFirstCapturePose)
        {
            this.sampleCount = sampleCount;
            this.leftController = leftController;
            this.rightController = rightController;
            this.leftFirstCapturePose = leftFirstCapturePose;
            this.rightFirstCapturePose = rightFirstCapturePose;
            this.hasLeftFirstCapturePose = hasLeftFirstCapturePose;
            this.hasRightFirstCapturePose = hasRightFirstCapturePose;
        }
    }
}
