// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    internal sealed class RobotMarkerCalibrationView
    {
        private readonly Transform m_head;
        private readonly Transform m_leftController;
        private readonly Transform m_rightController;
        private readonly Vector2 m_overlaySize;
        private readonly bool m_overlayFlipX;
        private readonly bool m_overlayFlipY;
        private readonly int m_robotMarkerId;
        private readonly float m_robotMarkerSizeMeters;
        private readonly int m_tableMarkerId;
        private readonly float m_tableMarkerSizeMeters;
        private readonly float m_markerAxisLengthMeters;
        private readonly float m_hoverActivationSeconds;
        private readonly float m_rayMaxDistance;
        private readonly Vector3 m_saveButtonLocalPosition;
        private readonly float m_robotBasePreviewAxisLengthMeters;
        private readonly bool m_showTcpMarkerAxisDiagnostic;
        private readonly float m_detectedRobotMarkerAxisLengthMeters;
        private readonly float m_inferredRightTcpAxisLengthMeters;
        private readonly Dictionary<Collider, SaveControlAction> m_saveButtonColliders = new();
        private readonly Dictionary<int, GameObject> m_robotBaseEstimateRoots = new();

        private RectTransform m_markerRoot;
        private RawImage m_cameraRawImage;
        private Text m_statusText;
        private MarkerOverlay m_robotMarkerOverlay;
        private MarkerOverlay m_tableMarkerOverlay;
        private Transform m_saveControlsRoot;
        private Renderer m_saveButtonRenderer;
        private Renderer m_removeRecentButtonRenderer;
        private TextMesh m_saveButtonText;
        private TextMesh m_removeRecentButtonText;
        private Material m_buttonMaterial;
        private Material m_buttonHoverMaterial;
        private Material m_buttonActiveMaterial;
        private LineRenderer m_leftRayLine;
        private LineRenderer m_rightRayLine;
        private LineRenderer[] m_robotMarkerBorderLines;
        private LineRenderer[] m_robotMarkerAxisLines;
        private LineRenderer[] m_tableMarkerBorderLines;
        private LineRenderer[] m_tableMarkerAxisLines;
        private LineRenderer[] m_detectedRobotMarkerAxes;
        private LineRenderer[] m_inferredRightTcpAxes;
        private bool m_previewVisible;
        private bool m_hasRobotMarker;
        private bool m_hasTableMarker;
        private bool m_hoveringSaveButton;
        private bool m_blockSaveButton;
        private bool m_showRetryFailure;
        private bool m_saveInProgress;
        private SaveControlAction m_hoveredSaveControl = SaveControlAction.None;
        private float m_hoverStartedAt;

        public event Func<bool> SaveRequested;
        public event Func<bool> RemoveRecentRequested;
        public event Action<string> StatusRequested;

        public bool RequiresCameraTexture =>
            m_previewVisible && m_cameraRawImage != null && m_cameraRawImage.texture == null;
        public bool IsSaveHoverActive =>
            m_hoveringSaveButton &&
            m_hoveredSaveControl == SaveControlAction.Save &&
            !m_saveInProgress;
        public bool IsSaving => m_saveInProgress;

        public RobotMarkerCalibrationView(
            Transform head,
            Transform leftController,
            Transform rightController,
            Vector3 overlayLocalPosition,
            Vector2 overlaySize,
            float overlayScale,
            bool overlayFlipX,
            bool overlayFlipY,
            float lineThickness,
            int robotMarkerId,
            float robotMarkerSizeMeters,
            int tableMarkerId,
            float tableMarkerSizeMeters,
            float markerAxisLengthMeters,
            float hoverActivationSeconds,
            float rayMaxDistance,
            Vector3 saveButtonLocalPosition,
            float robotBasePreviewAxisLengthMeters,
            bool showTcpMarkerAxisDiagnostic,
            float detectedRobotMarkerAxisLengthMeters,
            float inferredRightTcpAxisLengthMeters)
        {
            m_head = head;
            m_leftController = leftController;
            m_rightController = rightController;
            m_overlaySize = overlaySize;
            m_overlayFlipX = overlayFlipX;
            m_overlayFlipY = overlayFlipY;
            m_robotMarkerId = robotMarkerId;
            m_robotMarkerSizeMeters = robotMarkerSizeMeters;
            m_tableMarkerId = tableMarkerId;
            m_tableMarkerSizeMeters = tableMarkerSizeMeters;
            m_markerAxisLengthMeters = markerAxisLengthMeters;
            m_hoverActivationSeconds = hoverActivationSeconds;
            m_rayMaxDistance = rayMaxDistance;
            m_saveButtonLocalPosition = saveButtonLocalPosition;
            m_robotBasePreviewAxisLengthMeters = robotBasePreviewAxisLengthMeters;
            m_showTcpMarkerAxisDiagnostic = showTcpMarkerAxisDiagnostic;
            m_detectedRobotMarkerAxisLengthMeters = detectedRobotMarkerAxisLengthMeters;
            m_inferredRightTcpAxisLengthMeters = inferredRightTcpAxisLengthMeters;

            CreateOverlay(overlayLocalPosition, overlayScale, lineThickness);
            CreateSaveControls();
        }

        public void InitializeCamera(Texture texture, Vector2Int resolution)
        {
            if (m_cameraRawImage != null)
            {
                m_cameraRawImage.texture = texture;
            }

            SetOverlayAspect(resolution.x, resolution.y);
        }

        public bool PollPreviewInput(bool cameraReady)
        {
            m_previewVisible = cameraReady &&
                               (OVRInput.Get(OVRInput.RawButton.LIndexTrigger) ||
                                OVRInput.Get(OVRInput.RawButton.RIndexTrigger));
            return m_previewVisible;
        }

        public void UpdateRawCameraPreview(
            Texture cameraTexture,
            Vector2Int resolution,
            bool cameraReady)
        {
            if (m_cameraRawImage == null)
            {
                return;
            }

            if (cameraTexture != null)
            {
                m_cameraRawImage.texture = cameraTexture;
                SetOverlayAspect(resolution.x, resolution.y);
            }

            if (!cameraReady)
            {
                m_previewVisible = false;
            }

            m_cameraRawImage.enabled = m_previewVisible && m_cameraRawImage.texture != null;
            UpdateRawOverlayVisibility();
        }

        public void UpdateMarkerVisuals(
            RobotMarkerCalibrationMarkerObservation robotMarker,
            RobotMarkerCalibrationMarkerObservation tableMarker)
        {
            m_hasRobotMarker = robotMarker != null;
            m_hasTableMarker = tableMarker != null;

            if (m_hasRobotMarker)
            {
                var points = CalculateOverlayPoints(
                    robotMarker.markerCorners,
                    robotMarker.axisPoints,
                    robotMarker.resolution.x,
                    robotMarker.resolution.y);
                m_robotMarkerOverlay.SetMarker(
                    m_robotMarkerId,
                    points.p0,
                    points.p1,
                    points.p2,
                    points.p3,
                    points.origin,
                    points.axisX,
                    points.axisY,
                    points.axisZ);
            }

            if (m_hasTableMarker)
            {
                var points = CalculateOverlayPoints(
                    tableMarker.markerCorners,
                    tableMarker.axisPoints,
                    tableMarker.resolution.x,
                    tableMarker.resolution.y);
                m_tableMarkerOverlay.SetMarker(
                    m_tableMarkerId,
                    points.p0,
                    points.p1,
                    points.p2,
                    points.p3,
                    points.origin,
                    points.axisX,
                    points.axisY,
                    points.axisZ);
            }

            UpdateRawOverlayVisibility();
            UpdatePassthroughMarkerVisual(
                ref m_robotMarkerBorderLines,
                ref m_robotMarkerAxisLines,
                "RobotMarker",
                robotMarker,
                m_robotMarkerSizeMeters,
                new Color(1f, 0.5f, 0f, 1f));
            UpdatePassthroughMarkerVisual(
                ref m_tableMarkerBorderLines,
                ref m_tableMarkerAxisLines,
                "TableMarker",
                tableMarker,
                m_tableMarkerSizeMeters,
                Color.yellow);
        }

        public void UpdateAxisDiagnostic(RobotMarkerCalibrationAxisDiagnostic diagnostic)
        {
            if (!m_showTcpMarkerAxisDiagnostic)
            {
                HideAxisDiagnostic();
                return;
            }

            EnsureAxisDiagnosticLines();
            SetPoseAxes(
                m_detectedRobotMarkerAxes,
                diagnostic.detectedVrRobotMarker,
                m_detectedRobotMarkerAxisLengthMeters);
            SetPoseAxes(
                m_inferredRightTcpAxes,
                diagnostic.inferredVrRobotMarker,
                m_inferredRightTcpAxisLengthMeters);
        }

        public void HideAxisDiagnostic()
        {
            SetLinesVisible(m_detectedRobotMarkerAxes, false);
            SetLinesVisible(m_inferredRightTcpAxes, false);
        }

        public void AddRobotBaseEstimateAxis(int sampleIndex, RobotMarkerCalibrationPose pose)
        {
            RemoveRobotBaseEstimateAxis(sampleIndex);
            var root = new GameObject($"RobotBaseEstimateSample{sampleIndex:D3}");
            var axes = CreatePoseAxisLines(
                root.name,
                0.01f,
                new[] { Color.red, Color.green, Color.blue });
            foreach (var axis in axes)
            {
                axis.transform.SetParent(root.transform, true);
            }

            SetPoseAxes(axes, pose, m_robotBasePreviewAxisLengthMeters);
            m_robotBaseEstimateRoots.Add(sampleIndex, root);

            Debug.Log(
                $"RobotMarkerCalibration added RobotBase estimate axes for sample {sampleIndex:D3}. " +
                $"position={pose.position}, rotation={pose.rotation.eulerAngles}");
        }

        public void RemoveRobotBaseEstimateAxis(int sampleIndex)
        {
            if (m_robotBaseEstimateRoots.Remove(sampleIndex, out var root))
            {
                UnityEngine.Object.Destroy(root);
            }
        }

        public void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }
        }

        public void UpdateControlsPoseAndRays()
        {
            UpdateSaveControlsPose();
            UpdateRayLine(m_leftController, m_leftRayLine);
            UpdateRayLine(m_rightController, m_rightRayLine);
        }

        public void PollSaveHover()
        {
            var hovering = TryRaycastSaveControl(m_rightController, out var action) ||
                           TryRaycastSaveControl(m_leftController, out action);
            SetSaveControlMaterials(hovering, action);

            if (m_saveInProgress)
            {
                SetSaveControlText(SaveControlAction.Save, "Saving...");
                return;
            }

            if (!hovering)
            {
                m_hoveringSaveButton = false;
                m_blockSaveButton = false;
                m_showRetryFailure = false;
                m_hoveredSaveControl = SaveControlAction.None;
                SetSaveControlText(SaveControlAction.Save, "Save");
                SetSaveControlText(SaveControlAction.RemoveRecent, "Remove\nrecent");
                return;
            }

            if (!m_hoveringSaveButton || m_hoveredSaveControl != action)
            {
                var actionChanged = m_hoveredSaveControl != action;
                m_hoveringSaveButton = true;
                m_hoveredSaveControl = action;
                m_hoverStartedAt = Time.unscaledTime;
                m_showRetryFailure = false;
                if (actionChanged)
                {
                    m_blockSaveButton = false;
                }
            }

            if (m_blockSaveButton)
            {
                SetSaveControlText(action, action == SaveControlAction.Save ? "Saved" : "Removed");
                return;
            }

            var elapsed = Time.unscaledTime - m_hoverStartedAt;
            var remaining = Mathf.Max(0f, m_hoverActivationSeconds - elapsed);
            var label = action == SaveControlAction.Save ? "Save" : "Remove";
            var countdownText = m_showRetryFailure
                ? $"{label} failed\nRetry {remaining:F1}s"
                : $"{label} in\n{remaining:F1}s";
            SetSaveControlText(action, countdownText);
            StatusRequested?.Invoke($"{label}\n{elapsed:F1}/{m_hoverActivationSeconds:F1}s");
            if (elapsed < m_hoverActivationSeconds)
            {
                return;
            }

            var succeeded = action == SaveControlAction.Save
                ? SaveRequested?.Invoke() ?? false
                : RemoveRecentRequested?.Invoke() ?? false;
            if (succeeded)
            {
                if (action == SaveControlAction.Save)
                {
                    m_saveInProgress = true;
                    m_showRetryFailure = false;
                    m_blockSaveButton = true;
                    SetSaveControlText(SaveControlAction.Save, "Saving...");
                    return;
                }

                m_showRetryFailure = false;
                m_blockSaveButton = true;
                m_hoveringSaveButton = false;
                SetSaveControlText(
                    action,
                    action == SaveControlAction.Save ? "Saved" : "Removed");
            }
            else
            {
                m_showRetryFailure = true;
                m_hoverStartedAt = Time.unscaledTime;
                SetSaveControlText(
                    action,
                    $"{label} failed\nRetry {m_hoverActivationSeconds:F1}s");
            }
        }

        public void CompleteSaving(bool succeeded)
        {
            m_saveInProgress = false;
            if (succeeded)
            {
                m_showRetryFailure = false;
                m_blockSaveButton = true;
                m_hoveringSaveButton = false;
                m_hoveredSaveControl = SaveControlAction.Save;
                SetSaveControlText(SaveControlAction.Save, "Saved");
                return;
            }

            m_showRetryFailure = true;
            m_blockSaveButton = false;
            m_hoverStartedAt = Time.unscaledTime;
            SetSaveControlText(
                SaveControlAction.Save,
                $"Save failed\nRetry {m_hoverActivationSeconds:F1}s");
        }

        private void CreateOverlay(Vector3 localPosition, float overlayScale, float lineThickness)
        {
            var canvasObject = new GameObject("RobotMarkerCalibrationOverlayCanvas");
            if (m_head != null)
            {
                canvasObject.transform.SetParent(m_head, false);
            }
            canvasObject.transform.localPosition = localPosition;
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one * overlayScale;

            var canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvasObject.AddComponent<CanvasScaler>();
            canvasObject.AddComponent<GraphicRaycaster>();
            canvasObject.GetComponent<RectTransform>().sizeDelta = m_overlaySize;

            var imageObject = new GameObject("CameraImage");
            imageObject.transform.SetParent(canvasObject.transform, false);
            var imageRect = imageObject.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_cameraRawImage = imageObject.AddComponent<RawImage>();
            m_cameraRawImage.raycastTarget = false;
            m_cameraRawImage.uvRect = new Rect(
                m_overlayFlipX ? 1f : 0f,
                m_overlayFlipY ? 1f : 0f,
                m_overlayFlipX ? -1f : 1f,
                m_overlayFlipY ? -1f : 1f);
            m_cameraRawImage.enabled = false;

            var markerRootObject = new GameObject("MarkerOverlay");
            markerRootObject.transform.SetParent(imageObject.transform, false);
            m_markerRoot = markerRootObject.AddComponent<RectTransform>();
            m_markerRoot.anchorMin = Vector2.zero;
            m_markerRoot.anchorMax = Vector2.one;
            m_markerRoot.offsetMin = Vector2.zero;
            m_markerRoot.offsetMax = Vector2.zero;
            m_robotMarkerOverlay = MarkerOverlay.Create(m_markerRoot, "RobotMarker", lineThickness);
            m_tableMarkerOverlay = MarkerOverlay.Create(m_markerRoot, "TableMarker", lineThickness);

            var statusObject = new GameObject("StatusText");
            statusObject.transform.SetParent(canvasObject.transform, false);
            var statusRect = statusObject.AddComponent<RectTransform>();
            statusRect.anchorMin = new Vector2(0f, 1f);
            statusRect.anchorMax = new Vector2(1f, 1f);
            statusRect.pivot = new Vector2(0.5f, 1f);
            statusRect.anchoredPosition = new Vector2(0f, -8f);
            statusRect.sizeDelta = new Vector2(0f, 132f);
            m_statusText = statusObject.AddComponent<Text>();
            m_statusText.alignment = TextAnchor.MiddleCenter;
            m_statusText.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            m_statusText.fontSize = 28;
            m_statusText.color = Color.green;
            m_statusText.verticalOverflow = VerticalWrapMode.Overflow;
        }

        private void CreateSaveControls()
        {
            if (m_head == null)
            {
                return;
            }

            m_buttonMaterial = CreateMaterial(new Color(0.16f, 0.16f, 0.16f, 0.95f));
            m_buttonHoverMaterial = CreateMaterial(new Color(0.1f, 0.55f, 1f, 0.95f));
            m_buttonActiveMaterial = CreateMaterial(new Color(0.1f, 0.85f, 0.25f, 0.95f));
            m_leftRayLine = CreateLineRenderer(
                "RobotMarkerCalibrationLeftRay",
                CreateMaterial(new Color(1f, 0.2f, 1f, 0.95f)),
                0.004f);
            m_rightRayLine = CreateLineRenderer(
                "RobotMarkerCalibrationRightRay",
                CreateMaterial(new Color(0.1f, 0.85f, 1f, 0.95f)),
                0.004f);

            var rootObject = new GameObject("RobotMarkerCalibrationSaveControls");
            m_saveControlsRoot = rootObject.transform;
            UpdateSaveControlsPose();

            m_saveButtonRenderer = CreateSaveControlButton(
                rootObject.transform,
                "RobotMarkerCalibrationSaveButton",
                new Vector3(-0.33f, 0f, 0f),
                "Save",
                SaveControlAction.Save,
                out m_saveButtonText);
            m_removeRecentButtonRenderer = CreateSaveControlButton(
                rootObject.transform,
                "RobotMarkerCalibrationRemoveRecentButton",
                new Vector3(0.33f, 0f, 0f),
                "Remove\nrecent",
                SaveControlAction.RemoveRecent,
                out m_removeRecentButtonText);
        }

        private Renderer CreateSaveControlButton(
            Transform parent,
            string name,
            Vector3 localPosition,
            string label,
            SaveControlAction action,
            out TextMesh textMesh)
        {
            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = name;
            button.transform.SetParent(parent, false);
            button.transform.localPosition = localPosition;
            button.transform.localRotation = Quaternion.identity;
            button.transform.localScale = new Vector3(0.62f, 0.16f, 0.02f);
            var renderer = button.GetComponent<Renderer>();
            renderer.sharedMaterial = m_buttonMaterial;
            m_saveButtonColliders[button.GetComponent<Collider>()] = action;

            var textObject = new GameObject($"{name}Text");
            textObject.transform.SetParent(parent, false);
            textObject.transform.localPosition = localPosition + new Vector3(0f, 0f, -0.018f);
            textObject.transform.localRotation = Quaternion.identity;
            textObject.transform.localScale = Vector3.one * 0.012f;
            textMesh = textObject.AddComponent<TextMesh>();
            textMesh.anchor = TextAnchor.MiddleCenter;
            textMesh.alignment = TextAlignment.Center;
            textMesh.fontSize = 42;
            textMesh.color = Color.white;
            textMesh.text = label;
            return renderer;
        }

        private void UpdateSaveControlsPose()
        {
            if (m_head == null || m_saveControlsRoot == null)
            {
                return;
            }

            m_saveControlsRoot.position = m_head.TransformPoint(m_saveButtonLocalPosition);
            m_saveControlsRoot.rotation = ControlPanelRotation();
        }

        private Quaternion ControlPanelRotation()
        {
            var forward = m_head == null
                ? Vector3.forward
                : Vector3.ProjectOnPlane(m_head.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f && m_head != null)
            {
                forward = m_head.forward;
            }

            return Quaternion.LookRotation(forward.normalized, Vector3.up);
        }

        private void UpdateRayLine(Transform rayTransform, LineRenderer line)
        {
            if (line == null)
            {
                return;
            }

            if (rayTransform == null)
            {
                line.enabled = false;
                return;
            }

            var start = rayTransform.position;
            var end = Physics.Raycast(start, rayTransform.forward, out var hit, m_rayMaxDistance)
                ? hit.point
                : start + rayTransform.forward * m_rayMaxDistance;
            line.enabled = true;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private bool TryRaycastSaveControl(Transform rayTransform, out SaveControlAction action)
        {
            action = SaveControlAction.None;
            if (rayTransform == null)
            {
                return false;
            }

            if (!Physics.Raycast(rayTransform.position, rayTransform.forward, out var hit, m_rayMaxDistance) ||
                !m_saveButtonColliders.TryGetValue(hit.collider, out action))
            {
                action = SaveControlAction.None;
                return false;
            }

            return true;
        }

        private void SetSaveControlMaterials(bool hovering, SaveControlAction action)
        {
            SetSaveControlMaterial(m_saveButtonRenderer, hovering, action, SaveControlAction.Save);
            SetSaveControlMaterial(
                m_removeRecentButtonRenderer,
                hovering,
                action,
                SaveControlAction.RemoveRecent);
        }

        private void SetSaveControlMaterial(
            Renderer renderer,
            bool hovering,
            SaveControlAction hoveredAction,
            SaveControlAction targetAction)
        {
            if (renderer == null)
            {
                return;
            }

            renderer.sharedMaterial = m_blockSaveButton && hoveredAction == targetAction
                ? m_buttonActiveMaterial
                : hovering && hoveredAction == targetAction
                    ? m_buttonHoverMaterial
                    : m_buttonMaterial;
        }

        private void SetSaveControlText(SaveControlAction action, string text)
        {
            var target = action == SaveControlAction.Save
                ? m_saveButtonText
                : m_removeRecentButtonText;
            if (target != null)
            {
                target.text = text;
            }
        }

        private void SetOverlayAspect(int width, int height)
        {
            if (width <= 0 || height <= 0)
            {
                return;
            }

            var canvasRect = m_markerRoot.GetComponentInParent<Canvas>().GetComponent<RectTransform>();
            canvasRect.sizeDelta = new Vector2(m_overlaySize.y * width / height, m_overlaySize.y);
        }

        private void UpdateRawOverlayVisibility()
        {
            m_robotMarkerOverlay.SetVisible(m_previewVisible && m_hasRobotMarker);
            m_tableMarkerOverlay.SetVisible(m_previewVisible && m_hasTableMarker);
        }

        private OverlayMarkerPoints CalculateOverlayPoints(
            float[] markerCorners,
            float[] axisPoints,
            int imageWidth,
            int imageHeight)
        {
            var overlaySize = m_markerRoot.rect.size;
            var p0 = PixelToOverlayPoint(markerCorners[0], markerCorners[1], imageWidth, imageHeight, overlaySize);
            var p1 = PixelToOverlayPoint(markerCorners[2], markerCorners[3], imageWidth, imageHeight, overlaySize);
            var p2 = PixelToOverlayPoint(markerCorners[4], markerCorners[5], imageWidth, imageHeight, overlaySize);
            var p3 = PixelToOverlayPoint(markerCorners[6], markerCorners[7], imageWidth, imageHeight, overlaySize);
            var origin = PixelToOverlayPoint(axisPoints[0], axisPoints[1], imageWidth, imageHeight, overlaySize);
            var axisX = PixelToOverlayPoint(axisPoints[2], axisPoints[3], imageWidth, imageHeight, overlaySize);
            var axisY = PixelToOverlayPoint(axisPoints[4], axisPoints[5], imageWidth, imageHeight, overlaySize);
            var axisZ = PixelToOverlayPoint(axisPoints[6], axisPoints[7], imageWidth, imageHeight, overlaySize);
            return new OverlayMarkerPoints(p0, p1, p2, p3, origin, axisX, axisY, axisZ);
        }

        private Vector2 PixelToOverlayPoint(
            float x,
            float y,
            int imageWidth,
            int imageHeight,
            Vector2 overlaySize)
        {
            var normalizedX = x / Mathf.Max(1, imageWidth);
            var normalizedY = y / Mathf.Max(1, imageHeight);
            if (m_overlayFlipX)
            {
                normalizedX = 1f - normalizedX;
            }

            if (m_overlayFlipY)
            {
                normalizedY = 1f - normalizedY;
            }

            return new Vector2(
                (normalizedX - 0.5f) * overlaySize.x,
                (normalizedY - 0.5f) * overlaySize.y);
        }

        private void UpdatePassthroughMarkerVisual(
            ref LineRenderer[] borderLines,
            ref LineRenderer[] axisLines,
            string prefix,
            RobotMarkerCalibrationMarkerObservation marker,
            float markerSizeMeters,
            Color borderColor)
        {
            EnsurePassthroughMarkerVisualLines(ref borderLines, ref axisLines, prefix, borderColor);
            if (marker == null)
            {
                SetLinesVisible(borderLines, false);
                SetLinesVisible(axisLines, false);
                return;
            }

            SetMarkerBorder(borderLines, marker.vrMarker, markerSizeMeters);
            SetPoseAxes(axisLines, marker.vrMarker, m_markerAxisLengthMeters);
        }

        private static void EnsurePassthroughMarkerVisualLines(
            ref LineRenderer[] borderLines,
            ref LineRenderer[] axisLines,
            string prefix,
            Color borderColor)
        {
            borderLines ??= CreateMarkerBorderLines(
                $"{prefix}Border",
                CreateMaterial(borderColor),
                0.002f);
            axisLines ??= CreatePoseAxisLines(
                $"{prefix}Axis",
                0.0025f,
                new[] { Color.red, Color.green, Color.blue });
        }

        private void EnsureAxisDiagnosticLines()
        {
            m_detectedRobotMarkerAxes ??= CreatePoseAxisLines(
                "DetectedRobotMarker",
                0.004f,
                new[] { Color.red, Color.green, Color.blue });
            m_inferredRightTcpAxes ??= CreatePoseAxisLines(
                "InferredRobotMarker",
                0.002f,
                new[]
                {
                    new Color(1f, 0.55f, 0.55f, 0.95f),
                    new Color(0.55f, 1f, 0.55f, 0.95f),
                    new Color(0.55f, 0.75f, 1f, 0.95f)
                });
        }

        private static LineRenderer[] CreateMarkerBorderLines(
            string prefix,
            Material material,
            float width)
        {
            return new[]
            {
                CreateLineRenderer($"{prefix}_0", material, width),
                CreateLineRenderer($"{prefix}_1", material, width),
                CreateLineRenderer($"{prefix}_2", material, width),
                CreateLineRenderer($"{prefix}_3", material, width)
            };
        }

        private static LineRenderer[] CreatePoseAxisLines(string prefix, float width, Color[] colors)
        {
            return new[]
            {
                CreateLineRenderer($"{prefix}_X", CreateMaterial(colors[0]), width),
                CreateLineRenderer($"{prefix}_Y", CreateMaterial(colors[1]), width),
                CreateLineRenderer($"{prefix}_Z", CreateMaterial(colors[2]), width)
            };
        }

        private static void SetMarkerBorder(
            LineRenderer[] lines,
            RobotMarkerCalibrationPose pose,
            float markerSizeMeters)
        {
            var half = markerSizeMeters * 0.5f;
            var right = pose.rotation * Vector3.right * half;
            var up = pose.rotation * Vector3.up * half;
            var p0 = pose.position - right + up;
            var p1 = pose.position + right + up;
            var p2 = pose.position + right - up;
            var p3 = pose.position - right - up;
            SetWorldLine(lines[0], p0, p1);
            SetWorldLine(lines[1], p1, p2);
            SetWorldLine(lines[2], p2, p3);
            SetWorldLine(lines[3], p3, p0);
        }

        private static void SetPoseAxes(
            LineRenderer[] axes,
            RobotMarkerCalibrationPose pose,
            float length)
        {
            var origin = pose.position;
            SetWorldLine(axes[0], origin, origin + pose.rotation * Vector3.right * length);
            SetWorldLine(axes[1], origin, origin + pose.rotation * Vector3.up * length);
            SetWorldLine(axes[2], origin, origin + pose.rotation * Vector3.forward * length);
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

        private enum SaveControlAction
        {
            None,
            Save,
            RemoveRecent
        }

        private readonly struct OverlayMarkerPoints
        {
            public readonly Vector2 p0;
            public readonly Vector2 p1;
            public readonly Vector2 p2;
            public readonly Vector2 p3;
            public readonly Vector2 origin;
            public readonly Vector2 axisX;
            public readonly Vector2 axisY;
            public readonly Vector2 axisZ;

            public OverlayMarkerPoints(
                Vector2 p0,
                Vector2 p1,
                Vector2 p2,
                Vector2 p3,
                Vector2 origin,
                Vector2 axisX,
                Vector2 axisY,
                Vector2 axisZ)
            {
                this.p0 = p0;
                this.p1 = p1;
                this.p2 = p2;
                this.p3 = p3;
                this.origin = origin;
                this.axisX = axisX;
                this.axisY = axisY;
                this.axisZ = axisZ;
            }
        }

        private sealed class MarkerOverlay
        {
            private readonly GameObject m_root;
            private readonly RectTransform[] m_lines;
            private readonly RectTransform[] m_axisLines;
            private readonly Text[] m_axisLabels;
            private readonly Text m_label;
            private readonly float m_thickness;

            private MarkerOverlay(
                GameObject root,
                RectTransform[] lines,
                RectTransform[] axisLines,
                Text[] axisLabels,
                Text label,
                float thickness)
            {
                m_root = root;
                m_lines = lines;
                m_axisLines = axisLines;
                m_axisLabels = axisLabels;
                m_label = label;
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

                var lines = new RectTransform[4];
                for (var index = 0; index < lines.Length; index++)
                {
                    var lineObject = new GameObject($"Line_{index}");
                    lineObject.transform.SetParent(root.transform, false);
                    lines[index] = lineObject.AddComponent<RectTransform>();
                    lineObject.AddComponent<Image>().color = index == 0 ? Color.red : Color.green;
                }

                var axisColors = new[] { Color.red, Color.green, Color.blue };
                var axisNames = new[] { "+X", "+Y", "+Z" };
                var axisLines = new RectTransform[3];
                var axisLabels = new Text[3];
                for (var index = 0; index < axisLines.Length; index++)
                {
                    var lineObject = new GameObject($"Axis_{index}");
                    lineObject.transform.SetParent(root.transform, false);
                    axisLines[index] = lineObject.AddComponent<RectTransform>();
                    lineObject.AddComponent<Image>().color = axisColors[index];

                    var labelObject = new GameObject($"AxisLabel_{axisNames[index]}");
                    labelObject.transform.SetParent(root.transform, false);
                    var labelRect = labelObject.AddComponent<RectTransform>();
                    labelRect.sizeDelta = new Vector2(44f, 24f);
                    var label = labelObject.AddComponent<Text>();
                    label.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
                    label.fontSize = 20;
                    label.alignment = TextAnchor.MiddleCenter;
                    label.color = axisColors[index];
                    label.text = axisNames[index];
                    axisLabels[index] = label;
                }

                var idObject = new GameObject("Id");
                idObject.transform.SetParent(root.transform, false);
                var idRect = idObject.AddComponent<RectTransform>();
                idRect.sizeDelta = new Vector2(120f, 32f);
                var idLabel = idObject.AddComponent<Text>();
                idLabel.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
                idLabel.fontSize = 28;
                idLabel.alignment = TextAnchor.MiddleCenter;
                idLabel.color = Color.yellow;
                return new MarkerOverlay(root, lines, axisLines, axisLabels, idLabel, thickness);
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
                SetLine(m_lines[0], p0, p1);
                SetLine(m_lines[1], p1, p2);
                SetLine(m_lines[2], p2, p3);
                SetLine(m_lines[3], p3, p0);
                SetLine(m_axisLines[0], origin, axisX);
                SetLine(m_axisLines[1], origin, axisY);
                SetLine(m_axisLines[2], origin, axisZ);
                SetAxisLabel(m_axisLabels[0], axisX, origin);
                SetAxisLabel(m_axisLabels[1], axisY, origin);
                SetAxisLabel(m_axisLabels[2], axisZ, origin);
                m_label.text = id.ToString();
                m_label.rectTransform.anchoredPosition = (p0 + p1 + p2 + p3) * 0.25f;
            }

            private static void SetAxisLabel(Text label, Vector2 axisEnd, Vector2 origin)
            {
                var direction = axisEnd - origin;
                var offset = direction.sqrMagnitude > 0.01f
                    ? direction.normalized * 18f
                    : Vector2.zero;
                label.rectTransform.anchoredPosition = axisEnd + offset;
            }

            private void SetLine(RectTransform line, Vector2 start, Vector2 end)
            {
                var delta = end - start;
                line.anchoredPosition = (start + end) * 0.5f;
                line.sizeDelta = new Vector2(delta.magnitude, m_thickness);
                line.localRotation = Quaternion.Euler(
                    0f,
                    0f,
                    Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg);
            }
        }
    }
}
