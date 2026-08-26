// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.TableCalibration
{
    internal sealed class TableCalibrationView
    {
        private readonly Transform m_head;
        private readonly Transform m_leftController;
        private readonly Transform m_rightController;
        private readonly Vector2 m_overlaySize;
        private readonly bool m_overlayFlipX;
        private readonly bool m_overlayFlipY;
        private readonly float m_axisLengthMeters;
        private readonly float m_hoverActivationSeconds;
        private readonly float m_rayMaxDistance;
        private readonly Vector3 m_saveButtonLocalPosition;
        private readonly Dictionary<Collider, SaveControlAction> m_saveButtonColliders = new();

        private RectTransform m_markerRoot;
        private RawImage m_cameraRawImage;
        private Text m_cameraFovText;
        private Text m_statusText;
        private MarkerOverlay m_markerOverlay;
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
        private LineRenderer[] m_worldMarkerBorderLines;
        private LineRenderer[] m_worldMarkerAxisLines;
        private readonly List<LineRenderer[]> m_worldRobotBaseAxisLines = new();
        private bool m_previewVisible;
        private bool m_hasMarker;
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
        public bool IsControlHoverActive =>
            m_hoveringSaveButton && !m_saveInProgress;
        public bool IsSaving => m_saveInProgress;

        public TableCalibrationView(
            Transform head,
            Transform leftController,
            Transform rightController,
            Vector3 overlayLocalPosition,
            Vector2 overlaySize,
            float overlayScale,
            bool overlayFlipX,
            bool overlayFlipY,
            float lineThickness,
            float axisLengthMeters,
            float hoverActivationSeconds,
            float rayMaxDistance,
            Vector3 saveButtonLocalPosition,
            bool createSaveControls = true)
        {
            m_head = head;
            m_leftController = leftController;
            m_rightController = rightController;
            m_overlaySize = overlaySize;
            m_overlayFlipX = overlayFlipX;
            m_overlayFlipY = overlayFlipY;
            m_axisLengthMeters = axisLengthMeters;
            m_hoverActivationSeconds = hoverActivationSeconds;
            m_rayMaxDistance = rayMaxDistance;
            m_saveButtonLocalPosition = saveButtonLocalPosition;

            CreateOverlay(overlayLocalPosition, overlayScale, lineThickness);
            if (createSaveControls)
            {
                CreateSaveControls();
            }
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
            Vector2 fieldOfView,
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

            var imageVisible = m_previewVisible && cameraReady && m_cameraRawImage.texture != null;
            m_cameraRawImage.enabled = imageVisible;
            m_cameraFovText.enabled = imageVisible;
            if (imageVisible)
            {
                m_cameraFovText.text =
                    $"LEFT CAMERA FOV\nH  {fieldOfView.x:F2} deg\nV  {fieldOfView.y:F2} deg";
            }

            m_previewVisible = imageVisible;
            m_markerOverlay.SetVisible(m_previewVisible && m_hasMarker);
        }

        public void UpdateMarkerVisual(
            TableCalibrationMarkerObservation observation,
            int markerId,
            float markerSizeMeters)
        {
            m_hasMarker = true;
            UpdateMarkerOverlay(
                markerId,
                observation.markerCorners,
                observation.axisPoints,
                observation.resolution.x,
                observation.resolution.y);
            m_markerOverlay.SetVisible(m_previewVisible && m_hasMarker);

            EnsureWorldMarkerVisualLines();
            SetMarkerBorder(m_worldMarkerBorderLines, observation.vrTableMarker, markerSizeMeters);
            SetPoseAxes(m_worldMarkerAxisLines, observation.vrTableMarker, m_axisLengthMeters);
        }

        public void HideMarkerVisual()
        {
            EnsureWorldMarkerVisualLines();
            m_hasMarker = false;
            m_markerOverlay.SetVisible(false);
            SetLinesVisible(m_worldMarkerBorderLines, false);
            SetLinesVisible(m_worldMarkerAxisLines, false);
        }

        public void AddRobotBaseVisual(
            TableCalibrationPose pose,
            int sampleIndex)
        {
            var axes = CreatePoseAxisLines(
                $"TableCalibrationRobotBaseAxis_{sampleIndex:D3}",
                0.004f,
                new[] { Color.red, Color.green, Color.blue });
            SetPoseAxes(axes, pose, m_axisLengthMeters * 3f);
            m_worldRobotBaseAxisLines.Add(axes);
        }

        public void RemoveMostRecentRobotBaseVisual()
        {
            if (m_worldRobotBaseAxisLines.Count == 0)
            {
                return;
            }

            var index = m_worldRobotBaseAxisLines.Count - 1;
            foreach (var axis in m_worldRobotBaseAxisLines[index])
            {
                if (axis != null)
                {
                    UnityEngine.Object.Destroy(axis.gameObject);
                }
            }

            m_worldRobotBaseAxisLines.RemoveAt(index);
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
            var canvasObject = new GameObject("TableCalibrationOverlayCanvas");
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

            var fovTextObject = new GameObject("CameraFovText");
            fovTextObject.transform.SetParent(canvasObject.transform, false);
            var fovTextRect = fovTextObject.AddComponent<RectTransform>();
            fovTextRect.anchorMin = new Vector2(1f, 0.5f);
            fovTextRect.anchorMax = new Vector2(1f, 0.5f);
            fovTextRect.pivot = new Vector2(0f, 0.5f);
            fovTextRect.anchoredPosition = new Vector2(24f, 0f);
            fovTextRect.sizeDelta = new Vector2(320f, 160f);
            m_cameraFovText = fovTextObject.AddComponent<Text>();
            m_cameraFovText.alignment = TextAnchor.MiddleLeft;
            m_cameraFovText.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            m_cameraFovText.fontSize = 30;
            m_cameraFovText.color = Color.white;
            m_cameraFovText.verticalOverflow = VerticalWrapMode.Overflow;
            m_cameraFovText.enabled = false;
            var fovTextOutline = fovTextObject.AddComponent<Outline>();
            fovTextOutline.effectColor = Color.black;
            fovTextOutline.effectDistance = new Vector2(2f, -2f);

            var markerRootObject = new GameObject("MarkerOverlay");
            markerRootObject.transform.SetParent(imageObject.transform, false);
            m_markerRoot = markerRootObject.AddComponent<RectTransform>();
            m_markerRoot.anchorMin = Vector2.zero;
            m_markerRoot.anchorMax = Vector2.one;
            m_markerRoot.offsetMin = Vector2.zero;
            m_markerRoot.offsetMax = Vector2.zero;
            m_markerOverlay = MarkerOverlay.Create(m_markerRoot, "TableMarker", lineThickness);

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
                "TableCalibrationLeftRay",
                CreateMaterial(new Color(1f, 0.2f, 1f, 0.95f)),
                0.004f);
            m_rightRayLine = CreateLineRenderer(
                "TableCalibrationRightRay",
                CreateMaterial(new Color(0.1f, 0.85f, 1f, 0.95f)),
                0.004f);

            var rootObject = new GameObject("TableCalibrationSaveControls");
            m_saveControlsRoot = rootObject.transform;
            UpdateSaveControlsPose();

            m_saveButtonRenderer = CreateSaveControlButton(
                rootObject.transform,
                "TableCalibrationSaveButton",
                new Vector3(-0.33f, 0f, 0f),
                "Save",
                SaveControlAction.Save,
                out m_saveButtonText);
            m_removeRecentButtonRenderer = CreateSaveControlButton(
                rootObject.transform,
                "TableCalibrationRemoveRecentButton",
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

        private void UpdateMarkerOverlay(
            int markerId,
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
            m_markerOverlay.SetMarker(markerId, p0, p1, p2, p3, origin, axisX, axisY, axisZ);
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

        private void EnsureWorldMarkerVisualLines()
        {
            m_worldMarkerBorderLines ??= CreateMarkerBorderLines(
                "TableCalibrationTableMarkerBorder",
                CreateMaterial(Color.yellow),
                0.002f);
            m_worldMarkerAxisLines ??= CreatePoseAxisLines(
                "TableCalibrationTableMarkerAxis",
                0.0025f,
                new[] { Color.red, Color.green, Color.blue });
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
            TableCalibrationPose pose,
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
            TableCalibrationPose pose,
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
