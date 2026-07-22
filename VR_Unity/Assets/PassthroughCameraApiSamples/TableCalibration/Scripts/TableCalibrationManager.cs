// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.TableCalibration
{
    [MetaCodeSample("PassthroughCameraApiSamples-TableCalibration")]
    public class TableCalibrationManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_targetMarkerId = 1;
        [SerializeField] private float m_markerSizeMeters = 0.08f;
        [SerializeField] private float m_axisLengthMeters = 0.04f;
        [SerializeField] private float m_detectionIntervalSeconds = 0.05f;
        [SerializeField] private Vector3 m_overlayLocalPosition = new(0f, 0f, 1.1f);
        [SerializeField] private Vector2 m_overlaySize = new(960f, 720f);
        [SerializeField] private float m_overlayScale = 0.001f;
        [SerializeField] private bool m_overlayFlipX;
        [SerializeField] private bool m_overlayFlipY;
        [SerializeField] private float m_lineThickness = 2f;
        [SerializeField] private float m_hoverActivationSeconds = 2f;
        [SerializeField] private float m_rayMaxDistance = 5f;
        [SerializeField] private Vector3 m_saveButtonLocalPosition = new(0f, 0.05f, 1.2f);
        [SerializeField] private string m_captureDirectoryName = "TableCalibrationCaptures";
        [SerializeField] private string m_meanVrTableMarkerOutputFileName = "T_VR_TableMarker.json";
        [SerializeField] private int m_detectionDownsampleFactor = 1;
        [SerializeField] private float m_performanceLogIntervalSeconds = 1f;
        [SerializeField] private int m_debugImageSaveCount;
        [SerializeField] private float m_debugImageSaveIntervalSeconds = 1f;
        [SerializeField] private float m_cameraBoundsDistanceMeters = 1f;
        [SerializeField] private int m_cameraBoundsDashesPerEdge = 16;

        private RectTransform m_markerRoot;
        private RawImage m_cameraRawImage;
        private Text m_cameraFovText;
        private Text m_statusText;
        private MarkerOverlay m_markerOverlay;
        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private readonly Dictionary<Collider, SaveControlAction> m_saveButtonColliders = new();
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
        private LineRenderer[] m_tableMarkerBorderLines;
        private LineRenderer[] m_tableMarkerAxisLines;
        private LineRenderer[] m_cameraBoundsDashLines;
        private string m_sessionDir;
        private SessionMetadata m_sessionMetadata;
        private float m_nextDetectionTime;
        private float[] m_markerCorners;
        private float[] m_axisPoints;
        private float[] m_markerPose;
        private bool m_hasCurrentMarker;
        private bool m_hoveringSaveButton;
        private bool m_blockSaveButton;
        private SaveControlAction m_hoveredSaveControl = SaveControlAction.None;
        private float m_hoverStartedAt;
        private int m_nextSampleIndex;
        private string m_lastStatusMessage;
        private string m_lastJsonSaveStatus;
        private string m_lastNativeDiagnostic;
        private int m_savedDebugImageCount;
        private float m_nextDebugImageSaveTime;
        private float m_nextPerformanceLogTime;
        private Color32[] m_fullResolutionPixels;
        private Color32[] m_detectionPixels;
        private ArucoDictionary m_currentDetectionDictionary;
        private MarkerDetectionSnapshot m_currentMarker;

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            CreateSession();
            CreateOverlay();
            CreateSaveControls();

            while (!IsCameraReady(m_cameraAccess))
            {
                SetStatus("Waiting for camera...");
                yield return null;
            }

            var texture = m_cameraAccess.GetTexture();
            var resolution = m_cameraAccess.CurrentResolution;
            m_cameraRawImage.texture = texture;
            SetOverlayAspect(resolution.x, resolution.y);
            LogCameraInputConfiguration(texture, resolution);
            SetStatus($"Table marker ID {m_targetMarkerId}\nSamples: 0");
        }

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("TableCalibration disabled OVRManager.AllowRecenter for calibration stability.");
        }

        private void Update()
        {
            UpdateSaveControlsPose();
            UpdateRayVisuals();
            UpdateRawCameraPreview();

            if (!IsCameraReady(m_cameraAccess))
            {
                HandleSaveHover();
                return;
            }

            if (Time.unscaledTime >= m_nextDetectionTime)
            {
                DetectTableMarker();
            }

            HandleSaveHover();
        }

        private void DetectTableMarker()
        {
            m_nextDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_detectionIntervalSeconds);

            var frameStartedAt = Time.realtimeSinceStartupAsDouble;
            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var colors = m_cameraAccess.GetColors();
            var readbackFinishedAt = Time.realtimeSinceStartupAsDouble;
            var pixels = CopyPixels(colors, pixelCount, ref m_fullResolutionPixels);
            var copyFinishedAt = Time.realtimeSinceStartupAsDouble;
            var detectionPixels = PrepareDetectionPixels(pixels, resolution, out var detectionResolution);
            var downsampleFinishedAt = Time.realtimeSinceStartupAsDouble;
            var cameraMatrix = CameraMatrixFromIntrinsics(m_cameraAccess, resolution);
            var detectionCameraMatrix = cameraMatrix.Scale(
                (float)detectionResolution.x / Mathf.Max(1, resolution.x),
                (float)detectionResolution.y / Mathf.Max(1, resolution.y));
            UpdateCameraBoundsVisual(resolution, cameraMatrix);
            m_currentDetectionDictionary = m_arucoDictionary;
            var succeeded = ArucoNative.TryDetectMarkerPose(
                detectionPixels,
                detectionResolution.x,
                detectionResolution.y,
                m_arucoDictionary,
                m_targetMarkerId,
                m_markerSizeMeters,
                detectionCameraMatrix.fx,
                detectionCameraMatrix.fy,
                detectionCameraMatrix.cx,
                detectionCameraMatrix.cy,
                m_axisLengthMeters,
                m_markerCorners,
                m_axisPoints,
                m_markerPose);
            var opencvFinishedAt = Time.realtimeSinceStartupAsDouble;
            if (succeeded)
            {
                ScaleDetectionPointsToSourceResolution(detectionResolution, resolution);
            }
            var postProcessingFinishedAt = Time.realtimeSinceStartupAsDouble;

            UpdateCurrentMarkerSnapshot(succeeded, resolution, cameraMatrix);
            m_hasCurrentMarker = succeeded;
            UpdatePassthroughMarkerVisual(succeeded, m_currentMarker?.vrTableMarker ?? default, m_markerSizeMeters);
            SetStatus(succeeded
                ? $"Table marker {m_targetMarkerId}\n{m_currentDetectionDictionary}\nSamples: {m_sessionMetadata.samples.Count}"
                : BuildDetectionFailureStatus());
            LogDetectionPerformance(
                succeeded,
                resolution,
                detectionResolution,
                readbackFinishedAt - frameStartedAt,
                copyFinishedAt - readbackFinishedAt,
                downsampleFinishedAt - copyFinishedAt,
                opencvFinishedAt - downsampleFinishedAt,
                postProcessingFinishedAt - opencvFinishedAt,
                postProcessingFinishedAt - frameStartedAt);
            LogDetectionDiagnostic(succeeded, detectionResolution, detectionPixels.Length);
            SaveDebugCameraImage(pixels, resolution, succeeded);
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCameraAccess(configured);
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == PassthroughCameraAccess.CameraPositionType.Left)
                {
                    ConfigureCameraAccess(cameraAccess);
                    return cameraAccess;
                }
            }

            var go = new GameObject("TableCalibrationCameraAccess");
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

        private void CreateOverlay()
        {
            m_markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_markerPose = new float[ArucoNative.PoseFloatsPerMarker];
            var centerEye = GameObject.Find("CenterEyeAnchor");
            var canvasGo = new GameObject("TableCalibrationOverlayCanvas");
            if (centerEye != null)
            {
                canvasGo.transform.SetParent(centerEye.transform, false);
            }
            canvasGo.transform.localPosition = m_overlayLocalPosition;
            canvasGo.transform.localRotation = Quaternion.identity;
            canvasGo.transform.localScale = Vector3.one * m_overlayScale;

            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvasGo.AddComponent<CanvasScaler>();
            canvasGo.AddComponent<GraphicRaycaster>();

            var canvasRect = canvasGo.GetComponent<RectTransform>();
            canvasRect.sizeDelta = m_overlaySize;

            var imageGo = new GameObject("CameraImage");
            imageGo.transform.SetParent(canvasGo.transform, false);
            var imageRect = imageGo.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_cameraRawImage = imageGo.AddComponent<RawImage>();
            m_cameraRawImage.raycastTarget = false;
            m_cameraRawImage.uvRect = new Rect(
                m_overlayFlipX ? 1f : 0f,
                m_overlayFlipY ? 1f : 0f,
                m_overlayFlipX ? -1f : 1f,
                m_overlayFlipY ? -1f : 1f);
            m_cameraRawImage.enabled = false;

            var fovTextGo = new GameObject("CameraFovText");
            fovTextGo.transform.SetParent(canvasGo.transform, false);
            var fovTextRect = fovTextGo.AddComponent<RectTransform>();
            fovTextRect.anchorMin = new Vector2(1f, 0.5f);
            fovTextRect.anchorMax = new Vector2(1f, 0.5f);
            fovTextRect.pivot = new Vector2(0f, 0.5f);
            fovTextRect.anchoredPosition = new Vector2(24f, 0f);
            fovTextRect.sizeDelta = new Vector2(320f, 160f);
            m_cameraFovText = fovTextGo.AddComponent<Text>();
            m_cameraFovText.alignment = TextAnchor.MiddleLeft;
            m_cameraFovText.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            m_cameraFovText.fontSize = 30;
            m_cameraFovText.color = Color.white;
            m_cameraFovText.verticalOverflow = VerticalWrapMode.Overflow;
            m_cameraFovText.enabled = false;
            var fovTextOutline = fovTextGo.AddComponent<Outline>();
            fovTextOutline.effectColor = Color.black;
            fovTextOutline.effectDistance = new Vector2(2f, -2f);

            var markerRootGo = new GameObject("MarkerOverlay");
            markerRootGo.transform.SetParent(imageGo.transform, false);
            m_markerRoot = markerRootGo.AddComponent<RectTransform>();
            m_markerRoot.anchorMin = Vector2.zero;
            m_markerRoot.anchorMax = Vector2.one;
            m_markerRoot.offsetMin = Vector2.zero;
            m_markerRoot.offsetMax = Vector2.zero;

            m_markerOverlay = MarkerOverlay.Create(m_markerRoot, "TableMarker", m_lineThickness);
            m_markerOverlay.SetVisible(false);

            var statusGo = new GameObject("StatusText");
            statusGo.transform.SetParent(canvasGo.transform, false);
            var statusRect = statusGo.AddComponent<RectTransform>();
            statusRect.anchorMin = new Vector2(0f, 1f);
            statusRect.anchorMax = new Vector2(1f, 1f);
            statusRect.pivot = new Vector2(0.5f, 1f);
            statusRect.anchoredPosition = new Vector2(0f, -8f);
            statusRect.sizeDelta = new Vector2(0f, 132f);
            m_statusText = statusGo.AddComponent<Text>();
            m_statusText.alignment = TextAnchor.MiddleCenter;
            m_statusText.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
            m_statusText.fontSize = 28;
            m_statusText.color = Color.green;
            m_statusText.verticalOverflow = VerticalWrapMode.Overflow;
        }

        private void UpdateRawCameraPreview()
        {
            if (m_cameraRawImage == null)
            {
                return;
            }

            var showPreview = IsCameraReady(m_cameraAccess) &&
                              (OVRInput.Get(OVRInput.RawButton.A) || OVRInput.Get(OVRInput.RawButton.X));
            if (showPreview && m_cameraRawImage.texture == null)
            {
                m_cameraRawImage.texture = m_cameraAccess.GetTexture();
            }

            var previewVisible = showPreview && m_cameraRawImage.texture != null;
            m_cameraRawImage.enabled = previewVisible;
            UpdateCameraFovText(previewVisible);
        }

        private void UpdateCameraFovText(bool visible)
        {
            if (m_cameraFovText == null)
            {
                return;
            }

            m_cameraFovText.enabled = visible;
            if (!visible)
            {
                return;
            }

            var leftRay = m_cameraAccess.ViewportPointToRay(new Vector2(0f, 0.5f));
            var rightRay = m_cameraAccess.ViewportPointToRay(new Vector2(1f, 0.5f));
            var bottomRay = m_cameraAccess.ViewportPointToRay(new Vector2(0.5f, 0f));
            var topRay = m_cameraAccess.ViewportPointToRay(new Vector2(0.5f, 1f));
            var horizontalFov = Vector3.Angle(leftRay.direction, rightRay.direction);
            var verticalFov = Vector3.Angle(bottomRay.direction, topRay.direction);
            m_cameraFovText.text = $"LEFT CAMERA FOV\nH  {horizontalFov:F2} deg\nV  {verticalFov:F2} deg";
        }

        private void CreateSession()
        {
            var sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            m_sessionDir = Path.Combine(Application.persistentDataPath, m_captureDirectoryName, sessionId);
            Directory.CreateDirectory(m_sessionDir);
            m_sessionMetadata = new SessionMetadata
            {
                session_id = sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                dictionary = m_arucoDictionary.ToString(),
                marker_id = m_targetMarkerId,
                marker_size_m = m_markerSizeMeters,
                samples = new List<CalibrationSampleMetadata>()
            };
            Debug.Log($"Base calibration output will be saved to: {m_sessionDir}");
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
            m_leftRayLine = CreateLineRenderer("TableCalibrationLeftRay", CreateMaterial(new Color(1f, 0.2f, 1f, 0.95f)), 0.004f);
            m_rightRayLine = CreateLineRenderer("TableCalibrationRightRay", CreateMaterial(new Color(0.1f, 0.85f, 1f, 0.95f)), 0.004f);

            var root = new GameObject("TableCalibrationSaveControls");
            m_saveControlsRoot = root.transform;
            UpdateSaveControlsPose();

            m_saveButtonRenderer = CreateSaveControlButton(root.transform, "TableCalibrationSaveButton", new Vector3(-0.33f, 0f, 0f), "Save", SaveControlAction.Save, out m_saveButtonText);
            m_removeRecentButtonRenderer = CreateSaveControlButton(root.transform, "TableCalibrationRemoveRecentButton", new Vector3(0.33f, 0f, 0f), "Remove\nrecent", SaveControlAction.RemoveRecent, out m_removeRecentButtonText);
        }

        private Renderer CreateSaveControlButton(Transform parent, string name, Vector3 localPosition, string label, SaveControlAction action, out TextMesh textMesh)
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

            var text = new GameObject($"{name}Text");
            text.transform.SetParent(parent, false);
            text.transform.localPosition = localPosition + new Vector3(0f, 0f, -0.018f);
            text.transform.localRotation = Quaternion.identity;
            text.transform.localScale = Vector3.one * 0.012f;
            textMesh = text.AddComponent<TextMesh>();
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

        private void SetOverlayAspect(int width, int height)
        {
            if (width <= 0 || height <= 0)
            {
                return;
            }

            var rect = m_markerRoot.GetComponentInParent<Canvas>().GetComponent<RectTransform>();
            var aspect = (float)width / height;
            rect.sizeDelta = new Vector2(m_overlaySize.y * aspect, m_overlaySize.y);
        }

        private void UpdateMarkerOverlay(bool hasMarker, int imageWidth, int imageHeight)
        {
            var overlaySize = m_markerRoot.rect.size;
            if (!hasMarker)
            {
                m_markerOverlay.SetVisible(false);
                return;
            }

            var p0 = PixelToOverlayPoint(m_markerCorners[0], m_markerCorners[1], imageWidth, imageHeight, overlaySize);
            var p1 = PixelToOverlayPoint(m_markerCorners[2], m_markerCorners[3], imageWidth, imageHeight, overlaySize);
            var p2 = PixelToOverlayPoint(m_markerCorners[4], m_markerCorners[5], imageWidth, imageHeight, overlaySize);
            var p3 = PixelToOverlayPoint(m_markerCorners[6], m_markerCorners[7], imageWidth, imageHeight, overlaySize);
            var origin = PixelToOverlayPoint(m_axisPoints[0], m_axisPoints[1], imageWidth, imageHeight, overlaySize);
            var axisX = PixelToOverlayPoint(m_axisPoints[2], m_axisPoints[3], imageWidth, imageHeight, overlaySize);
            var axisY = PixelToOverlayPoint(m_axisPoints[4], m_axisPoints[5], imageWidth, imageHeight, overlaySize);
            var axisZ = PixelToOverlayPoint(m_axisPoints[6], m_axisPoints[7], imageWidth, imageHeight, overlaySize);
            m_markerOverlay.SetMarker(m_targetMarkerId, p0, p1, p2, p3, origin, axisX, axisY, axisZ);
        }

        private void UpdatePassthroughMarkerVisual(bool hasMarker, PoseValue markerPose, float markerSizeMeters)
        {
            EnsurePassthroughMarkerVisualLines();
            if (!hasMarker)
            {
                SetLinesVisible(m_tableMarkerBorderLines, false);
                SetLinesVisible(m_tableMarkerAxisLines, false);
                return;
            }

            SetMarkerBorder(m_tableMarkerBorderLines, markerPose, markerSizeMeters);
            SetPoseAxes(m_tableMarkerAxisLines, markerPose, m_axisLengthMeters);
        }

        private void EnsurePassthroughMarkerVisualLines()
        {
            m_tableMarkerBorderLines ??= CreateMarkerBorderLines(
                "TableCalibrationTableMarkerBorder",
                CreateMaterial(Color.yellow),
                0.002f);
            m_tableMarkerAxisLines ??= CreatePoseAxisLines(
                "TableCalibrationTableMarkerAxis",
                0.0025f,
                new[] { Color.red, Color.green, Color.blue });
        }

        private void UpdateCameraBoundsVisual(Vector2Int resolution, CameraMatrix cameraMatrix)
        {
            EnsureCameraBoundsLines();
            var cameraPose = m_cameraAccess.GetCameraPose();
            var cameraPoseValue = new PoseValue(cameraPose.position, cameraPose.rotation);
            var distance = Mathf.Max(0.1f, m_cameraBoundsDistanceMeters);
            var p0 = CameraPixelToWorld(cameraPoseValue, cameraMatrix, 0f, 0f, distance);
            var p1 = CameraPixelToWorld(cameraPoseValue, cameraMatrix, resolution.x - 1f, 0f, distance);
            var p2 = CameraPixelToWorld(cameraPoseValue, cameraMatrix, resolution.x - 1f, resolution.y - 1f, distance);
            var p3 = CameraPixelToWorld(cameraPoseValue, cameraMatrix, 0f, resolution.y - 1f, distance);
            SetDashedWorldLine(m_cameraBoundsDashLines, 0, p0, p1, m_cameraBoundsDashesPerEdge);
            SetDashedWorldLine(m_cameraBoundsDashLines, 1, p1, p2, m_cameraBoundsDashesPerEdge);
            SetDashedWorldLine(m_cameraBoundsDashLines, 2, p2, p3, m_cameraBoundsDashesPerEdge);
            SetDashedWorldLine(m_cameraBoundsDashLines, 3, p3, p0, m_cameraBoundsDashesPerEdge);
        }

        private void EnsureCameraBoundsLines()
        {
            var dashCount = Mathf.Max(1, m_cameraBoundsDashesPerEdge) * 4;
            if (m_cameraBoundsDashLines != null && m_cameraBoundsDashLines.Length == dashCount)
            {
                return;
            }

            SetLinesVisible(m_cameraBoundsDashLines, false);
            m_cameraBoundsDashLines = new LineRenderer[dashCount];
            var material = CreateMaterial(Color.black);
            for (var i = 0; i < m_cameraBoundsDashLines.Length; i++)
            {
                m_cameraBoundsDashLines[i] = CreateLineRenderer($"TableCalibrationLeftCameraBoundsDash_{i:D2}", material, 0.0015f);
            }
        }

        private Vector2 PixelToOverlayPoint(float x, float y, int imageWidth, int imageHeight, Vector2 overlaySize)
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

        private void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }

            if (m_lastStatusMessage != message)
            {
                Debug.Log($"TableCalibration status: {message}");
                m_lastStatusMessage = message;
            }
        }

        private void LogCameraInputConfiguration(Texture texture, Vector2Int resolution)
        {
            var textureInfo = texture == null
                ? "texture=null"
                : $"texture={texture.GetType().Name} {texture.width}x{texture.height}";
            var intrinsics = m_cameraAccess.Intrinsics;
            Debug.Log(
                $"TableCalibration camera input: camera={m_cameraAccess.CameraPosition} " +
                $"currentResolution={resolution.x}x{resolution.y} requested={m_requestedResolution.x}x{m_requestedResolution.y} " +
                $"{textureInfo} focal=({intrinsics.FocalLength.x.ToString("F3", CultureInfo.InvariantCulture)}, {intrinsics.FocalLength.y.ToString("F3", CultureInfo.InvariantCulture)}) " +
                $"principal=({intrinsics.PrincipalPoint.x.ToString("F3", CultureInfo.InvariantCulture)}, {intrinsics.PrincipalPoint.y.ToString("F3", CultureInfo.InvariantCulture)}) " +
                $"overlayFlip=({m_overlayFlipX}, {m_overlayFlipY})");
        }

        private void LogDetectionDiagnostic(bool succeeded, Vector2Int resolution, int pixelCount)
        {
            var nativeDiagnostic = ArucoNative.GetLastDiagnostic();
            if (m_lastNativeDiagnostic == nativeDiagnostic)
            {
                return;
            }

            Debug.Log(
                $"TableCalibration OpenCV diagnostic: success={succeeded} " +
                $"camera={m_cameraAccess.CameraPosition} resolution={resolution.x}x{resolution.y} " +
                $"pixels={pixelCount} updatedThisFrame={m_cameraAccess.IsUpdatedThisFrame} " +
                $"timestamp={m_cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture)} " +
                $"native='{nativeDiagnostic}'");
            m_lastNativeDiagnostic = nativeDiagnostic;
        }

        private void LogDetectionPerformance(
            bool succeeded,
            Vector2Int sourceResolution,
            Vector2Int detectionResolution,
            double readbackSeconds,
            double copySeconds,
            double downsampleSeconds,
            double opencvSeconds,
            double postSeconds,
            double totalSeconds)
        {
            if (Time.unscaledTime < m_nextPerformanceLogTime)
            {
                return;
            }

            m_nextPerformanceLogTime = Time.unscaledTime + Mathf.Max(0.1f, m_performanceLogIntervalSeconds);
            Debug.Log(
                $"TableCalibration performance: success={succeeded} " +
                $"source={sourceResolution.x}x{sourceResolution.y} detection={detectionResolution.x}x{detectionResolution.y} " +
                $"readbackMs={Milliseconds(readbackSeconds)} copyMs={Milliseconds(copySeconds)} " +
                $"downsampleMs={Milliseconds(downsampleSeconds)} opencvMs={Milliseconds(opencvSeconds)} " +
                $"postMs={Milliseconds(postSeconds)} totalMs={Milliseconds(totalSeconds)}");
        }

        private static string Milliseconds(double seconds)
        {
            return (seconds * 1000.0).ToString("F2", CultureInfo.InvariantCulture);
        }

        private void SaveDebugCameraImage(Color32[] pixels, Vector2Int resolution, bool detectionSucceeded)
        {
            if (m_savedDebugImageCount >= Mathf.Max(0, m_debugImageSaveCount) ||
                Time.unscaledTime < m_nextDebugImageSaveTime ||
                pixels == null ||
                pixels.Length < resolution.x * resolution.y)
            {
                return;
            }

            m_nextDebugImageSaveTime = Time.unscaledTime + Mathf.Max(0.1f, m_debugImageSaveIntervalSeconds);
            var debugDir = Path.Combine(m_sessionDir, "debug_frames");
            Directory.CreateDirectory(debugDir);
            var suffix = detectionSucceeded ? "detected" : "not_found";
            var imagePath = Path.Combine(debugDir, $"raw_left_{m_savedDebugImageCount:D3}_{suffix}.png");
            var texture = new Texture2D(resolution.x, resolution.y, TextureFormat.RGBA32, false);
            try
            {
                texture.SetPixels32(pixels);
                texture.Apply(false);
                File.WriteAllBytes(imagePath, texture.EncodeToPNG());
                Debug.Log($"TableCalibration saved raw OpenCV input image: {imagePath}");
                m_savedDebugImageCount++;
            }
            finally
            {
                Destroy(texture);
            }
        }

        private bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.IsPlaying &&
                   cameraAccess.CurrentResolution == m_requestedResolution;
        }

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount, ref Color32[] destination)
        {
            if (destination == null || destination.Length != pixelCount)
            {
                destination = new Color32[pixelCount];
            }

            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var i = 0; i < copyCount; i++)
            {
                destination[i] = source[i];
            }
            return destination;
        }

        private Color32[] PrepareDetectionPixels(Color32[] sourcePixels, Vector2Int sourceResolution, out Vector2Int detectionResolution)
        {
            var factor = Mathf.Clamp(m_detectionDownsampleFactor, 1, 4);
            if (factor <= 1)
            {
                detectionResolution = sourceResolution;
                return sourcePixels;
            }

            detectionResolution = new Vector2Int(
                Mathf.Max(1, sourceResolution.x / factor),
                Mathf.Max(1, sourceResolution.y / factor));
            var detectionPixelCount = detectionResolution.x * detectionResolution.y;
            if (m_detectionPixels == null || m_detectionPixels.Length != detectionPixelCount)
            {
                m_detectionPixels = new Color32[detectionPixelCount];
            }

            for (var y = 0; y < detectionResolution.y; y++)
            {
                var sourceY = Mathf.Min(sourceResolution.y - 1, y * factor);
                var sourceRow = sourceY * sourceResolution.x;
                var destinationRow = y * detectionResolution.x;
                for (var x = 0; x < detectionResolution.x; x++)
                {
                    var sourceX = Mathf.Min(sourceResolution.x - 1, x * factor);
                    m_detectionPixels[destinationRow + x] = sourcePixels[sourceRow + sourceX];
                }
            }

            return m_detectionPixels;
        }

        private void ScaleDetectionPointsToSourceResolution(Vector2Int detectionResolution, Vector2Int sourceResolution)
        {
            if (detectionResolution == sourceResolution)
            {
                return;
            }

            var scaleX = (float)sourceResolution.x / Mathf.Max(1, detectionResolution.x);
            var scaleY = (float)sourceResolution.y / Mathf.Max(1, detectionResolution.y);
            ScalePointArray(m_markerCorners, scaleX, scaleY);
            ScalePointArray(m_axisPoints, scaleX, scaleY);
        }

        private static void ScalePointArray(float[] points, float scaleX, float scaleY)
        {
            for (var i = 0; i + 1 < points.Length; i += 2)
            {
                points[i] *= scaleX;
                points[i + 1] *= scaleY;
            }
        }

        private string BuildDetectionFailureStatus()
        {
            if (!string.IsNullOrEmpty(ArucoNative.LastErrorMessage))
            {
                return $"OpenCV error\n{ArucoNative.LastErrorMessage}\nSamples: {m_sessionMetadata.samples.Count}";
            }

            return $"Table marker {m_targetMarkerId} not found\n{m_arucoDictionary}\nSamples: {m_sessionMetadata.samples.Count}";
        }

        private void UpdateCurrentMarkerSnapshot(bool succeeded, Vector2Int resolution, CameraMatrix cameraMatrix)
        {
            if (!succeeded)
            {
                m_currentMarker = null;
                return;
            }

            var cameraPose = m_cameraAccess.GetCameraPose();
            var cameraMarkerPosition = new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]);
            var cameraMarkerRotation = RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]);
            var vrTableMarker = Compose(
                new PoseValue(cameraPose.position, cameraPose.rotation),
                new PoseValue(cameraMarkerPosition, cameraMarkerRotation));
            m_currentMarker = new MarkerDetectionSnapshot
            {
                resolution = resolution,
                cameraMatrix = cameraMatrix,
                cameraTimestamp = m_cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                cameraPosition = cameraPose.position,
                cameraRotation = cameraPose.rotation,
                markerCorners = CopyFloatArray(m_markerCorners),
                axisPoints = CopyFloatArray(m_axisPoints),
                cameraMarkerRvec = new[] { m_markerPose[0], m_markerPose[1], m_markerPose[2] },
                cameraMarkerTvec = new[] { m_markerPose[3], m_markerPose[4], m_markerPose[5] },
                unityCameraMarkerPosition = cameraMarkerPosition,
                unityCameraMarkerRotation = cameraMarkerRotation,
                vrTableMarker = vrTableMarker
            };
        }

        private void HandleSaveHover()
        {
            var hovering = TryRaycastSaveControl(m_rightController, out var action) ||
                           TryRaycastSaveControl(m_leftController, out action);
            SetSaveControlMaterials(hovering, action);

            if (!hovering)
            {
                m_hoveringSaveButton = false;
                m_blockSaveButton = false;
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
            SetSaveControlText(action, $"{label} in\n{remaining:F1}s");
            SetStatus($"{label}\n{elapsed:F1}/{m_hoverActivationSeconds:F1}s");
            if (elapsed < m_hoverActivationSeconds)
            {
                return;
            }

            if (action == SaveControlAction.Save)
            {
                SaveCurrentSample();
            }
            else
            {
                RemoveRecentSample();
            }
            m_blockSaveButton = true;
            m_hoveringSaveButton = false;
            SetSaveControlText(action, action == SaveControlAction.Save ? "Saved" : "Removed");
        }

        private void SetSaveControlMaterials(bool hovering, SaveControlAction action)
        {
            SetSaveControlMaterial(m_saveButtonRenderer, hovering, action, SaveControlAction.Save);
            SetSaveControlMaterial(m_removeRecentButtonRenderer, hovering, action, SaveControlAction.RemoveRecent);
        }

        private void SetSaveControlMaterial(Renderer renderer, bool hovering, SaveControlAction hoveredAction, SaveControlAction targetAction)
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
            var target = action == SaveControlAction.Save ? m_saveButtonText : m_removeRecentButtonText;
            if (target != null)
            {
                target.text = text;
            }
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

        private void SaveCurrentSample()
        {
            if (!m_hasCurrentMarker || m_currentMarker == null)
            {
                SetStatus("No marker to save");
                return;
            }

            var sample = new CalibrationSampleMetadata
            {
                sample_index = m_nextSampleIndex++,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = m_currentMarker.cameraTimestamp,
                marker_id = m_targetMarkerId,
                marker_size_m = m_markerSizeMeters,
                resolution = SerializableVector2Int.From(m_currentMarker.resolution),
                camera_matrix = CameraMatrixMetadata.From(m_currentMarker.cameraMatrix),
                camera_pose = PoseMetadata.From(m_currentMarker.cameraPosition, m_currentMarker.cameraRotation),
                unity_camera_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = m_currentMarker.cameraMarkerRvec,
                    tvec = m_currentMarker.cameraMarkerTvec
                },
                unity_camera_marker_position = SerializableVector3.From(m_currentMarker.unityCameraMarkerPosition),
                unity_camera_marker_rotation_xyzw = SerializableQuaternion.From(m_currentMarker.unityCameraMarkerRotation),
                vr_table_marker = PoseMetadata.From(m_currentMarker.vrTableMarker),
                marker_corners = m_currentMarker.markerCorners,
                axis_points = m_currentMarker.axisPoints
            };
            m_sessionMetadata.samples.Add(sample);
            UpdateSummaryAndPreview();
            SetStatus($"Saved sample {sample.sample_index:D3}\nSamples: {m_sessionMetadata.samples.Count}\n{m_lastJsonSaveStatus}");
            Debug.Log($"Saved TableCalibration sample #{sample.sample_index:D3}: {m_sessionDir}");
        }

        private void RemoveRecentSample()
        {
            if (m_sessionMetadata.samples.Count == 0)
            {
                SetStatus("No sample to remove");
                return;
            }

            var removed = m_sessionMetadata.samples[m_sessionMetadata.samples.Count - 1];
            m_sessionMetadata.samples.RemoveAt(m_sessionMetadata.samples.Count - 1);
            m_nextSampleIndex = m_sessionMetadata.samples.Count == 0
                ? 0
                : m_sessionMetadata.samples[m_sessionMetadata.samples.Count - 1].sample_index + 1;
            UpdateSummaryAndPreview();
            SetStatus($"Removed sample {removed.sample_index:D3}\nSamples: {m_sessionMetadata.samples.Count}");
            Debug.Log($"Removed TableCalibration sample #{removed.sample_index:D3}: {m_sessionDir}");
        }

        private void UpdateSummaryAndPreview()
        {
            if (m_sessionMetadata.samples.Count == 0)
            {
                m_sessionMetadata.summary = new CalibrationSummaryMetadata
                {
                    sample_count = 0
                };
                m_sessionMetadata.mean_vr_table_marker_output_path = string.Empty;
                DeleteSessionOutput(m_meanVrTableMarkerOutputFileName);
                return;
            }

            var vrTablePoses = new List<PoseValue>();
            foreach (var sample in m_sessionMetadata.samples)
            {
                vrTablePoses.Add(sample.vr_table_marker.ToPoseValue());
            }

            var meanVrTable = AveragePoses(vrTablePoses);
            m_sessionMetadata.summary = new CalibrationSummaryMetadata
            {
                sample_count = m_sessionMetadata.samples.Count,
                mean_vr_table_marker = PoseMetadata.From(meanVrTable)
            };
            WriteSessionPoseOutput(m_meanVrTableMarkerOutputFileName, meanVrTable, path => m_sessionMetadata.mean_vr_table_marker_output_path = path);
        }

        private void DeleteSessionOutput(string fileName)
        {
            var path = Path.Combine(m_sessionDir, fileName);
            if (File.Exists(path))
            {
                File.Delete(path);
                Debug.Log($"Deleted TableCalibration session output: {path}");
            }
        }

        private void WriteSessionPoseOutput(string fileName, PoseValue pose, Action<string> setPath)
        {
            var path = Path.Combine(m_sessionDir, fileName);
            File.WriteAllText(path, JsonUtility.ToJson(PoseMetadata.From(pose), true));
            setPath?.Invoke(path);
            var fileInfo = new FileInfo(path);
            m_lastJsonSaveStatus = $"json saved: {fileName} {fileInfo.Length} bytes @ {DateTime.Now:HH:mm:ss}";
            Debug.Log($"TableCalibration JSON save complete: {path}, bytes={fileInfo.Length}");
        }

        private static void SetWorldLine(LineRenderer line, Vector3 start, Vector3 end)
        {
            line.enabled = true;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private static void SetDashedWorldLine(LineRenderer[] lines, int edgeIndex, Vector3 start, Vector3 end, int dashesPerEdge)
        {
            var count = Mathf.Max(1, dashesPerEdge);
            var offset = edgeIndex * count;
            for (var i = 0; i < count; i++)
            {
                var line = lines[offset + i];
                var t0 = (float)i / count;
                var t1 = (i + 0.55f) / count;
                SetWorldLine(line, Vector3.Lerp(start, end, t0), Vector3.Lerp(start, end, t1));
            }
        }

        private static Vector3 CameraPixelToWorld(PoseValue cameraPose, CameraMatrix cameraMatrix, float pixelX, float pixelY, float distance)
        {
            var localRay = new Vector3(
                (pixelX - cameraMatrix.cx) / Mathf.Max(1e-6f, cameraMatrix.fx),
                (cameraMatrix.cy - pixelY) / Mathf.Max(1e-6f, cameraMatrix.fy),
                1f).normalized;
            var scale = distance / Mathf.Max(1e-6f, localRay.z);
            return cameraPose.position + cameraPose.rotation * (localRay * scale);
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

        private static LineRenderer[] CreatePoseAxisLines(string prefix, float width, Color[] colors)
        {
            return new[]
            {
                CreateLineRenderer($"{prefix}_X", CreateMaterial(colors[0]), width),
                CreateLineRenderer($"{prefix}_Y", CreateMaterial(colors[1]), width),
                CreateLineRenderer($"{prefix}_Z", CreateMaterial(colors[2]), width)
            };
        }

        private static void SetMarkerBorder(LineRenderer[] lines, PoseValue pose, float markerSizeMeters)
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

        private static void SetPoseAxes(LineRenderer[] axes, PoseValue pose, float length)
        {
            var origin = pose.position;
            SetWorldLine(axes[0], origin, origin + pose.rotation * Vector3.right * length);
            SetWorldLine(axes[1], origin, origin + pose.rotation * Vector3.up * length);
            SetWorldLine(axes[2], origin, origin + pose.rotation * Vector3.forward * length);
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

        private void UpdateRayVisuals()
        {
            UpdateRayLine(m_leftController, m_leftRayLine);
            UpdateRayLine(m_rightController, m_rightRayLine);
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

        private Quaternion ControlPanelRotation()
        {
            var forward = m_head == null ? Vector3.forward : Vector3.ProjectOnPlane(m_head.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f && m_head != null)
            {
                forward = m_head.forward;
            }
            return Quaternion.LookRotation(forward.normalized, Vector3.up);
        }

        private CameraMatrix CameraMatrixFromIntrinsics(PassthroughCameraAccess cameraAccess, Vector2Int resolution)
        {
            var intrinsics = cameraAccess.Intrinsics;
            var width = Mathf.Max(1f, resolution.x);
            var height = Mathf.Max(1f, resolution.y);
            var sensorWidth = Mathf.Max(1f, intrinsics.SensorResolution.x);
            var sensorHeight = Mathf.Max(1f, intrinsics.SensorResolution.y);
            var scaleX = width / sensorWidth;
            var scaleY = height / sensorHeight;
            var cropScale = Mathf.Max(scaleX, scaleY);
            var scaledSensorWidth = sensorWidth * cropScale;
            var scaledSensorHeight = sensorHeight * cropScale;
            var cropX = (scaledSensorWidth - width) * 0.5f;
            var cropY = (scaledSensorHeight - height) * 0.5f;
            return new CameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                intrinsics.PrincipalPoint.y * cropScale - cropY);
        }

        private static Material CreateMaterial(Color color)
        {
            var shader = Shader.Find("Sprites/Default");
            var material = new Material(shader);
            material.color = color;
            return material;
        }

        private static LineRenderer CreateLineRenderer(string name, Material material, float width)
        {
            var go = new GameObject(name);
            var line = go.AddComponent<LineRenderer>();
            line.material = material;
            line.widthMultiplier = width;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private static float[] CopyFloatArray(float[] values)
        {
            var copy = new float[values.Length];
            Array.Copy(values, copy, values.Length);
            return copy;
        }

        private static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return new PoseValue(a.position + a.rotation * b.position, a.rotation * b.rotation);
        }

        private static PoseValue Inverse(PoseValue pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new PoseValue(inverseRotation * -pose.position, inverseRotation);
        }

        private static PoseValue AveragePoses(List<PoseValue> poses)
        {
            if (poses == null || poses.Count == 0)
            {
                return new PoseValue(Vector3.zero, Quaternion.identity);
            }

            var position = Vector3.zero;
            var quaternionSum = Vector4.zero;
            var reference = poses[0].rotation;
            foreach (var pose in poses)
            {
                position += pose.position;
                var rotation = pose.rotation;
                if (Quaternion.Dot(reference, rotation) < 0f)
                {
                    rotation = new Quaternion(-rotation.x, -rotation.y, -rotation.z, -rotation.w);
                }
                quaternionSum += new Vector4(rotation.x, rotation.y, rotation.z, rotation.w);
            }

            position /= poses.Count;
            quaternionSum /= poses.Count;
            var averagedRotation = NormalizeQuaternion(new Quaternion(quaternionSum.x, quaternionSum.y, quaternionSum.z, quaternionSum.w));
            return new PoseValue(position, averagedRotation);
        }

        private static Quaternion RotationFromRvec(float rx, float ry, float rz)
        {
            var rotationVector = new Vector3(rx, ry, rz);
            var angle = rotationVector.magnitude;
            if (angle < 1e-6f)
            {
                return Quaternion.identity;
            }

            var axis = rotationVector / angle;
            return Quaternion.AngleAxis(angle * Mathf.Rad2Deg, axis);
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(rotation.x * rotation.x + rotation.y * rotation.y + rotation.z * rotation.z + rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(rotation.x / length, rotation.y / length, rotation.z / length, rotation.w / length);
        }

        private readonly struct PoseValue
        {
            public readonly Vector3 position;
            public readonly Quaternion rotation;

            public PoseValue(Vector3 position, Quaternion rotation)
            {
                this.position = position;
                this.rotation = NormalizeQuaternion(rotation);
            }
        }

        private readonly struct CameraMatrix
        {
            public readonly float fx;
            public readonly float fy;
            public readonly float cx;
            public readonly float cy;

            public CameraMatrix(float fx, float fy, float cx, float cy)
            {
                this.fx = fx;
                this.fy = fy;
                this.cx = cx;
                this.cy = cy;
            }

            public CameraMatrix Scale(float scaleX, float scaleY)
            {
                return new CameraMatrix(fx * scaleX, fy * scaleY, cx * scaleX, cy * scaleY);
            }
        }

        private sealed class MarkerDetectionSnapshot
        {
            public Vector2Int resolution;
            public CameraMatrix cameraMatrix;
            public string cameraTimestamp;
            public Vector3 cameraPosition;
            public Quaternion cameraRotation;
            public float[] markerCorners;
            public float[] axisPoints;
            public float[] cameraMarkerRvec;
            public float[] cameraMarkerTvec;
            public Vector3 unityCameraMarkerPosition;
            public Quaternion unityCameraMarkerRotation;
            public PoseValue vrTableMarker;
        }

        [Serializable]
        private class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public string dictionary;
            public int marker_id;
            public float marker_size_m;
            public string mean_vr_table_marker_output_path;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples;
        }

        [Serializable]
        private class CalibrationSummaryMetadata
        {
            public int sample_count;
            public PoseMetadata mean_vr_table_marker;
        }

        private enum SaveControlAction
        {
            None,
            Save,
            RemoveRecent
        }

        [Serializable]
        private class CalibrationSampleMetadata
        {
            public int sample_index;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public string camera_timestamp;
            public int marker_id;
            public float marker_size_m;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata camera_pose;
            public CameraMarkerPoseMetadata unity_camera_marker_pose;
            public SerializableVector3 unity_camera_marker_position;
            public SerializableQuaternion unity_camera_marker_rotation_xyzw;
            public PoseMetadata vr_table_marker;
            public float[] marker_corners;
            public float[] axis_points;
        }

        [Serializable]
        private class CameraMarkerPoseMetadata
        {
            public float[] rvec;
            public float[] tvec;
        }

        [Serializable]
        private struct CameraMatrixMetadata
        {
            public float fx;
            public float fy;
            public float cx;
            public float cy;

            public static CameraMatrixMetadata From(CameraMatrix value) => new()
            {
                fx = value.fx,
                fy = value.fy,
                cx = value.cx,
                cy = value.cy
            };
        }

        [Serializable]
        private struct PoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(PoseValue value) => From(value.position, value.rotation);

            public static PoseMetadata From(Vector3 position, Quaternion rotation) => new()
            {
                position = SerializableVector3.From(position),
                rotation_xyzw = SerializableQuaternion.From(rotation)
            };

            public bool HasRotation()
            {
                return rotation_xyzw.x * rotation_xyzw.x +
                       rotation_xyzw.y * rotation_xyzw.y +
                       rotation_xyzw.z * rotation_xyzw.z +
                       rotation_xyzw.w * rotation_xyzw.w > 1e-8f;
            }

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector2Int
        {
            public int x;
            public int y;

            public static SerializableVector2Int From(Vector2Int value) => new() { x = value.x, y = value.y };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new() { x = value.x, y = value.y, z = value.z };

            public Vector3 ToVector3() => new(x, y, z);
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };

            public Quaternion ToQuaternion() => new(x, y, z, w);
        }

        private sealed class MarkerOverlay
        {
            private readonly GameObject m_root;
            private readonly RectTransform[] m_lines;
            private readonly RectTransform[] m_axisLines;
            private readonly Text[] m_axisLabels;
            private readonly Text m_label;
            private readonly float m_thickness;

            private MarkerOverlay(GameObject root, RectTransform[] lines, RectTransform[] axisLines, Text[] axisLabels, Text label, float thickness)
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
                for (var i = 0; i < lines.Length; i++)
                {
                    var lineGo = new GameObject($"Line_{i}");
                    lineGo.transform.SetParent(root.transform, false);
                    var line = lineGo.AddComponent<RectTransform>();
                    var image = lineGo.AddComponent<Image>();
                    image.color = i == 0 ? Color.red : Color.green;
                    lines[i] = line;
                }

                var axisColors = new[] { Color.red, Color.green, Color.blue };
                var axisNames = new[] { "+X", "+Y", "+Z" };
                var axisLines = new RectTransform[3];
                var axisLabels = new Text[3];
                for (var i = 0; i < axisLines.Length; i++)
                {
                    var lineGo = new GameObject($"Axis_{i}");
                    lineGo.transform.SetParent(root.transform, false);
                    var line = lineGo.AddComponent<RectTransform>();
                    var image = lineGo.AddComponent<Image>();
                    image.color = axisColors[i];
                    axisLines[i] = line;

                    var axisLabelGo = new GameObject($"AxisLabel_{axisNames[i]}");
                    axisLabelGo.transform.SetParent(root.transform, false);
                    var axisLabelRect = axisLabelGo.AddComponent<RectTransform>();
                    axisLabelRect.sizeDelta = new Vector2(44f, 24f);
                    var axisLabel = axisLabelGo.AddComponent<Text>();
                    axisLabel.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
                    axisLabel.fontSize = 20;
                    axisLabel.alignment = TextAnchor.MiddleCenter;
                    axisLabel.color = axisColors[i];
                    axisLabel.text = axisNames[i];
                    axisLabels[i] = axisLabel;
                }

                var labelGo = new GameObject("Id");
                labelGo.transform.SetParent(root.transform, false);
                var labelRect = labelGo.AddComponent<RectTransform>();
                labelRect.sizeDelta = new Vector2(120f, 32f);
                var label = labelGo.AddComponent<Text>();
                label.font = Resources.GetBuiltinResource<Font>("Arial.ttf");
                label.fontSize = 28;
                label.alignment = TextAnchor.MiddleCenter;
                label.color = Color.yellow;
                return new MarkerOverlay(root, lines, axisLines, axisLabels, label, thickness);
            }

            public void SetVisible(bool visible)
            {
                m_root.SetActive(visible);
            }

            public void SetMarker(int id, Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3, Vector2 origin, Vector2 axisX, Vector2 axisY, Vector2 axisZ)
            {
                SetVisible(true);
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
                var offset = direction.sqrMagnitude > 0.01f ? direction.normalized * 18f : Vector2.zero;
                label.rectTransform.anchoredPosition = axisEnd + offset;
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
}
