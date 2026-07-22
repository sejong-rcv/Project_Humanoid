// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using System.Xml;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    [MetaCodeSample("PassthroughCameraApiSamples-RobotMarkerCalibration")]
    public class RobotMarkerCalibrationManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_robotMarkerId;
        [SerializeField] private float m_robotMarkerSizeMeters = 0.04f;
        [SerializeField] private int m_tableMarkerId = 1;
        [SerializeField] private float m_tableMarkerSizeMeters = 0.08f;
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
        [SerializeField] private Vector3 m_saveButtonLocalPosition = new(0f, -0.15f, 1.2f);
        [SerializeField] private string m_captureDirectoryName = "RobotMarkerCalibrationCaptures";
        [SerializeField] private string m_robotBaseToRobotMarkerRelativePath = "RobotMarkerCalibrationInputs/T_RobotBase_RightEE.json";
        [SerializeField] private string m_robotQposStreamingRelativePath = "RobotMarkerCalibrationInputs/robot_qpos.json";
        [SerializeField] private string m_robotUrdfStreamingRelativePath = "Robots/my_yor/rcv_yor.urdf";
        [SerializeField] private string m_robotBaseLinkName = "root";
        [SerializeField] private string m_robotEeLinkName = "right_tcp";
        [SerializeField] private string m_tableMarkerToRobotMarkerOutputFileName = "T_TableMarker_RobotMarker.json";
        [SerializeField] private float m_robotBasePreviewAxisLengthMeters = 0.12f;
        [SerializeField] private bool m_showTcpMarkerAxisDiagnostic = true;
        [SerializeField] private float m_detectedRobotMarkerAxisLengthMeters = 0.06f;
        [SerializeField] private float m_inferredRightTcpAxisLengthMeters = 0.1f;
        [SerializeField] private int m_detectionDownsampleFactor = 1;
        [SerializeField] private float m_performanceLogIntervalSeconds = 1f;
        [SerializeField] private int m_debugImageSaveCount;
        [SerializeField] private float m_debugImageSaveIntervalSeconds = 1f;
        [SerializeField] private float m_cameraBoundsDistanceMeters = 1f;
        [SerializeField] private int m_cameraBoundsDashesPerEdge = 16;

        private RectTransform m_markerRoot;
        private Text m_statusText;
        private MarkerOverlay m_robotMarkerOverlay;
        private MarkerOverlay m_tableMarkerOverlay;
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
        private LineRenderer[] m_detectedRobotMarkerAxes;
        private LineRenderer[] m_inferredRightTcpAxes;
        private LineRenderer[] m_robotMarkerBorderLines;
        private LineRenderer[] m_robotMarkerAxisLines;
        private LineRenderer[] m_tableMarkerBorderLines;
        private LineRenderer[] m_tableMarkerAxisLines;
        private LineRenderer[] m_cameraBoundsDashLines;
        private string m_sessionDir;
        private SessionMetadata m_sessionMetadata;
        private PoseValue m_robotBaseToRobotMarker;
        private PoseValue m_tableMarkerToRobotMarker;
        private bool m_hasRobotBaseToRobotMarker;
        private float m_nextDetectionTime;
        private float[] m_robotMarkerCorners;
        private float[] m_robotAxisPoints;
        private float[] m_robotMarkerPose;
        private float[] m_tableMarkerCorners;
        private float[] m_tableAxisPoints;
        private float[] m_tableMarkerPose;
        private bool m_hasCurrentRobotMarker;
        private bool m_hasCurrentTableMarker;
        private bool m_hoveringSaveButton;
        private bool m_blockSaveButton;
        private SaveControlAction m_hoveredSaveControl = SaveControlAction.None;
        private float m_hoverStartedAt;
        private int m_nextSampleIndex;
        private string m_lastStatusMessage;
        private string m_lastJsonSaveStatus;
        private string m_lastNativeDiagnostic;
        private string m_lastAxisDiagnostic;
        private int m_savedDebugImageCount;
        private float m_nextDebugImageSaveTime;
        private float m_nextPerformanceLogTime;
        private Color32[] m_fullResolutionPixels;
        private Color32[] m_detectionPixels;
        private ArucoDictionary m_currentDetectionDictionary;
        private MarkerDetectionSnapshot m_currentRobotMarker;
        private MarkerDetectionSnapshot m_currentTableMarker;
        private RobotProfile m_robotProfile = RobotProfile.Default();

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            yield return RobotProfileService.LoadSelected(ApplyRobotProfile);
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            CreateSession();
            yield return ComputeAndWriteRobotBaseToRightEe();
            CreateOverlay();
            CreateSaveControls();

            while (!IsCameraReady(m_cameraAccess))
            {
                SetStatus("Waiting for camera...");
                yield return null;
            }

            var texture = m_cameraAccess.GetTexture();
            var resolution = m_cameraAccess.CurrentResolution;
            SetOverlayAspect(resolution.x, resolution.y);
            LogCameraInputConfiguration(texture, resolution);
            SetStatus($"Robot marker {m_robotMarkerId} + table marker {m_tableMarkerId}\nSamples: 0{FormatLastJsonSaveStatus()}");
        }

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            m_captureDirectoryName = m_robotProfile.robot_marker_capture_directory_name;
            m_robotBaseToRobotMarkerRelativePath = m_robotProfile.robot_base_to_right_ee_relative_path;
            m_robotQposStreamingRelativePath = m_robotProfile.qpos_streaming_relative_path;
            m_robotUrdfStreamingRelativePath = m_robotProfile.urdf_streaming_relative_path;
            m_robotBaseLinkName = m_robotProfile.robot_base_transform_name;
            m_robotEeLinkName = m_robotProfile.robot_marker_transform_name;
            Debug.Log(
                $"RobotMarkerCalibration selected robot profile '{m_robotProfile.robot_id}': " +
                $"qpos={m_robotQposStreamingRelativePath}, urdf={m_robotUrdfStreamingRelativePath}, ee={m_robotEeLinkName}");
        }

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("RobotMarkerCalibration disabled OVRManager.AllowRecenter for calibration stability.");
        }

        private void Update()
        {
            UpdateSaveControlsPose();
            UpdateRayVisuals();

            if (!IsCameraReady(m_cameraAccess))
            {
                HandleSaveHover();
                return;
            }

            if (Time.unscaledTime >= m_nextDetectionTime)
            {
                DetectMarkers();
            }

            HandleSaveHover();
        }

        private void DetectMarkers()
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
            var robotSucceeded = ArucoNative.TryDetectMarkerPose(
                detectionPixels,
                detectionResolution.x,
                detectionResolution.y,
                m_arucoDictionary,
                m_robotMarkerId,
                m_robotMarkerSizeMeters,
                detectionCameraMatrix.fx,
                detectionCameraMatrix.fy,
                detectionCameraMatrix.cx,
                detectionCameraMatrix.cy,
                m_axisLengthMeters,
                m_robotMarkerCorners,
                m_robotAxisPoints,
                m_robotMarkerPose);
            var tableSucceeded = ArucoNative.TryDetectMarkerPose(
                detectionPixels,
                detectionResolution.x,
                detectionResolution.y,
                m_arucoDictionary,
                m_tableMarkerId,
                m_tableMarkerSizeMeters,
                detectionCameraMatrix.fx,
                detectionCameraMatrix.fy,
                detectionCameraMatrix.cx,
                detectionCameraMatrix.cy,
                m_axisLengthMeters,
                m_tableMarkerCorners,
                m_tableAxisPoints,
                m_tableMarkerPose);
            var succeeded = robotSucceeded && tableSucceeded;
            var opencvFinishedAt = Time.realtimeSinceStartupAsDouble;
            if (robotSucceeded)
            {
                ScaleDetectionPointsToSourceResolution(m_robotMarkerCorners, m_robotAxisPoints, detectionResolution, resolution);
            }
            if (tableSucceeded)
            {
                ScaleDetectionPointsToSourceResolution(m_tableMarkerCorners, m_tableAxisPoints, detectionResolution, resolution);
            }
            var postProcessingFinishedAt = Time.realtimeSinceStartupAsDouble;

            m_hasCurrentRobotMarker = robotSucceeded;
            m_hasCurrentTableMarker = tableSucceeded;
            UpdateCurrentMarkerSnapshots(robotSucceeded, tableSucceeded, resolution, cameraMatrix);
            UpdatePassthroughMarkerVisuals();
            UpdateTcpMarkerAxisDiagnostic(succeeded);
            SetStatus(succeeded
                ? BuildDetectionSuccessStatus()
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

            var go = new GameObject("RobotMarkerCalibrationCameraAccess");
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
            m_robotMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_robotAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_robotMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
            m_tableMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_tableAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_tableMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
            var centerEye = GameObject.Find("CenterEyeAnchor");
            var canvasGo = new GameObject("RobotMarkerCalibrationOverlayCanvas");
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
            var rawImage = imageGo.AddComponent<RawImage>();
            rawImage.enabled = false;

            var markerRootGo = new GameObject("MarkerOverlay");
            markerRootGo.transform.SetParent(imageGo.transform, false);
            m_markerRoot = markerRootGo.AddComponent<RectTransform>();
            m_markerRoot.anchorMin = Vector2.zero;
            m_markerRoot.anchorMax = Vector2.one;
            m_markerRoot.offsetMin = Vector2.zero;
            m_markerRoot.offsetMax = Vector2.zero;

            m_robotMarkerOverlay = MarkerOverlay.Create(m_markerRoot, "RobotMarker", m_lineThickness);
            m_tableMarkerOverlay = MarkerOverlay.Create(m_markerRoot, "TableMarker", m_lineThickness);
            m_robotMarkerOverlay.SetVisible(false);
            m_tableMarkerOverlay.SetVisible(false);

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
                robot_marker_id = m_robotMarkerId,
                robot_marker_size_m = m_robotMarkerSizeMeters,
                table_marker_id = m_tableMarkerId,
                table_marker_size_m = m_tableMarkerSizeMeters,
                samples = new List<CalibrationSampleMetadata>()
            };
            Debug.Log($"Robot marker calibration output will be saved to: {m_sessionDir}");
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
            m_leftRayLine = CreateLineRenderer("RobotMarkerCalibrationLeftRay", CreateMaterial(new Color(1f, 0.2f, 1f, 0.95f)), 0.004f);
            m_rightRayLine = CreateLineRenderer("RobotMarkerCalibrationRightRay", CreateMaterial(new Color(0.1f, 0.85f, 1f, 0.95f)), 0.004f);

            var root = new GameObject("RobotMarkerCalibrationSaveControls");
            m_saveControlsRoot = root.transform;
            UpdateSaveControlsPose();

            m_saveButtonRenderer = CreateSaveControlButton(root.transform, "RobotMarkerCalibrationSaveButton", new Vector3(-0.33f, 0f, 0f), "Save", SaveControlAction.Save, out m_saveButtonText);
            m_removeRecentButtonRenderer = CreateSaveControlButton(root.transform, "RobotMarkerCalibrationRemoveRecentButton", new Vector3(0.33f, 0f, 0f), "Remove\nrecent", SaveControlAction.RemoveRecent, out m_removeRecentButtonText);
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

        private void UpdateMarkerOverlays(bool hasRobotMarker, bool hasTableMarker, int imageWidth, int imageHeight)
        {
            UpdateMarkerOverlay(m_robotMarkerOverlay, m_robotMarkerId, hasRobotMarker, m_robotMarkerCorners, m_robotAxisPoints, imageWidth, imageHeight);
            UpdateMarkerOverlay(m_tableMarkerOverlay, m_tableMarkerId, hasTableMarker, m_tableMarkerCorners, m_tableAxisPoints, imageWidth, imageHeight);
        }

        private void UpdateMarkerOverlay(
            MarkerOverlay overlay,
            int markerId,
            bool hasMarker,
            float[] markerCorners,
            float[] axisPoints,
            int imageWidth,
            int imageHeight)
        {
            var overlaySize = m_markerRoot.rect.size;
            if (!hasMarker)
            {
                overlay.SetVisible(false);
                return;
            }

            var p0 = PixelToOverlayPoint(markerCorners[0], markerCorners[1], imageWidth, imageHeight, overlaySize);
            var p1 = PixelToOverlayPoint(markerCorners[2], markerCorners[3], imageWidth, imageHeight, overlaySize);
            var p2 = PixelToOverlayPoint(markerCorners[4], markerCorners[5], imageWidth, imageHeight, overlaySize);
            var p3 = PixelToOverlayPoint(markerCorners[6], markerCorners[7], imageWidth, imageHeight, overlaySize);
            var origin = PixelToOverlayPoint(axisPoints[0], axisPoints[1], imageWidth, imageHeight, overlaySize);
            var axisX = PixelToOverlayPoint(axisPoints[2], axisPoints[3], imageWidth, imageHeight, overlaySize);
            var axisY = PixelToOverlayPoint(axisPoints[4], axisPoints[5], imageWidth, imageHeight, overlaySize);
            var axisZ = PixelToOverlayPoint(axisPoints[6], axisPoints[7], imageWidth, imageHeight, overlaySize);
            overlay.SetMarker(markerId, p0, p1, p2, p3, origin, axisX, axisY, axisZ);
        }

        private void UpdatePassthroughMarkerVisuals()
        {
            UpdatePassthroughMarkerVisual(
                ref m_robotMarkerBorderLines,
                ref m_robotMarkerAxisLines,
                "RobotMarker",
                m_currentRobotMarker,
                m_hasCurrentRobotMarker,
                m_robotMarkerSizeMeters,
                new Color(1f, 0.5f, 0f, 1f));
            UpdatePassthroughMarkerVisual(
                ref m_tableMarkerBorderLines,
                ref m_tableMarkerAxisLines,
                "TableMarker",
                m_currentTableMarker,
                m_hasCurrentTableMarker,
                m_tableMarkerSizeMeters,
                Color.yellow);
        }

        private void UpdatePassthroughMarkerVisual(
            ref LineRenderer[] borderLines,
            ref LineRenderer[] axisLines,
            string prefix,
            MarkerDetectionSnapshot marker,
            bool hasMarker,
            float markerSizeMeters,
            Color borderColor)
        {
            EnsurePassthroughMarkerVisualLines(ref borderLines, ref axisLines, prefix, borderColor);
            if (!hasMarker || marker == null)
            {
                SetAxisLinesVisible(borderLines, false);
                SetAxisLinesVisible(axisLines, false);
                return;
            }

            SetMarkerBorder(borderLines, marker.vrMarker, markerSizeMeters);
            SetPoseAxes(axisLines, marker.vrMarker, m_axisLengthMeters);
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

            SetAxisLinesVisible(m_cameraBoundsDashLines, false);
            m_cameraBoundsDashLines = new LineRenderer[dashCount];
            var material = CreateMaterial(Color.black);
            for (var i = 0; i < m_cameraBoundsDashLines.Length; i++)
            {
                m_cameraBoundsDashLines[i] = CreateLineRenderer($"RobotMarkerCalibrationLeftCameraBoundsDash_{i:D2}", material, 0.0015f);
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
                Debug.Log($"RobotMarkerCalibration status: {message}");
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
                $"RobotMarkerCalibration camera input: camera={m_cameraAccess.CameraPosition} " +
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
                $"RobotMarkerCalibration OpenCV diagnostic: success={succeeded} " +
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
                $"RobotMarkerCalibration performance: success={succeeded} " +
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
                Debug.Log($"RobotMarkerCalibration saved raw OpenCV input image: {imagePath}");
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

        private void ScaleDetectionPointsToSourceResolution(
            float[] markerCorners,
            float[] axisPoints,
            Vector2Int detectionResolution,
            Vector2Int sourceResolution)
        {
            if (detectionResolution == sourceResolution)
            {
                return;
            }

            var scaleX = (float)sourceResolution.x / Mathf.Max(1, detectionResolution.x);
            var scaleY = (float)sourceResolution.y / Mathf.Max(1, detectionResolution.y);
            ScalePointArray(markerCorners, scaleX, scaleY);
            ScalePointArray(axisPoints, scaleX, scaleY);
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
            SetTcpMarkerAxisDiagnosticVisible(false);
            if (!string.IsNullOrEmpty(ArucoNative.LastErrorMessage))
            {
                return $"OpenCV error\n{ArucoNative.LastErrorMessage}\nSamples: {m_sessionMetadata.samples.Count}";
            }

            return $"Need robot {m_robotMarkerId} + table {m_tableMarkerId}\n{m_arucoDictionary}\nSamples: {m_sessionMetadata.samples.Count}";
        }

        private string BuildDetectionSuccessStatus()
        {
            var status =
                $"Robot {m_robotMarkerId} + table {m_tableMarkerId}\n" +
                $"{m_currentDetectionDictionary}\n" +
                $"Samples: {m_sessionMetadata.samples.Count}";
            if (!string.IsNullOrEmpty(m_lastAxisDiagnostic))
            {
                status += $"\n{m_lastAxisDiagnostic}";
            }

            return status;
        }

        private void UpdateCurrentMarkerSnapshots(bool robotSucceeded, bool tableSucceeded, Vector2Int resolution, CameraMatrix cameraMatrix)
        {
            var cameraPose = m_cameraAccess.GetCameraPose();
            var cameraPoseValue = new PoseValue(cameraPose.position, cameraPose.rotation);
            m_currentRobotMarker = robotSucceeded
                ? BuildMarkerSnapshot(resolution, cameraMatrix, cameraPoseValue, m_robotMarkerCorners, m_robotAxisPoints, m_robotMarkerPose)
                : null;
            m_currentTableMarker = tableSucceeded
                ? BuildMarkerSnapshot(resolution, cameraMatrix, cameraPoseValue, m_tableMarkerCorners, m_tableAxisPoints, m_tableMarkerPose)
                : null;
        }

        private MarkerDetectionSnapshot BuildMarkerSnapshot(
            Vector2Int resolution,
            CameraMatrix cameraMatrix,
            PoseValue cameraPose,
            float[] markerCorners,
            float[] axisPoints,
            float[] markerPose)
        {
            var cameraMarkerPosition = new Vector3(markerPose[3], markerPose[4], markerPose[5]);
            var cameraMarkerRotation = RotationFromRvec(markerPose[0], markerPose[1], markerPose[2]);
            var vrMarker = Compose(cameraPose, new PoseValue(cameraMarkerPosition, cameraMarkerRotation));
            return new MarkerDetectionSnapshot
            {
                resolution = resolution,
                cameraMatrix = cameraMatrix,
                cameraTimestamp = m_cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                cameraPosition = cameraPose.position,
                cameraRotation = cameraPose.rotation,
                markerCorners = CopyFloatArray(markerCorners),
                axisPoints = CopyFloatArray(axisPoints),
                cameraMarkerRvec = new[] { markerPose[0], markerPose[1], markerPose[2] },
                cameraMarkerTvec = new[] { markerPose[3], markerPose[4], markerPose[5] },
                unityCameraMarkerPosition = cameraMarkerPosition,
                unityCameraMarkerRotation = cameraMarkerRotation,
                vrMarker = vrMarker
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
            if (!m_hasCurrentRobotMarker || !m_hasCurrentTableMarker || m_currentRobotMarker == null || m_currentTableMarker == null)
            {
                SetStatus("Need both markers to save");
                return;
            }
            var tableMarkerToRobotMarker = ComputeTableMarkerToRobotMarker(
                m_currentRobotMarker.vrMarker,
                m_currentTableMarker.vrMarker);
            var vrRobotBase = m_hasRobotBaseToRobotMarker
                ? ComputeVrRobotBase(m_currentRobotMarker.vrMarker)
                : new PoseValue(Vector3.zero, Quaternion.identity);
            var sample = new CalibrationSampleMetadata
            {
                sample_index = m_nextSampleIndex++,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = m_currentTableMarker.cameraTimestamp,
                robot_marker_id = m_robotMarkerId,
                robot_marker_size_m = m_robotMarkerSizeMeters,
                table_marker_id = m_tableMarkerId,
                table_marker_size_m = m_tableMarkerSizeMeters,
                resolution = SerializableVector2Int.From(m_currentTableMarker.resolution),
                camera_matrix = CameraMatrixMetadata.From(m_currentTableMarker.cameraMatrix),
                camera_pose = PoseMetadata.From(m_currentTableMarker.cameraPosition, m_currentTableMarker.cameraRotation),
                unity_camera_robot_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = m_currentRobotMarker.cameraMarkerRvec,
                    tvec = m_currentRobotMarker.cameraMarkerTvec
                },
                unity_camera_table_marker_pose = new CameraMarkerPoseMetadata
                {
                    rvec = m_currentTableMarker.cameraMarkerRvec,
                    tvec = m_currentTableMarker.cameraMarkerTvec
                },
                vr_robot_marker = PoseMetadata.From(m_currentRobotMarker.vrMarker),
                vr_table_marker = PoseMetadata.From(m_currentTableMarker.vrMarker),
                vr_robot_base = PoseMetadata.From(vrRobotBase),
                table_marker_to_robot_marker = PoseMetadata.From(tableMarkerToRobotMarker),
                robot_marker_corners = m_currentRobotMarker.markerCorners,
                robot_axis_points = m_currentRobotMarker.axisPoints,
                table_marker_corners = m_currentTableMarker.markerCorners,
                table_axis_points = m_currentTableMarker.axisPoints
            };
            m_sessionMetadata.samples.Add(sample);
            UpdateSummaryAndPreview();
            SetStatus($"Saved sample {sample.sample_index:D3}\nSamples: {m_sessionMetadata.samples.Count}{FormatLastJsonSaveStatus()}");
            Debug.Log($"Saved RobotMarkerCalibration sample #{sample.sample_index:D3}: {m_sessionDir}");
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
            Debug.Log($"Removed RobotMarkerCalibration sample #{removed.sample_index:D3}: {m_sessionDir}");
        }

        private static PoseValue ComputeTableMarkerToRobotMarker(PoseValue vrRobotMarker, PoseValue vrTableMarker)
        {
            return Compose(Inverse(vrTableMarker), vrRobotMarker);
        }

        private PoseValue ComputeVrRobotBase(PoseValue vrRobotMarker)
        {
            return Compose(vrRobotMarker, Inverse(m_robotBaseToRobotMarker));
        }

        private IEnumerator ComputeAndWriteRobotBaseToRightEe()
        {
            var outputPath = Path.Combine(Application.persistentDataPath, m_robotBaseToRobotMarkerRelativePath);
            m_sessionMetadata.robot_base_to_robot_marker_path = outputPath;
            m_sessionMetadata.table_marker_to_robot_marker_output_path = Path.Combine(m_sessionDir, m_tableMarkerToRobotMarkerOutputFileName);

            string qposText = null;
            var qposPath = CombineStreamingPath(Application.streamingAssetsPath, m_robotQposStreamingRelativePath);
            yield return LoadStreamingText(qposPath, text => qposText = text);

            string urdfText = null;
            var urdfPath = CombineStreamingPath(Application.streamingAssetsPath, m_robotUrdfStreamingRelativePath);
            yield return LoadStreamingText(urdfPath, text => urdfText = text);

            var qpos = ParseQpos(qposText);
            if (!TryComputeUrdfFkUnity(urdfText, qpos, m_robotBaseLinkName, m_robotEeLinkName, out var robotBaseToRightEe))
            {
                Debug.LogWarning(
                    $"Failed to compute RobotBase_to_RightEE from qpos+URDF. " +
                    $"qpos={qposPath}, urdf={urdfPath}");
                yield break;
            }

            var directory = Path.GetDirectoryName(outputPath);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }

            var metadata = PoseFileMetadata.From(
                robotBaseToRightEe,
                m_robotBaseLinkName,
                m_robotEeLinkName,
                m_robotUrdfStreamingRelativePath,
                m_robotQposStreamingRelativePath);
            File.WriteAllText(outputPath, JsonUtility.ToJson(metadata, true));
            RecordJsonSaveComplete(outputPath);
            ApplyRobotBaseToRightEe(robotBaseToRightEe, outputPath, "computed_qpos_urdf");
        }

        private void ApplyRobotBaseToRightEe(PoseValue robotBaseToRightEe, string path, string source)
        {
            m_robotBaseToRobotMarker = Compose(robotBaseToRightEe, RightTcpToDetectedMarkerPose());
            m_hasRobotBaseToRobotMarker = true;
            m_sessionMetadata.robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker);
            m_sessionMetadata.robot_base_to_robot_marker_source =
                $"{source} + {m_robotProfile.robot_marker_transform_name}_to_detected_marker from robot profile {m_robotProfile.robot_id}";
            Debug.Log(
                $"Computed RobotBase_to_RightEE from qpos+URDF and wrote {path}. " +
                $"Applied {m_robotProfile.robot_marker_transform_name}_to_detected_marker from profile for preview only.");
        }

        private void UpdateSummaryAndPreview()
        {
            if (m_sessionMetadata.samples.Count == 0)
            {
                m_tableMarkerToRobotMarker = new PoseValue(Vector3.zero, Quaternion.identity);
                m_sessionMetadata.summary = new CalibrationSummaryMetadata
                {
                    sample_count = 0,
                    has_robot_base_to_robot_marker = m_hasRobotBaseToRobotMarker,
                    robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker)
                };
                m_sessionMetadata.table_marker_to_robot_marker = PoseMetadata.From(m_tableMarkerToRobotMarker);
                m_sessionMetadata.table_marker_to_robot_marker_output_path = string.Empty;
                DeleteSessionOutput(m_tableMarkerToRobotMarkerOutputFileName);
                return;
            }

            var tableMarkerToRobotMarkerPoses = new List<PoseValue>();
            foreach (var sample in m_sessionMetadata.samples)
            {
                tableMarkerToRobotMarkerPoses.Add(sample.table_marker_to_robot_marker.ToPoseValue());
            }

            m_tableMarkerToRobotMarker = AveragePoses(tableMarkerToRobotMarkerPoses);
            m_sessionMetadata.summary = new CalibrationSummaryMetadata
            {
                sample_count = m_sessionMetadata.samples.Count,
                has_robot_base_to_robot_marker = m_hasRobotBaseToRobotMarker,
                robot_base_to_robot_marker = PoseMetadata.From(m_robotBaseToRobotMarker),
                table_marker_to_robot_marker = PoseMetadata.From(m_tableMarkerToRobotMarker)
            };
            m_sessionMetadata.table_marker_to_robot_marker = PoseMetadata.From(m_tableMarkerToRobotMarker);

            WriteTableMarkerToRobotMarkerOutput(m_tableMarkerToRobotMarker);

            if (!m_hasRobotBaseToRobotMarker || m_currentTableMarker == null || m_sessionMetadata.samples.Count == 0)
            {
                return;
            }

            var latestSample = m_sessionMetadata.samples[m_sessionMetadata.samples.Count - 1];
            var vrRobotBase = latestSample.vr_robot_base.ToPoseValue();
            var tablePreviewRobotMarker = Compose(m_currentTableMarker.vrMarker, m_tableMarkerToRobotMarker);
            var tablePreviewRobotBase = ComputeVrRobotBase(tablePreviewRobotMarker);
            var previewDelta = Compose(Inverse(vrRobotBase), tablePreviewRobotBase);
            AddRobotBaseEstimateAxes(latestSample.sample_index, vrRobotBase);
            Debug.Log(
                $"RobotMarkerCalibration sample #{latestSample.sample_index:D3} RobotBase estimate " +
                $"directFromRobotMarker position={vrRobotBase.position}, rotation={vrRobotBase.rotation.eulerAngles}; " +
                $"tableMeanPreviewDelta positionMm={previewDelta.position.magnitude * 1000f:F1}, " +
                $"angleDeg={Quaternion.Angle(Quaternion.identity, previewDelta.rotation):F1}");
        }

        private void WriteTableMarkerToRobotMarkerOutput(PoseValue tableMarkerToRobotMarker)
        {
            var path = Path.Combine(m_sessionDir, m_tableMarkerToRobotMarkerOutputFileName);
            var directory = Path.GetDirectoryName(path);
            if (!string.IsNullOrEmpty(directory))
            {
                Directory.CreateDirectory(directory);
            }
            File.WriteAllText(path, JsonUtility.ToJson(PoseMetadata.From(tableMarkerToRobotMarker), true));
            RecordJsonSaveComplete(path);
            m_sessionMetadata.table_marker_to_robot_marker_output_path = path;
        }

        private void RecordJsonSaveComplete(string path)
        {
            var fileInfo = new FileInfo(path);
            m_lastJsonSaveStatus =
                $"json saved: {Path.GetFileName(path)} {fileInfo.Length} bytes @ {DateTime.Now:HH:mm:ss}";
            Debug.Log($"RobotMarkerCalibration JSON save complete: {path}, bytes={fileInfo.Length}");
        }

        private string FormatLastJsonSaveStatus()
        {
            return string.IsNullOrEmpty(m_lastJsonSaveStatus) ? string.Empty : $"\n{m_lastJsonSaveStatus}";
        }

        private void DeleteSessionOutput(string fileName)
        {
            var path = Path.Combine(m_sessionDir, fileName);
            if (File.Exists(path))
            {
                File.Delete(path);
                Debug.Log($"Deleted RobotMarkerCalibration session output: {path}");
            }
        }

        private void AddRobotBaseEstimateAxes(int sampleIndex, PoseValue vrRobotBase)
        {
            var origin = vrRobotBase.position;
            var length = m_robotBasePreviewAxisLengthMeters;
            var axisRoot = new GameObject($"RobotBaseEstimateSample{sampleIndex:D3}");
            var axisX = CreateLineRenderer($"{axisRoot.name}_X", CreateMaterial(Color.red), 0.01f);
            var axisY = CreateLineRenderer($"{axisRoot.name}_Y", CreateMaterial(Color.green), 0.01f);
            var axisZ = CreateLineRenderer($"{axisRoot.name}_Z", CreateMaterial(Color.blue), 0.01f);

            axisX.transform.SetParent(axisRoot.transform, true);
            axisY.transform.SetParent(axisRoot.transform, true);
            axisZ.transform.SetParent(axisRoot.transform, true);

            SetPoseAxes(new[] { axisX, axisY, axisZ }, vrRobotBase, length);

            Debug.Log(
                $"RobotMarkerCalibration added RobotBase estimate axes for sample {sampleIndex:D3}. " +
                $"position={vrRobotBase.position}, rotation={vrRobotBase.rotation.eulerAngles}");
        }

        private void UpdateTcpMarkerAxisDiagnostic(bool hasBothMarkers)
        {
            if (!m_showTcpMarkerAxisDiagnostic || !hasBothMarkers ||
                m_currentRobotMarker == null || m_currentTableMarker == null)
            {
                SetTcpMarkerAxisDiagnosticVisible(false);
                m_lastAxisDiagnostic = string.Empty;
                return;
            }

            if (m_sessionMetadata.samples.Count == 0)
            {
                SetTcpMarkerAxisDiagnosticVisible(false);
                m_lastAxisDiagnostic = "axis diag: save sample first";
                return;
            }

            EnsureTcpMarkerAxisDiagnosticLines();

            var inferredVrRobotMarker = Compose(m_currentTableMarker.vrMarker, m_tableMarkerToRobotMarker);
            var detectedVrRobotMarker = m_currentRobotMarker.vrMarker;
            var markerDelta = Compose(Inverse(inferredVrRobotMarker), detectedVrRobotMarker);
            var positionErrorMeters = markerDelta.position.magnitude;
            var angleErrorDegrees = Quaternion.Angle(Quaternion.identity, markerDelta.rotation);

            SetPoseAxes(m_detectedRobotMarkerAxes, detectedVrRobotMarker, m_detectedRobotMarkerAxisLengthMeters);
            SetPoseAxes(m_inferredRightTcpAxes, inferredVrRobotMarker, m_inferredRightTcpAxisLengthMeters);

            m_lastAxisDiagnostic =
                $"axis diag d={positionErrorMeters * 1000f:F1}mm a={angleErrorDegrees:F1}deg";
        }

        private void EnsureTcpMarkerAxisDiagnosticLines()
        {
            if (m_detectedRobotMarkerAxes == null)
            {
                m_detectedRobotMarkerAxes = CreatePoseAxisLines(
                    "DetectedRobotMarker",
                    0.004f,
                    new[] { Color.red, Color.green, Color.blue });
            }

            if (m_inferredRightTcpAxes == null)
            {
                m_inferredRightTcpAxes = CreatePoseAxisLines(
                    "InferredRobotMarker",
                    0.002f,
                    new[]
                    {
                        new Color(1f, 0.55f, 0.55f, 0.95f),
                        new Color(0.55f, 1f, 0.55f, 0.95f),
                        new Color(0.55f, 0.75f, 1f, 0.95f)
                    });
            }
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

        private static void SetPoseAxes(LineRenderer[] axes, PoseValue pose, float length)
        {
            var origin = pose.position;
            SetWorldLine(axes[0], origin, origin + pose.rotation * Vector3.right * length);
            SetWorldLine(axes[1], origin, origin + pose.rotation * Vector3.up * length);
            SetWorldLine(axes[2], origin, origin + pose.rotation * Vector3.forward * length);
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

        private void SetTcpMarkerAxisDiagnosticVisible(bool visible)
        {
            SetAxisLinesVisible(m_detectedRobotMarkerAxes, visible);
            SetAxisLinesVisible(m_inferredRightTcpAxes, visible);
        }

        private static void SetAxisLinesVisible(LineRenderer[] axes, bool visible)
        {
            if (axes == null)
            {
                return;
            }

            foreach (var axis in axes)
            {
                if (axis != null)
                {
                    axis.enabled = visible;
                }
            }
        }

        private IEnumerator LoadStreamingText(string path, Action<string> onLoaded)
        {
            string text = null;
            if (IsWebPath(path))
            {
                using (var request = UnityWebRequest.Get(path))
                {
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.Success)
                    {
                        text = request.downloadHandler.text;
                    }
                    else
                    {
                        Debug.LogWarning($"Failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }

            onLoaded(text);
        }

        private Dictionary<string, float> ParseQpos(string json)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                Debug.LogWarning("RobotMarkerCalibration qpos file missing.");
                return qpos;
            }

            var qposMatch = Regex.Match(json, "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}", RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                Debug.LogWarning("RobotMarkerCalibration qpos object missing.");
                return qpos;
            }

            foreach (Match match in Regex.Matches(
                         qposMatch.Groups["body"].Value,
                         "\"(?<name>[^\"]+)\"\\s*:\\s*(?<value>[-+0-9.eE]+)"))
            {
                if (float.TryParse(match.Groups["value"].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
                {
                    qpos[match.Groups["name"].Value] = value;
                }
            }

            Debug.Log($"RobotMarkerCalibration loaded qpos joints: {qpos.Count}");
            return qpos;
        }

        private static bool TryComputeUrdfFkUnity(
            string urdfText,
            Dictionary<string, float> qpos,
            string baseLinkName,
            string targetLinkName,
            out PoseValue baseToTarget)
        {
            baseToTarget = new PoseValue(Vector3.zero, Quaternion.identity);
            if (string.IsNullOrEmpty(urdfText) ||
                string.IsNullOrWhiteSpace(baseLinkName) ||
                string.IsNullOrWhiteSpace(targetLinkName))
            {
                return false;
            }

            var joints = ParseUrdfJoints(urdfText);
            var linkPoses = new Dictionary<string, UrdfTransform>
            {
                [baseLinkName] = UrdfTransform.Identity
            };

            var progressed = true;
            while (progressed && !linkPoses.ContainsKey(targetLinkName))
            {
                progressed = false;
                foreach (var joint in joints)
                {
                    if (!linkPoses.TryGetValue(joint.parentLink, out var parentPose) ||
                        linkPoses.ContainsKey(joint.childLink))
                    {
                        continue;
                    }

                    var jointPose = ComposeUrdf(joint.origin, JointMotionTransform(joint, qpos));
                    linkPoses[joint.childLink] = ComposeUrdf(parentPose, jointPose);
                    progressed = true;
                }
            }

            if (!linkPoses.TryGetValue(targetLinkName, out var rosBaseToTarget))
            {
                return false;
            }

            baseToTarget = RosTransformToUnity(rosBaseToTarget);
            return true;
        }

        private static List<UrdfJoint> ParseUrdfJoints(string urdfText)
        {
            var document = new XmlDocument();
            document.LoadXml(urdfText);
            var joints = new List<UrdfJoint>();
            var jointNodes = document.SelectNodes("//joint");
            if (jointNodes == null)
            {
                return joints;
            }

            foreach (XmlNode jointNode in jointNodes)
            {
                var parentNode = jointNode.SelectSingleNode("parent");
                var childNode = jointNode.SelectSingleNode("child");
                if (parentNode?.Attributes?["link"] == null || childNode?.Attributes?["link"] == null)
                {
                    continue;
                }

                var originNode = jointNode.SelectSingleNode("origin");
                var axisNode = jointNode.SelectSingleNode("axis");
                var rosPosition = ParseVector3Attribute(originNode, "xyz", Vector3.zero);
                var rosRpy = ParseVector3Attribute(originNode, "rpy", Vector3.zero);
                var rosAxis = ParseVector3Attribute(axisNode, "xyz", Vector3.forward);

                joints.Add(new UrdfJoint
                {
                    name = jointNode.Attributes?["name"]?.Value ?? "",
                    type = jointNode.Attributes?["type"]?.Value ?? "fixed",
                    parentLink = parentNode.Attributes["link"].Value,
                    childLink = childNode.Attributes["link"].Value,
                    origin = new UrdfTransform(rosPosition, Matrix3x3FromRosRpy(rosRpy.x, rosRpy.y, rosRpy.z)),
                    axis = rosAxis.normalized
                });
            }

            return joints;
        }

        private static UrdfTransform JointMotionTransform(UrdfJoint joint, Dictionary<string, float> qpos)
        {
            qpos ??= new Dictionary<string, float>();
            qpos.TryGetValue(joint.name, out var value);
            if (joint.type == "revolute" || joint.type == "continuous")
            {
                return new UrdfTransform(Vector3.zero, Matrix3x3FromAxisAngle(joint.axis, value));
            }

            if (joint.type == "prismatic")
            {
                return new UrdfTransform(joint.axis * value, Identity3x3());
            }

            return UrdfTransform.Identity;
        }

        private static Vector3 ParseVector3Attribute(XmlNode node, string attributeName, Vector3 fallback)
        {
            var value = node?.Attributes?[attributeName]?.Value;
            if (string.IsNullOrWhiteSpace(value))
            {
                return fallback;
            }

            var parts = value.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length != 3 ||
                !float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var x) ||
                !float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var y) ||
                !float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out var z))
            {
                return fallback;
            }

            return new Vector3(x, y, z);
        }

        private static Vector3 RosVectorToUnity(Vector3 ros)
        {
            return new Vector3(-ros.y, ros.z, ros.x);
        }

        private static PoseValue RosTransformToUnity(UrdfTransform rosTransform)
        {
            return new PoseValue(
                RosVectorToUnity(rosTransform.position),
                QuaternionFromMatrix(RosRotationToUnity(rosTransform.rotation)));
        }

        private static UrdfTransform ComposeUrdf(UrdfTransform parent, UrdfTransform child)
        {
            return new UrdfTransform(
                parent.position + Multiply3x3Vector(parent.rotation, child.position),
                Multiply3x3(parent.rotation, child.rotation));
        }

        private static float[,] Matrix3x3FromRosRpy(float roll, float pitch, float yaw)
        {
            var cr = Mathf.Cos(roll);
            var sr = Mathf.Sin(roll);
            var cp = Mathf.Cos(pitch);
            var sp = Mathf.Sin(pitch);
            var cy = Mathf.Cos(yaw);
            var sy = Mathf.Sin(yaw);

            return new[,]
            {
                { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr },
                { sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr },
                { -sp, cp * sr, cp * cr }
            };
        }

        private static float[,] Matrix3x3FromAxisAngle(Vector3 axis, float angle)
        {
            if (axis.sqrMagnitude < 1e-12f)
            {
                return Identity3x3();
            }

            axis.Normalize();
            var x = axis.x;
            var y = axis.y;
            var z = axis.z;
            var c = Mathf.Cos(angle);
            var s = Mathf.Sin(angle);
            var t = 1f - c;

            return new[,]
            {
                { t * x * x + c, t * x * y - s * z, t * x * z + s * y },
                { t * x * y + s * z, t * y * y + c, t * y * z - s * x },
                { t * x * z - s * y, t * y * z + s * x, t * z * z + c }
            };
        }

        private static float[,] Identity3x3()
        {
            return new[,]
            {
                { 1f, 0f, 0f },
                { 0f, 1f, 0f },
                { 0f, 0f, 1f }
            };
        }

        private static float[,] RosRotationToUnity(float[,] ros)
        {
            var c = new[,]
            {
                { 0f, -1f, 0f },
                { 0f, 0f, 1f },
                { 1f, 0f, 0f }
            };
            return Multiply3x3(Multiply3x3(c, ros), Transpose3x3(c));
        }

        private static float[,] Matrix3x3FromQuaternion(Quaternion rotation)
        {
            rotation = NormalizeQuaternion(rotation);
            var xx = rotation.x * rotation.x;
            var yy = rotation.y * rotation.y;
            var zz = rotation.z * rotation.z;
            var xy = rotation.x * rotation.y;
            var xz = rotation.x * rotation.z;
            var yz = rotation.y * rotation.z;
            var wx = rotation.w * rotation.x;
            var wy = rotation.w * rotation.y;
            var wz = rotation.w * rotation.z;

            return new[,]
            {
                { 1f - 2f * (yy + zz), 2f * (xy - wz), 2f * (xz + wy) },
                { 2f * (xy + wz), 1f - 2f * (xx + zz), 2f * (yz - wx) },
                { 2f * (xz - wy), 2f * (yz + wx), 1f - 2f * (xx + yy) }
            };
        }

        private static float[,] Multiply3x3(float[,] a, float[,] b)
        {
            var result = new float[3, 3];
            for (var row = 0; row < 3; row++)
            {
                for (var col = 0; col < 3; col++)
                {
                    result[row, col] =
                        a[row, 0] * b[0, col] +
                        a[row, 1] * b[1, col] +
                        a[row, 2] * b[2, col];
                }
            }
            return result;
        }

        private static Vector3 Multiply3x3Vector(float[,] matrix, Vector3 vector)
        {
            return new Vector3(
                matrix[0, 0] * vector.x + matrix[0, 1] * vector.y + matrix[0, 2] * vector.z,
                matrix[1, 0] * vector.x + matrix[1, 1] * vector.y + matrix[1, 2] * vector.z,
                matrix[2, 0] * vector.x + matrix[2, 1] * vector.y + matrix[2, 2] * vector.z);
        }

        private static float[,] Transpose3x3(float[,] value)
        {
            return new[,]
            {
                { value[0, 0], value[1, 0], value[2, 0] },
                { value[0, 1], value[1, 1], value[2, 1] },
                { value[0, 2], value[1, 2], value[2, 2] }
            };
        }

        private static Quaternion QuaternionFromMatrix(float[,] matrix)
        {
            var forward = new Vector3(matrix[0, 2], matrix[1, 2], matrix[2, 2]);
            var upwards = new Vector3(matrix[0, 1], matrix[1, 1], matrix[2, 1]);
            return NormalizeQuaternion(Quaternion.LookRotation(forward, upwards));
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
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
            var unityCx = intrinsics.PrincipalPoint.x * cropScale - cropX;
            var unityCy = intrinsics.PrincipalPoint.y * cropScale - cropY;
            return new CameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                unityCx,
                height - 1f - unityCy);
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

        private PoseValue RightTcpToDetectedMarkerPose()
        {
            return new PoseValue(
                m_robotProfile.right_tcp_to_detected_marker_position_meters,
                m_robotProfile.RightTcpToDetectedMarkerRotation());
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
            public PoseValue vrMarker;
        }

        private sealed class UrdfJoint
        {
            public string name;
            public string type;
            public string parentLink;
            public string childLink;
            public UrdfTransform origin;
            public Vector3 axis;
        }

        private readonly struct UrdfTransform
        {
            public static UrdfTransform Identity => new(Vector3.zero, Identity3x3());

            public readonly Vector3 position;
            public readonly float[,] rotation;

            public UrdfTransform(Vector3 position, float[,] rotation)
            {
                this.position = position;
                this.rotation = rotation;
            }
        }

        [Serializable]
        private class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public string dictionary;
            public int robot_marker_id;
            public float robot_marker_size_m;
            public int table_marker_id;
            public float table_marker_size_m;
            public string robot_base_to_robot_marker_path;
            public string robot_base_to_robot_marker_source;
            public PoseMetadata robot_base_to_robot_marker;
            public string table_marker_to_robot_marker_output_path;
            public PoseMetadata table_marker_to_robot_marker;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples;
        }

        [Serializable]
        private class CalibrationSummaryMetadata
        {
            public int sample_count;
            public bool has_robot_base_to_robot_marker;
            public PoseMetadata robot_base_to_robot_marker;
            public PoseMetadata table_marker_to_robot_marker;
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
            public int robot_marker_id;
            public float robot_marker_size_m;
            public int table_marker_id;
            public float table_marker_size_m;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata camera_pose;
            public CameraMarkerPoseMetadata unity_camera_robot_marker_pose;
            public CameraMarkerPoseMetadata unity_camera_table_marker_pose;
            public PoseMetadata vr_robot_marker;
            public PoseMetadata vr_table_marker;
            public PoseMetadata vr_robot_base;
            public PoseMetadata table_marker_to_robot_marker;
            public float[] robot_marker_corners;
            public float[] robot_axis_points;
            public float[] table_marker_corners;
            public float[] table_axis_points;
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

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());

            public bool HasRotation() =>
                Mathf.Abs(rotation_xyzw.x) > 1e-6f ||
                Mathf.Abs(rotation_xyzw.y) > 1e-6f ||
                Mathf.Abs(rotation_xyzw.z) > 1e-6f ||
                Mathf.Abs(rotation_xyzw.w) > 1e-6f;
        }

        [Serializable]
        private class PoseFileMetadata
        {
            public string schema;
            public string frame;
            public string robot_base_link;
            public string robot_ee_link;
            public string source;
            public string urdf;
            public string qpos;
            public string unit;
            public string rotation_order;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseFileMetadata From(
                PoseValue value,
                string robotBaseLink,
                string robotEeLink,
                string urdfPath,
                string qposPath) => new()
            {
                schema = "pose_value_v1",
                frame = "RobotBase_to_RightEE",
                robot_base_link = robotBaseLink,
                robot_ee_link = robotEeLink,
                source = "computed_at_RobotMarkerCalibration_session_start_from_urdf_fk_and_qpos",
                urdf = urdfPath,
                qpos = qposPath,
                unit = "meter",
                rotation_order = "xyzw",
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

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
