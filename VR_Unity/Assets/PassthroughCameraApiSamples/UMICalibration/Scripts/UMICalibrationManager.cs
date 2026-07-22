// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.UMICalibration
{
    [MetaCodeSample("PassthroughCameraApiSamples-UMICalibration")]
    public class UMICalibrationManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_leftCameraAccess;
        [SerializeField] private PassthroughCameraAccess m_rightCameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_markerId;
        [SerializeField] private float m_markerSizeMeters = 0.04f;
        [SerializeField] private float m_axisLengthMeters = 0.02f;
        [SerializeField] private TargetController m_targetController = TargetController.Right;
        [SerializeField] private string m_captureDirectoryName = "UMICalibrationCaptures";
        [SerializeField] private bool m_saveDebugComparisonPacket = true;
        [SerializeField] private string m_debugComparisonDirectoryName = "debug_compare";
        [SerializeField] private float m_visualDetectionIntervalSeconds = 0.05f;
        [SerializeField] private Vector3 m_previewLocalPosition = new(0f, 0f, 1.1f);
        [SerializeField] private Vector2 m_previewSize = new(960f, 720f);
        [SerializeField] private float m_previewScale = 0.001f;
        [SerializeField] private Vector3 m_statusLocalPosition = new(-0.48f, 0.27f, 1.1f);

        private bool m_captureInProgress;
        private string m_sessionId;
        private string m_sessionDir;
        private int m_nextCaptureIndex = 1;
        private TextMesh m_statusText;
        private Coroutine m_clearStatusCoroutine;
        private Transform m_leftController;
        private Transform m_rightController;
        private PoseValue m_leftFirstCapturePose;
        private PoseValue m_rightFirstCapturePose;
        private bool m_hasLeftFirstCapturePose;
        private bool m_hasRightFirstCapturePose;
        private readonly UMICalibrationOutput m_output = new();
        private readonly Dictionary<string, int> m_perCameraCounts = new();
        private float[] m_markerCorners;
        private float[] m_axisPoints;
        private float[] m_markerPose;
        private Color32[] m_pixels;
        private RectTransform m_markerOverlayRoot;
        private RawImage m_cameraRawImage;
        private MarkerOverlay m_markerOverlay;
        private LineRenderer[] m_projectedMarkerBorderLines;
        private LineRenderer[] m_projectedMarkerAxisLines;
        private PassthroughCameraAccess m_visualCameraAccess;
        private PoseValue m_visualWorldMarker;
        private bool m_hasVisualMarker;
        private bool m_previewVisible;
        private float m_nextVisualDetectionTime;

        private void Awake()
        {
            DisableRuntimeRecenter();
            m_leftCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Left, m_leftCameraAccess);
            m_rightCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Right, m_rightCameraAccess);
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            m_markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_markerPose = new float[ArucoNative.PoseFloatsPerMarker];

            m_sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            m_sessionDir = Path.Combine(Application.persistentDataPath, m_captureDirectoryName);
            Directory.CreateDirectory(m_sessionDir);
            m_perCameraCounts["left"] = 0;
            m_perCameraCounts["right"] = 0;
            CreateCameraPreview();
            CreateStatusText();
            InitializeOutput();
            Debug.Log($"UMICalibration output will be saved to: {m_sessionDir}");
        }

        private void Update()
        {
            UpdateRawCameraPreview();
            UpdateLiveMarkerDetection();
            UpdateIdleStatus();

            if (m_captureInProgress)
            {
                return;
            }

            if (OVRInput.GetDown(OVRInput.RawButton.Y))
            {
                StartCoroutine(SaveCalibrationSample(TargetController.Right));
            }
            else if (OVRInput.GetDown(OVRInput.RawButton.B))
            {
                StartCoroutine(SaveCalibrationSample(TargetController.Left));
            }
        }

        private void UpdateRawCameraPreview()
        {
            if (m_cameraRawImage == null)
            {
                return;
            }

            m_previewVisible = OVRInput.Get(OVRInput.RawButton.LIndexTrigger) ||
                               OVRInput.Get(OVRInput.RawButton.RIndexTrigger);
            if (m_previewVisible && IsCameraReady(m_leftCameraAccess))
            {
                m_cameraRawImage.texture = m_leftCameraAccess.GetTexture();
                SetPreviewAspect(m_leftCameraAccess.CurrentResolution);
            }

            m_cameraRawImage.enabled = m_previewVisible && m_cameraRawImage.texture != null;
            m_markerOverlay.SetVisible(m_previewVisible && m_hasVisualMarker);
            SetLinesVisible(m_projectedMarkerBorderLines, !m_previewVisible && m_hasVisualMarker);
            SetLinesVisible(m_projectedMarkerAxisLines, !m_previewVisible && m_hasVisualMarker);
        }

        private void UpdateLiveMarkerDetection()
        {
            if (Time.unscaledTime < m_nextVisualDetectionTime)
            {
                return;
            }

            m_nextVisualDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_visualDetectionIntervalSeconds);
            m_hasVisualMarker = TryDetectVisualMarker(m_leftCameraAccess);
            if (!m_hasVisualMarker)
            {
                m_markerOverlay.SetVisible(false);
                SetLinesVisible(m_projectedMarkerBorderLines, false);
                SetLinesVisible(m_projectedMarkerAxisLines, false);
                return;
            }

            var resolution = m_visualCameraAccess.CurrentResolution;
            UpdateMarkerOverlay(resolution.x, resolution.y);
            UpdateProjectedMarkerVisual();
            UpdateRawCameraPreview();
        }

        private bool TryDetectVisualMarker(PassthroughCameraAccess cameraAccess)
        {
            if (!IsCameraReady(cameraAccess))
            {
                return false;
            }

            var resolution = cameraAccess.CurrentResolution;
            var pixels = CopyPixels(cameraAccess.GetColors(), resolution.x * resolution.y, ref m_pixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(cameraAccess, resolution);
            if (!ArucoNative.TryDetectMarkerPose(
                    pixels,
                    resolution.x,
                    resolution.y,
                    m_arucoDictionary,
                    m_markerId,
                    m_markerSizeMeters,
                    cameraMatrix.fx,
                    cameraMatrix.fy,
                    cameraMatrix.cx,
                    cameraMatrix.cy,
                    m_axisLengthMeters,
                    m_markerCorners,
                    m_axisPoints,
                    m_markerPose))
            {
                return false;
            }

            var cameraPose = cameraAccess.GetCameraPose();
            var worldCamera = new PoseValue(cameraPose.position, cameraPose.rotation);
            var cameraMarker = new PoseValue(
                new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]),
                RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]));
            m_visualCameraAccess = cameraAccess;
            m_visualWorldMarker = Compose(worldCamera, cameraMarker);
            return true;
        }

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("UMICalibration disabled OVRManager.AllowRecenter for calibration stability.");
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType position, PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCameraAccess(configured, position);
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == position)
                {
                    ConfigureCameraAccess(cameraAccess, position);
                    return cameraAccess;
                }
            }

            var go = new GameObject($"UMICalibration{position}CameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            created.enabled = false;
            ConfigureCameraAccess(created, position);
            created.enabled = true;
            go.SetActive(true);
            return created;
        }

        private void ConfigureCameraAccess(PassthroughCameraAccess cameraAccess, PassthroughCameraAccess.CameraPositionType position)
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

        private IEnumerator SaveCalibrationSample(TargetController targetController)
        {
            m_captureInProgress = true;
            SetTargetController(targetController);
            ShowStatus("Saving...");

            while (!IsCameraReady(m_leftCameraAccess) || !IsCameraReady(m_rightCameraAccess))
            {
                yield return null;
            }

            var controllerPose = ReadControllerPose();
            if (!controllerPose.valid)
            {
                ShowStatus($"{TargetControllerName()} pose invalid", 2f);
                m_captureInProgress = false;
                yield break;
            }

            var captureIndex = m_nextCaptureIndex++;
            var savedCount = 0;
            savedCount += TryAppendCameraSample(captureIndex, "left", m_leftCameraAccess, controllerPose) ? 1 : 0;
            savedCount += TryAppendCameraSample(captureIndex, "right", m_rightCameraAccess, controllerPose) ? 1 : 0;

            if (savedCount > 0)
            {
                RememberFirstCapturePose(controllerPose.ToPoseValue());
                UpdateSummary();
                WriteCalibrationOutput();
                ShowStatus($"Saved\n#{captureIndex:D3}\n+{savedCount}", 2f);
                Debug.Log($"Saved UMICalibration capture #{captureIndex:D3}: detections={savedCount}, output={OutputPath()}");
            }
            else
            {
                ShowStatus("Marker not found", 2f);
                Debug.LogWarning($"UMICalibration capture #{captureIndex:D3}: marker {m_markerId} not found in either camera.");
            }

            m_captureInProgress = false;
        }

        private bool TryAppendCameraSample(int captureIndex, string cameraLabel, PassthroughCameraAccess cameraAccess, PoseMetadata controllerPose)
        {
            var resolution = cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = CopyPixels(cameraAccess.GetColors(), pixelCount, ref m_pixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(cameraAccess, resolution);
            var succeeded = ArucoNative.TryDetectMarkerPose(
                pixels,
                resolution.x,
                resolution.y,
                m_arucoDictionary,
                m_markerId,
                m_markerSizeMeters,
                cameraMatrix.fx,
                cameraMatrix.fy,
                cameraMatrix.cx,
                cameraMatrix.cy,
                m_axisLengthMeters,
                m_markerCorners,
                m_axisPoints,
                m_markerPose);

            if (!succeeded)
            {
                return false;
            }

            var cameraPose = cameraAccess.GetCameraPose();
            var worldCamera = new PoseValue(cameraPose.position, cameraPose.rotation);
            var cameraMarker = new PoseValue(
                new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]),
                RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]));
            var worldMarker = Compose(worldCamera, cameraMarker);
            var worldController = controllerPose.ToPoseValue();
            var controllerMarker = Compose(Inverse(worldController), worldMarker);
            var worldDelta = worldMarker.position - worldController.position;

            var sample = new CalibrationSampleMetadata
            {
                capture_index = captureIndex,
                capture_id = $"{m_sessionId}_{captureIndex:D3}_{cameraLabel}",
                camera = cameraLabel,
                target_controller = TargetControllerName(),
                marker_id = m_markerId,
                marker_center_px = MarkerCenterPx(m_markerCorners),
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                unity_time = Time.time,
                realtime_since_startup = Time.realtimeSinceStartup,
                camera_timestamp = cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                resolution = SerializableVector2Int.From(resolution),
                camera_matrix = CameraMatrixMetadata.From(cameraMatrix),
                world_controller = PoseMetadata.From(worldController),
                world_marker = PoseMetadata.From(worldMarker),
                world_marker_minus_controller_m = SerializableVector3.From(worldDelta),
                world_distance_m = worldDelta.magnitude,
                camera_marker = PoseMetadata.From(cameraMarker),
                controller_marker = PoseMetadata.From(controllerMarker),
                marker_controller = PoseMetadata.From(Inverse(controllerMarker)),
                corners_px = CopyFloatArray(m_markerCorners)
            };

            m_output.samples.Add(sample);
            if (m_saveDebugComparisonPacket)
            {
                WriteDebugComparisonPacket(captureIndex, cameraLabel, pixels, resolution, cameraAccess, worldCamera, sample);
            }

            m_perCameraCounts[cameraLabel]++;
            return true;
        }

        private void WriteDebugComparisonPacket(
            int captureIndex,
            string cameraLabel,
            Color32[] pixels,
            Vector2Int resolution,
            PassthroughCameraAccess cameraAccess,
            PoseValue worldCamera,
            CalibrationSampleMetadata sample)
        {
            var directory = Path.Combine(m_sessionDir, m_debugComparisonDirectoryName);
            Directory.CreateDirectory(directory);
            var prefix = $"{cameraLabel}_{captureIndex:D3}";
            var imageFileName = $"{prefix}.png";
            SavePng(Path.Combine(directory, imageFileName), pixels, resolution.x, resolution.y);

            var packet = new DebugComparisonPacket
            {
                session_id = m_sessionId,
                capture_index = captureIndex,
                camera = cameraLabel,
                target_controller = TargetControllerName(),
                dictionary = m_arucoDictionary.ToString(),
                marker_id = m_markerId,
                marker_size_m = m_markerSizeMeters,
                image_png = imageFileName,
                saved_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                camera_intrinsics = CameraIntrinsicsMetadata.From(cameraAccess),
                camera_matrix = sample.camera_matrix,
                world_camera = PoseMetadata.From(worldCamera),
                unity_online = sample
            };

            File.WriteAllText(Path.Combine(directory, $"{prefix}_unity_online.json"), JsonUtility.ToJson(packet, true));
        }

        private void InitializeOutput()
        {
            m_output.session_id = m_sessionId;
            m_output.started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            m_output.target_controller = TargetControllerName();
            m_output.cameras = new[] { "left", "right" };
            m_output.dictionary = m_arucoDictionary.ToString();
            m_output.marker_id = m_markerId;
            m_output.marker_size_m = m_markerSizeMeters;
            m_output.output_path = OutputPath();
            m_output.sample_count = m_output.samples.Count;
            m_output.per_camera_counts = new CameraCounts
            {
                left = m_perCameraCounts["left"],
                right = m_perCameraCounts["right"]
            };
            m_output.summary = CalibrationSummaryMetadata.From(m_output.samples);
            m_output.notes = new[]
            {
                "controller_marker means T_controller_marker = inverse(T_world_controller) * T_world_marker.",
                "world_controller and world_marker are in the Quest/Unity world coordinate frame.",
                "This scene performs online ArUco detection and normally saves only this calibration JSON.",
                "When debug comparison packets are enabled, PNGs and Unity online detection JSON are saved under debug_compare.",
                "Both left and right camera detections are combined for the selected target controller.",
                "Button mapping: left-controller Y saves right_controller calibration; right-controller B saves left_controller calibration.",
                "Distortion coefficients are assumed to be zero."
            };
        }

        private void SetTargetController(TargetController targetController)
        {
            if (m_targetController == targetController)
            {
                return;
            }

            if (m_output.samples.Count > 0)
            {
                Debug.LogWarning(
                    $"UMICalibration target changed from {TargetControllerName()} to {TargetControllerName(targetController)}. " +
                    "Clearing current in-memory calibration samples to avoid mixing controller frames.");
                m_output.samples.Clear();
                m_perCameraCounts["left"] = 0;
                m_perCameraCounts["right"] = 0;
                m_nextCaptureIndex = 1;
            }

            m_targetController = targetController;
            InitializeOutput();
        }

        private void UpdateSummary()
        {
            m_output.sample_count = m_output.samples.Count;
            m_output.per_camera_counts = new CameraCounts
            {
                left = m_perCameraCounts["left"],
                right = m_perCameraCounts["right"]
            };
            m_output.summary = CalibrationSummaryMetadata.From(m_output.samples);
        }

        private void WriteCalibrationOutput()
        {
            File.WriteAllText(OutputPath(), JsonUtility.ToJson(m_output, true));
        }

        private string OutputPath()
        {
            return Path.Combine(m_sessionDir, $"controller_marker_calibration_{TargetControllerName()}.json");
        }

        private PoseMetadata ReadControllerPose()
        {
            var objectName = m_targetController == TargetController.Left ? "LeftControllerAnchor" : "RightControllerAnchor";
            var go = GameObject.Find(objectName);
            if (go == null)
            {
                return new PoseMetadata { valid = false };
            }

            return PoseMetadata.From(new PoseValue(go.transform.position, go.transform.rotation));
        }

        private string TargetControllerName()
        {
            return TargetControllerName(m_targetController);
        }

        private static string TargetControllerName(TargetController targetController)
        {
            return targetController == TargetController.Left ? "left_controller" : "right_controller";
        }

        private void RememberFirstCapturePose(PoseValue controllerPose)
        {
            if (m_targetController == TargetController.Left)
            {
                if (!m_hasLeftFirstCapturePose)
                {
                    m_leftFirstCapturePose = controllerPose;
                    m_hasLeftFirstCapturePose = true;
                }
                return;
            }

            if (!m_hasRightFirstCapturePose)
            {
                m_rightFirstCapturePose = controllerPose;
                m_hasRightFirstCapturePose = true;
            }
        }

        private void CreateCameraPreview()
        {
            var centerEye = GameObject.Find("CenterEyeAnchor");
            var canvasGo = new GameObject("UMICalibrationCameraPreview");
            if (centerEye != null)
            {
                canvasGo.transform.SetParent(centerEye.transform, false);
            }
            canvasGo.transform.localPosition = m_previewLocalPosition;
            canvasGo.transform.localRotation = Quaternion.identity;
            canvasGo.transform.localScale = Vector3.one * m_previewScale;

            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvasGo.AddComponent<CanvasScaler>();
            var canvasRect = canvasGo.GetComponent<RectTransform>();
            canvasRect.sizeDelta = m_previewSize;

            var imageGo = new GameObject("RawCameraImage");
            imageGo.transform.SetParent(canvasGo.transform, false);
            var imageRect = imageGo.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_cameraRawImage = imageGo.AddComponent<RawImage>();
            m_cameraRawImage.raycastTarget = false;
            m_cameraRawImage.enabled = false;

            var markerRootGo = new GameObject("MarkerOverlay");
            markerRootGo.transform.SetParent(imageGo.transform, false);
            m_markerOverlayRoot = markerRootGo.AddComponent<RectTransform>();
            m_markerOverlayRoot.anchorMin = Vector2.zero;
            m_markerOverlayRoot.anchorMax = Vector2.one;
            m_markerOverlayRoot.offsetMin = Vector2.zero;
            m_markerOverlayRoot.offsetMax = Vector2.zero;
            m_markerOverlay = MarkerOverlay.Create(m_markerOverlayRoot, "DetectedMarker", 3f);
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

        private void UpdateMarkerOverlay(int imageWidth, int imageHeight)
        {
            var overlaySize = m_markerOverlayRoot.rect.size;
            var p0 = PixelToOverlayPoint(m_markerCorners[0], m_markerCorners[1], imageWidth, imageHeight, overlaySize);
            var p1 = PixelToOverlayPoint(m_markerCorners[2], m_markerCorners[3], imageWidth, imageHeight, overlaySize);
            var p2 = PixelToOverlayPoint(m_markerCorners[4], m_markerCorners[5], imageWidth, imageHeight, overlaySize);
            var p3 = PixelToOverlayPoint(m_markerCorners[6], m_markerCorners[7], imageWidth, imageHeight, overlaySize);
            var origin = PixelToOverlayPoint(m_axisPoints[0], m_axisPoints[1], imageWidth, imageHeight, overlaySize);
            var axisX = PixelToOverlayPoint(m_axisPoints[2], m_axisPoints[3], imageWidth, imageHeight, overlaySize);
            var axisY = PixelToOverlayPoint(m_axisPoints[4], m_axisPoints[5], imageWidth, imageHeight, overlaySize);
            var axisZ = PixelToOverlayPoint(m_axisPoints[6], m_axisPoints[7], imageWidth, imageHeight, overlaySize);
            m_markerOverlay.SetMarker(m_markerId, p0, p1, p2, p3, origin, axisX, axisY, axisZ);
        }

        private static Vector2 PixelToOverlayPoint(float x, float y, int imageWidth, int imageHeight, Vector2 overlaySize)
        {
            return new Vector2(
                (x / Mathf.Max(1, imageWidth) - 0.5f) * overlaySize.x,
                (y / Mathf.Max(1, imageHeight) - 0.5f) * overlaySize.y);
        }

        private void UpdateProjectedMarkerVisual()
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

            var half = m_markerSizeMeters * 0.5f;
            var right = m_visualWorldMarker.rotation * Vector3.right * half;
            var up = m_visualWorldMarker.rotation * Vector3.up * half;
            var p0 = m_visualWorldMarker.position - right + up;
            var p1 = m_visualWorldMarker.position + right + up;
            var p2 = m_visualWorldMarker.position + right - up;
            var p3 = m_visualWorldMarker.position - right - up;
            SetWorldLine(m_projectedMarkerBorderLines[0], p0, p1);
            SetWorldLine(m_projectedMarkerBorderLines[1], p1, p2);
            SetWorldLine(m_projectedMarkerBorderLines[2], p2, p3);
            SetWorldLine(m_projectedMarkerBorderLines[3], p3, p0);

            var origin = m_visualWorldMarker.position;
            SetWorldLine(m_projectedMarkerAxisLines[0], origin, origin + m_visualWorldMarker.rotation * Vector3.right * m_axisLengthMeters);
            SetWorldLine(m_projectedMarkerAxisLines[1], origin, origin + m_visualWorldMarker.rotation * Vector3.up * m_axisLengthMeters);
            SetWorldLine(m_projectedMarkerAxisLines[2], origin, origin + m_visualWorldMarker.rotation * Vector3.forward * m_axisLengthMeters);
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
            var go = new GameObject(name);
            var line = go.AddComponent<LineRenderer>();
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

        private void CreateStatusText()
        {
            var centerEye = GameObject.Find("CenterEyeAnchor");
            if (centerEye == null)
            {
                return;
            }

            var go = new GameObject("UMICalibrationStatusText");
            go.transform.SetParent(centerEye.transform, false);
            go.transform.localPosition = m_statusLocalPosition;
            go.transform.localRotation = Quaternion.identity;

            m_statusText = go.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.006f;
            m_statusText.color = Color.green;
            m_statusText.text = BuildIdleStatus();
        }

        private void UpdateIdleStatus()
        {
            if (m_statusText == null || m_captureInProgress || m_clearStatusCoroutine != null)
            {
                return;
            }

            m_statusText.text = BuildIdleStatus();
        }

        private string BuildIdleStatus()
        {
            m_leftController ??= GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController ??= GameObject.Find("RightControllerAnchor")?.transform;
            var status =
                $"Y: save right  B: save left  samples: {m_output.sample_count}\n" +
                "trigger: raw camera\n" +
                $"L {ControllerPoseSummary(m_leftController)}\n" +
                $"R {ControllerPoseSummary(m_rightController)}";
            if (m_hasLeftFirstCapturePose)
            {
                status += $"\nL first {PoseSummary(m_leftFirstCapturePose)}";
            }
            if (m_hasRightFirstCapturePose)
            {
                status += $"\nR first {PoseSummary(m_rightFirstCapturePose)}";
            }
            return status;
        }

        private static string ControllerPoseSummary(Transform controller)
        {
            if (controller == null)
            {
                return "pose: unavailable";
            }

            return PoseSummary(new PoseValue(controller.position, controller.rotation));
        }

        private static string PoseSummary(PoseValue pose)
        {
            return
                $"p({pose.position.x:F3},{pose.position.y:F3},{pose.position.z:F3}) " +
                $"q({pose.rotation.x:F3},{pose.rotation.y:F3},{pose.rotation.z:F3},{pose.rotation.w:F3})";
        }

        private void ShowStatus(string message, float clearAfterSeconds = 0f)
        {
            if (m_statusText == null)
            {
                return;
            }

            m_statusText.text = message;
            if (m_clearStatusCoroutine != null)
            {
                StopCoroutine(m_clearStatusCoroutine);
            }
            if (clearAfterSeconds > 0f)
            {
                m_clearStatusCoroutine = StartCoroutine(ClearStatusAfter(clearAfterSeconds));
            }
        }

        private IEnumerator ClearStatusAfter(float seconds)
        {
            yield return new WaitForSeconds(seconds);
            if (m_statusText != null)
            {
                m_statusText.text = BuildIdleStatus();
            }
            m_clearStatusCoroutine = null;
        }

        private bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.GetTexture() != null &&
                   cameraAccess.CurrentResolution == m_requestedResolution &&
                   cameraAccess.GetColors().IsCreated;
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

        private static float[] CopyFloatArray(float[] source)
        {
            var copy = new float[source.Length];
            Array.Copy(source, copy, source.Length);
            return copy;
        }

        private static void SavePng(string path, Color32[] pixels, int width, int height)
        {
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            texture.SetPixels32(pixels);
            texture.Apply(false);
            File.WriteAllBytes(path, texture.EncodeToPNG());
            Destroy(texture);
        }

        private static SerializableVector2 MarkerCenterPx(float[] corners)
        {
            return new SerializableVector2
            {
                x = (corners[0] + corners[2] + corners[4] + corners[6]) * 0.25f,
                y = (corners[1] + corners[3] + corners[5] + corners[7]) * 0.25f
            };
        }

        private static CameraMatrix CameraMatrixFromIntrinsics(PassthroughCameraAccess cameraAccess, Vector2Int resolution)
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

        private static Quaternion RotationFromRvec(float rx, float ry, float rz)
        {
            var rotationVector = new Vector3(rx, ry, rz);
            var angle = rotationVector.magnitude;
            if (angle < 1e-6f)
            {
                return Quaternion.identity;
            }

            return Quaternion.AngleAxis(angle * Mathf.Rad2Deg, rotationVector / angle);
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

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(rotation.x * rotation.x + rotation.y * rotation.y + rotation.z * rotation.z + rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(rotation.x / length, rotation.y / length, rotation.z / length, rotation.w / length);
        }

        private enum TargetController
        {
            Left,
            Right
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
        }

        [Serializable]
        private class UMICalibrationOutput
        {
            public string session_id;
            public string started_utc;
            public string target_controller;
            public string[] cameras;
            public string dictionary;
            public int marker_id;
            public float marker_size_m;
            public string output_path;
            public int sample_count;
            public CameraCounts per_camera_counts;
            public CalibrationSummaryMetadata summary;
            public List<CalibrationSampleMetadata> samples = new();
            public string[] notes;
        }

        [Serializable]
        private struct CameraCounts
        {
            public int left;
            public int right;
        }

        [Serializable]
        private class CalibrationSummaryMetadata
        {
            public int sample_count;
            public PoseMetadata mean_controller_marker;
            public SerializableVector3 std_position_m;
            public float rms_position_error_m;
            public float max_position_error_m;
            public float rms_rotation_error_deg;
            public float max_rotation_error_deg;

            public static CalibrationSummaryMetadata From(List<CalibrationSampleMetadata> samples)
            {
                var summary = new CalibrationSummaryMetadata { sample_count = samples.Count };
                if (samples.Count == 0)
                {
                    return summary;
                }

                var meanPosition = Vector3.zero;
                var rotations = new List<Quaternion>();
                foreach (var sample in samples)
                {
                    var pose = sample.controller_marker.ToPoseValue();
                    meanPosition += pose.position;
                    rotations.Add(pose.rotation);
                }

                meanPosition /= samples.Count;
                var meanRotation = AverageQuaternions(rotations);
                summary.mean_controller_marker = PoseMetadata.From(new PoseValue(meanPosition, meanRotation));

                var variance = Vector3.zero;
                var squaredPositionError = 0f;
                var maxPositionError = 0f;
                var squaredRotationError = 0f;
                var maxRotationError = 0f;
                foreach (var sample in samples)
                {
                    var pose = sample.controller_marker.ToPoseValue();
                    var delta = pose.position - meanPosition;
                    variance += new Vector3(delta.x * delta.x, delta.y * delta.y, delta.z * delta.z);
                    var positionError = delta.magnitude;
                    squaredPositionError += positionError * positionError;
                    maxPositionError = Mathf.Max(maxPositionError, positionError);
                    var rotationError = Quaternion.Angle(pose.rotation, meanRotation);
                    squaredRotationError += rotationError * rotationError;
                    maxRotationError = Mathf.Max(maxRotationError, rotationError);
                }

                variance /= samples.Count;
                summary.std_position_m = SerializableVector3.From(new Vector3(Mathf.Sqrt(variance.x), Mathf.Sqrt(variance.y), Mathf.Sqrt(variance.z)));
                summary.rms_position_error_m = Mathf.Sqrt(squaredPositionError / samples.Count);
                summary.max_position_error_m = maxPositionError;
                summary.rms_rotation_error_deg = Mathf.Sqrt(squaredRotationError / samples.Count);
                summary.max_rotation_error_deg = maxRotationError;
                return summary;
            }

            private static Quaternion AverageQuaternions(List<Quaternion> rotations)
            {
                var reference = rotations[0];
                var sum = new Vector4(reference.x, reference.y, reference.z, reference.w);
                for (var i = 1; i < rotations.Count; i++)
                {
                    var current = rotations[i];
                    if (Quaternion.Dot(reference, current) < 0f)
                    {
                        current = new Quaternion(-current.x, -current.y, -current.z, -current.w);
                    }
                    sum += new Vector4(current.x, current.y, current.z, current.w);
                }

                var length = Mathf.Sqrt(Vector4.Dot(sum, sum));
                if (length < 1e-6f)
                {
                    return Quaternion.identity;
                }

                return NormalizeQuaternion(new Quaternion(sum.x / length, sum.y / length, sum.z / length, sum.w / length));
            }
        }

        [Serializable]
        private class CalibrationSampleMetadata
        {
            public int capture_index;
            public string capture_id;
            public string camera;
            public string target_controller;
            public int marker_id;
            public SerializableVector2 marker_center_px;
            public string saved_utc;
            public float unity_time;
            public float realtime_since_startup;
            public string camera_timestamp;
            public SerializableVector2Int resolution;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata world_controller;
            public PoseMetadata world_marker;
            public SerializableVector3 world_marker_minus_controller_m;
            public float world_distance_m;
            public PoseMetadata camera_marker;
            public PoseMetadata controller_marker;
            public PoseMetadata marker_controller;
            public float[] corners_px;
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
        private class DebugComparisonPacket
        {
            public string session_id;
            public int capture_index;
            public string camera;
            public string target_controller;
            public string dictionary;
            public int marker_id;
            public float marker_size_m;
            public string image_png;
            public string saved_utc;
            public CameraIntrinsicsMetadata camera_intrinsics;
            public CameraMatrixMetadata camera_matrix;
            public PoseMetadata world_camera;
            public CalibrationSampleMetadata unity_online;
        }

        [Serializable]
        private struct CameraIntrinsicsMetadata
        {
            public SerializableVector2 focal_length;
            public SerializableVector2 principal_point;
            public SerializableVector2Int sensor_resolution;
            public SerializableVector3 lens_offset_position;
            public SerializableQuaternion lens_offset_rotation_xyzw;

            public static CameraIntrinsicsMetadata From(PassthroughCameraAccess cameraAccess)
            {
                var intrinsics = cameraAccess.Intrinsics;
                return new CameraIntrinsicsMetadata
                {
                    focal_length = SerializableVector2.From(intrinsics.FocalLength),
                    principal_point = SerializableVector2.From(intrinsics.PrincipalPoint),
                    sensor_resolution = SerializableVector2Int.From(intrinsics.SensorResolution),
                    lens_offset_position = SerializableVector3.From(intrinsics.LensOffset.position),
                    lens_offset_rotation_xyzw = SerializableQuaternion.From(intrinsics.LensOffset.rotation)
                };
            }
        }

        [Serializable]
        private struct PoseMetadata
        {
            public bool valid;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(PoseValue value) => new()
            {
                valid = true,
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector2
        {
            public float x;
            public float y;

            public static SerializableVector2 From(Vector2 value) => new()
            {
                x = value.x,
                y = value.y
            };
        }

        [Serializable]
        private struct SerializableVector2Int
        {
            public int x;
            public int y;

            public static SerializableVector2Int From(Vector2Int value) => new()
            {
                x = value.x,
                y = value.y
            };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z
            };

            public Vector3 ToVector3() => new(x, y, z);
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value)
            {
                value = NormalizeQuaternion(value);
                return new SerializableQuaternion
                {
                    x = value.x,
                    y = value.y,
                    z = value.z,
                    w = value.w
                };
            }

            public Quaternion ToQuaternion() => NormalizeQuaternion(new Quaternion(x, y, z, w));
        }

        private sealed class MarkerOverlay
        {
            private readonly GameObject m_root;
            private readonly RectTransform[] m_borderLines;
            private readonly RectTransform[] m_axisLines;
            private readonly Text m_idLabel;
            private readonly float m_thickness;

            private MarkerOverlay(GameObject root, RectTransform[] borderLines, RectTransform[] axisLines, Text idLabel, float thickness)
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

                var labelGo = new GameObject("MarkerId");
                labelGo.transform.SetParent(root.transform, false);
                var labelRect = labelGo.AddComponent<RectTransform>();
                labelRect.sizeDelta = new Vector2(120f, 36f);
                var label = labelGo.AddComponent<Text>();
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

            public void SetMarker(int id, Vector2 p0, Vector2 p1, Vector2 p2, Vector2 p3, Vector2 origin, Vector2 axisX, Vector2 axisY, Vector2 axisZ)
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
                var lineGo = new GameObject(name);
                lineGo.transform.SetParent(parent, false);
                var line = lineGo.AddComponent<RectTransform>();
                lineGo.AddComponent<Image>().color = color;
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
}
