// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.IO;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;

namespace PassthroughCameraSamples.ArucoDetectionTest
{
    [MetaCodeSample("PassthroughCameraApiSamples-ArucoDetectionTest")]
    public class ArucoDetectionTestManager : MonoBehaviour
    {
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_targetMarkerId;
        [SerializeField] private float m_markerSizeMeters = 0.04f;
        [SerializeField] private float m_axisLengthMeters = 0.03f;
        [SerializeField] private float m_rightTcpAxisLengthMeters = 0.045f;
        [SerializeField] private float m_robotBaseAxisLengthMeters = 0.12f;
        [SerializeField] private float m_lineWidthMeters = 0.006f;
        [SerializeField] private float m_rightTcpLineWidthMeters = 0.0035f;
        [SerializeField] private float m_detectionIntervalSeconds = 0.05f;
        [SerializeField] private string m_robotBaseToRightTcpRelativePath = "RobotMarkerCalibrationInputs/robot_base_to_robot_marker.json";
        [SerializeField] private bool m_showLeftCameraDebugView = true;
        [SerializeField] private Vector3 m_debugViewLocalPosition = new(-0.46f, -0.28f, 1.1f);
        [SerializeField] private Vector2 m_debugViewSize = new(640f, 480f);
        [SerializeField] private float m_debugViewScale = 0.001f;
        [SerializeField] private float m_debugLineThickness = 4f;

        private readonly float[] m_markerCorners = new float[ArucoNative.CornerFloatsPerMarker];
        private readonly float[] m_axisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
        private readonly float[] m_markerPose = new float[ArucoNative.PoseFloatsPerMarker];
        private readonly LineRenderer[] m_markerBorderLines = new LineRenderer[4];
        private readonly LineRenderer[] m_markerAxisLines = new LineRenderer[3];
        private readonly LineRenderer[] m_rightTcpAxisLines = new LineRenderer[3];
        private readonly LineRenderer[] m_robotBaseAxisLines = new LineRenderer[3];
        private readonly RectTransform[] m_debugBorderLines = new RectTransform[4];
        private readonly RectTransform[] m_debugAxisLines = new RectTransform[3];
        private RawImage m_debugCameraImage;
        private RectTransform m_debugOverlayRoot;
        private Texture2D m_debugCameraTexture;
        private Color32[] m_pixels;
        private PoseValue m_robotBaseToMarker;
        private PoseValue m_currentMarker;
        private PoseValue m_currentRightTcp;
        private PoseValue m_currentRobotBase;
        private bool m_hasRobotBaseToMarker;
        private bool m_hasCurrentMarker;
        private bool m_hasCurrentRobotBase;
        private bool m_isFrozen;
        private float m_nextDetectionTime;

        private void Awake()
        {
            m_cameraAccess = FindOrCreateLeftCamera(m_cameraAccess);
            CreateVisuals();
            CreateLeftCameraDebugView();
        }

        private IEnumerator Start()
        {
            yield return LoadRobotBaseToMarker();
        }

        private void Update()
        {
            HandleFreezeToggleInput();
            if (m_isFrozen)
            {
                return;
            }

            if (Time.unscaledTime < m_nextDetectionTime)
            {
                return;
            }

            m_nextDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_detectionIntervalSeconds);
            DetectAndUpdateVisuals();
        }

        private PassthroughCameraAccess FindOrCreateLeftCamera(PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                ConfigureCamera(configured);
                return configured;
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == PassthroughCameraAccess.CameraPositionType.Left)
                {
                    ConfigureCamera(cameraAccess);
                    return cameraAccess;
                }
            }

            var go = new GameObject("LeftPassthroughCameraAccess");
            var created = go.AddComponent<PassthroughCameraAccess>();
            ConfigureCamera(created);
            return created;
        }

        private void ConfigureCamera(PassthroughCameraAccess cameraAccess)
        {
            if (cameraAccess.IsPlaying)
            {
                return;
            }

            cameraAccess.enabled = false;
            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
            cameraAccess.enabled = true;
        }

        private void DetectAndUpdateVisuals()
        {
            if (!IsCameraReady(m_cameraAccess))
            {
                m_hasCurrentMarker = false;
                m_hasCurrentRobotBase = false;
                SetVisualsVisible(false);
                SetDebugDetectionVisible(false);
                return;
            }

            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var colors = m_cameraAccess.GetColors();
            if (!colors.IsCreated || colors.Length < pixelCount)
            {
                m_hasCurrentMarker = false;
                m_hasCurrentRobotBase = false;
                SetVisualsVisible(false);
                SetDebugDetectionVisible(false);
                return;
            }

            CopyPixels(colors, pixelCount, ref m_pixels);
            UpdateDebugCameraImage(resolution, m_pixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(m_cameraAccess, resolution);
            var detected = ArucoNative.TryDetectMarkerPose(
                m_pixels,
                resolution.x,
                resolution.y,
                m_arucoDictionary,
                m_targetMarkerId,
                m_markerSizeMeters,
                cameraMatrix.fx,
                cameraMatrix.fy,
                cameraMatrix.cx,
                cameraMatrix.cy,
                m_axisLengthMeters,
                m_markerCorners,
                m_axisPoints,
                m_markerPose);

            if (!detected)
            {
                m_hasCurrentMarker = false;
                m_hasCurrentRobotBase = false;
                SetVisualsVisible(false);
                SetDebugDetectionVisible(false);
                return;
            }

            m_hasCurrentMarker = true;
            UpdateDebugDetectionOverlay(resolution);
            var cameraPose = m_cameraAccess.GetCameraPose();
            var cameraMarkerPosition = new Vector3(m_markerPose[3], m_markerPose[4], m_markerPose[5]);
            var cameraMarkerRotation = RotationFromRvec(m_markerPose[0], m_markerPose[1], m_markerPose[2]);
            var vrMarker = Compose(
                new PoseValue(cameraPose.position, cameraPose.rotation),
                new PoseValue(cameraMarkerPosition, cameraMarkerRotation));
            m_currentMarker = vrMarker;
            m_currentRightTcp = Compose(vrMarker, Inverse(RightTcpToDetectedMarkerPose()));
            DrawMarker(vrMarker);
            DrawRightTcp(m_currentRightTcp);

            if (m_hasRobotBaseToMarker)
            {
                m_currentRobotBase = Compose(vrMarker, Inverse(m_robotBaseToMarker));
                m_hasCurrentRobotBase = true;
                DrawRobotBase(m_currentRobotBase);
            }
            else
            {
                m_hasCurrentRobotBase = false;
                SetAxisLinesVisible(m_robotBaseAxisLines, false);
            }
        }

        private void HandleFreezeToggleInput()
        {
            if (!OVRInput.GetDown(OVRInput.RawButton.B))
            {
                return;
            }

            if (m_isFrozen)
            {
                m_isFrozen = false;
                m_nextDetectionTime = 0f;
                Debug.Log("ArucoDetectionTest resumed live detection.");
                return;
            }

            if (!m_hasCurrentMarker)
            {
                Debug.Log("ArucoDetectionTest freeze ignored: no current marker detection.");
                return;
            }

            if (!m_hasCurrentRobotBase)
            {
                Debug.Log("ArucoDetectionTest freeze ignored: current robot base pose is not available.");
                return;
            }

            DrawMarker(m_currentMarker);
            DrawRightTcp(m_currentRightTcp);
            DrawRobotBase(m_currentRobotBase);
            m_isFrozen = true;
            Debug.Log("ArucoDetectionTest frozen with B. Press B again to resume live detection.");
        }

        private static void CopyPixels(NativeArray<Color32> source, int pixelCount, ref Color32[] destination)
        {
            if (destination == null || destination.Length != pixelCount)
            {
                destination = new Color32[pixelCount];
            }

            for (var i = 0; i < pixelCount; i++)
            {
                destination[i] = source[i];
            }
        }

        private static bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.IsPlaying &&
                   cameraAccess.GetTexture() != null &&
                   cameraAccess.CurrentResolution.x > 0 &&
                   cameraAccess.CurrentResolution.y > 0 &&
                   cameraAccess.GetColors().IsCreated;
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
            var cropX = (sensorWidth * cropScale - width) * 0.5f;
            var cropY = (sensorHeight * cropScale - height) * 0.5f;
            return new CameraMatrix(
                intrinsics.FocalLength.x * cropScale,
                intrinsics.FocalLength.y * cropScale,
                intrinsics.PrincipalPoint.x * cropScale - cropX,
                intrinsics.PrincipalPoint.y * cropScale - cropY);
        }

        private IEnumerator LoadRobotBaseToMarker()
        {
            m_hasRobotBaseToMarker = false;
            var path = CombineStreamingPath(Application.streamingAssetsPath, m_robotBaseToRightTcpRelativePath);
            string json = null;
            if (IsWebPath(path))
            {
                using (var request = UnityWebRequest.Get(path))
                {
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.Success)
                    {
                        json = request.downloadHandler.text;
                    }
                    else
                    {
                        Debug.LogWarning($"ArucoDetectionTest failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                json = File.ReadAllText(path);
            }

            if (string.IsNullOrEmpty(json))
            {
                Debug.LogWarning($"ArucoDetectionTest missing RobotBase_to_RightTCP input: {path}");
                yield break;
            }

            try
            {
                var metadata = JsonUtility.FromJson<PoseFileMetadata>(json);
                var robotBaseToRightTcp = metadata.ToPoseValue();
                m_robotBaseToMarker = Compose(robotBaseToRightTcp, RightTcpToDetectedMarkerPose());
                m_hasRobotBaseToMarker = true;
                Debug.Log($"ArucoDetectionTest loaded RobotBase_to_RightTCP from {path}.");
            }
            catch (Exception e)
            {
                Debug.LogWarning($"ArucoDetectionTest failed to load RobotBase_to_RightTCP from {path}: {e}");
            }
        }

        private void CreateVisuals()
        {
            for (var i = 0; i < m_markerBorderLines.Length; i++)
            {
                m_markerBorderLines[i] = CreateLineRenderer($"ArucoDetectionTestMarkerBorder{i}", CreateMaterial(Color.yellow), m_lineWidthMeters);
            }

            m_markerAxisLines[0] = CreateLineRenderer("ArucoDetectionTestMarkerX", CreateMaterial(Color.red), m_lineWidthMeters);
            m_markerAxisLines[1] = CreateLineRenderer("ArucoDetectionTestMarkerY", CreateMaterial(Color.green), m_lineWidthMeters);
            m_markerAxisLines[2] = CreateLineRenderer("ArucoDetectionTestMarkerZ", CreateMaterial(Color.blue), m_lineWidthMeters);

            m_rightTcpAxisLines[0] = CreateLineRenderer("ArucoDetectionTestRightTcpX", CreateMaterial(new Color(1f, 0.72f, 0.72f, 0.75f)), m_rightTcpLineWidthMeters);
            m_rightTcpAxisLines[1] = CreateLineRenderer("ArucoDetectionTestRightTcpY", CreateMaterial(new Color(0.72f, 1f, 0.72f, 0.75f)), m_rightTcpLineWidthMeters);
            m_rightTcpAxisLines[2] = CreateLineRenderer("ArucoDetectionTestRightTcpZ", CreateMaterial(new Color(0.72f, 0.82f, 1f, 0.75f)), m_rightTcpLineWidthMeters);

            m_robotBaseAxisLines[0] = CreateLineRenderer("ArucoDetectionTestRobotBaseX", CreateMaterial(new Color(1f, 0.45f, 0.45f)), m_lineWidthMeters * 1.4f);
            m_robotBaseAxisLines[1] = CreateLineRenderer("ArucoDetectionTestRobotBaseY", CreateMaterial(new Color(0.35f, 1f, 0.35f)), m_lineWidthMeters * 1.4f);
            m_robotBaseAxisLines[2] = CreateLineRenderer("ArucoDetectionTestRobotBaseZ", CreateMaterial(new Color(0.35f, 0.65f, 1f)), m_lineWidthMeters * 1.4f);

            SetVisualsVisible(false);
        }

        private void CreateLeftCameraDebugView()
        {
            if (!m_showLeftCameraDebugView)
            {
                return;
            }

            var centerEye = GameObject.Find("CenterEyeAnchor");
            var canvasGo = new GameObject("ArucoDetectionTestLeftCameraDebugView");
            if (centerEye != null)
            {
                canvasGo.transform.SetParent(centerEye.transform, false);
            }

            canvasGo.transform.localPosition = m_debugViewLocalPosition;
            canvasGo.transform.localRotation = Quaternion.identity;
            canvasGo.transform.localScale = Vector3.one * m_debugViewScale;

            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvasGo.AddComponent<CanvasScaler>();
            canvasGo.AddComponent<GraphicRaycaster>();

            var canvasRect = canvasGo.GetComponent<RectTransform>();
            canvasRect.sizeDelta = m_debugViewSize;

            var imageGo = new GameObject("LeftCameraImage");
            imageGo.transform.SetParent(canvasGo.transform, false);
            var imageRect = imageGo.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_debugCameraImage = imageGo.AddComponent<RawImage>();
            m_debugCameraImage.color = Color.white;

            var overlayGo = new GameObject("LeftCameraDetectionOverlay");
            overlayGo.transform.SetParent(imageGo.transform, false);
            m_debugOverlayRoot = overlayGo.AddComponent<RectTransform>();
            m_debugOverlayRoot.anchorMin = Vector2.zero;
            m_debugOverlayRoot.anchorMax = Vector2.one;
            m_debugOverlayRoot.offsetMin = Vector2.zero;
            m_debugOverlayRoot.offsetMax = Vector2.zero;

            for (var i = 0; i < m_debugBorderLines.Length; i++)
            {
                m_debugBorderLines[i] = CreateDebugLine($"MarkerBorder{i}", Color.yellow, m_debugLineThickness);
            }

            m_debugAxisLines[0] = CreateDebugLine("MarkerAxisX", Color.red, m_debugLineThickness);
            m_debugAxisLines[1] = CreateDebugLine("MarkerAxisY", Color.green, m_debugLineThickness);
            m_debugAxisLines[2] = CreateDebugLine("MarkerAxisZ", Color.blue, m_debugLineThickness);
            SetDebugDetectionVisible(false);
        }

        private void UpdateDebugCameraImage(Vector2Int resolution, Color32[] pixels)
        {
            if (!m_showLeftCameraDebugView || m_debugCameraImage == null || pixels == null)
            {
                return;
            }

            if (m_debugCameraTexture == null ||
                m_debugCameraTexture.width != resolution.x ||
                m_debugCameraTexture.height != resolution.y)
            {
                m_debugCameraTexture = new Texture2D(resolution.x, resolution.y, TextureFormat.RGBA32, false);
                m_debugCameraImage.texture = m_debugCameraTexture;
                SetDebugViewAspect(resolution.x, resolution.y);
            }

            m_debugCameraTexture.SetPixels32(pixels);
            m_debugCameraTexture.Apply(false);
        }

        private void SetDebugViewAspect(int width, int height)
        {
            if (m_debugOverlayRoot == null || width <= 0 || height <= 0)
            {
                return;
            }

            var rect = m_debugOverlayRoot.GetComponentInParent<Canvas>().GetComponent<RectTransform>();
            rect.sizeDelta = new Vector2(m_debugViewSize.y * ((float)width / height), m_debugViewSize.y);
        }

        private void UpdateDebugDetectionOverlay(Vector2Int resolution)
        {
            if (!m_showLeftCameraDebugView || m_debugOverlayRoot == null)
            {
                return;
            }

            var overlaySize = m_debugOverlayRoot.rect.size;
            var p0 = PixelToDebugPoint(m_markerCorners[0], m_markerCorners[1], resolution.x, resolution.y, overlaySize);
            var p1 = PixelToDebugPoint(m_markerCorners[2], m_markerCorners[3], resolution.x, resolution.y, overlaySize);
            var p2 = PixelToDebugPoint(m_markerCorners[4], m_markerCorners[5], resolution.x, resolution.y, overlaySize);
            var p3 = PixelToDebugPoint(m_markerCorners[6], m_markerCorners[7], resolution.x, resolution.y, overlaySize);
            var origin = PixelToDebugPoint(m_axisPoints[0], m_axisPoints[1], resolution.x, resolution.y, overlaySize);
            var axisX = PixelToDebugPoint(m_axisPoints[2], m_axisPoints[3], resolution.x, resolution.y, overlaySize);
            var axisY = PixelToDebugPoint(m_axisPoints[4], m_axisPoints[5], resolution.x, resolution.y, overlaySize);
            var axisZ = PixelToDebugPoint(m_axisPoints[6], m_axisPoints[7], resolution.x, resolution.y, overlaySize);

            SetDebugLine(m_debugBorderLines[0], p0, p1);
            SetDebugLine(m_debugBorderLines[1], p1, p2);
            SetDebugLine(m_debugBorderLines[2], p2, p3);
            SetDebugLine(m_debugBorderLines[3], p3, p0);
            SetDebugLine(m_debugAxisLines[0], origin, axisX);
            SetDebugLine(m_debugAxisLines[1], origin, axisY);
            SetDebugLine(m_debugAxisLines[2], origin, axisZ);
        }

        private Vector2 PixelToDebugPoint(float x, float y, int imageWidth, int imageHeight, Vector2 overlaySize)
        {
            return new Vector2(
                ((x / Mathf.Max(1, imageWidth)) - 0.5f) * overlaySize.x,
                ((y / Mathf.Max(1, imageHeight)) - 0.5f) * overlaySize.y);
        }

        private RectTransform CreateDebugLine(string name, Color color, float thickness)
        {
            var go = new GameObject(name);
            go.transform.SetParent(m_debugOverlayRoot, false);
            var rect = go.AddComponent<RectTransform>();
            rect.anchorMin = new Vector2(0.5f, 0.5f);
            rect.anchorMax = new Vector2(0.5f, 0.5f);
            rect.pivot = new Vector2(0f, 0.5f);
            var image = go.AddComponent<Image>();
            image.color = color;
            rect.sizeDelta = new Vector2(0f, thickness);
            return rect;
        }

        private static void SetDebugLine(RectTransform line, Vector2 start, Vector2 end)
        {
            if (line == null)
            {
                return;
            }

            var delta = end - start;
            line.gameObject.SetActive(true);
            line.anchoredPosition = start;
            line.localRotation = Quaternion.Euler(0f, 0f, Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg);
            line.sizeDelta = new Vector2(delta.magnitude, line.sizeDelta.y);
        }

        private void SetDebugDetectionVisible(bool visible)
        {
            SetDebugLinesVisible(m_debugBorderLines, visible);
            SetDebugLinesVisible(m_debugAxisLines, visible);
        }

        private static void SetDebugLinesVisible(RectTransform[] lines, bool visible)
        {
            foreach (var line in lines)
            {
                if (line != null)
                {
                    line.gameObject.SetActive(visible);
                }
            }
        }

        private void DrawMarker(PoseValue marker)
        {
            var half = m_markerSizeMeters * 0.5f;
            var p0 = marker.position + marker.rotation * new Vector3(-half, half, 0f);
            var p1 = marker.position + marker.rotation * new Vector3(half, half, 0f);
            var p2 = marker.position + marker.rotation * new Vector3(half, -half, 0f);
            var p3 = marker.position + marker.rotation * new Vector3(-half, -half, 0f);

            SetWorldLine(m_markerBorderLines[0], p0, p1);
            SetWorldLine(m_markerBorderLines[1], p1, p2);
            SetWorldLine(m_markerBorderLines[2], p2, p3);
            SetWorldLine(m_markerBorderLines[3], p3, p0);
            SetPoseAxes(m_markerAxisLines, marker, m_axisLengthMeters);
        }

        private void DrawRightTcp(PoseValue rightTcp)
        {
            SetPoseAxes(m_rightTcpAxisLines, rightTcp, m_rightTcpAxisLengthMeters);
        }

        private void DrawRobotBase(PoseValue robotBase)
        {
            SetPoseAxes(m_robotBaseAxisLines, robotBase, m_robotBaseAxisLengthMeters);
        }

        private static void SetPoseAxes(LineRenderer[] axes, PoseValue pose, float length)
        {
            SetWorldLine(axes[0], pose.position, pose.position + pose.rotation * Vector3.right * length);
            SetWorldLine(axes[1], pose.position, pose.position + pose.rotation * Vector3.up * length);
            SetWorldLine(axes[2], pose.position, pose.position + pose.rotation * Vector3.forward * length);
        }

        private static void SetWorldLine(LineRenderer line, Vector3 start, Vector3 end)
        {
            line.enabled = true;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private void SetVisualsVisible(bool visible)
        {
            SetAxisLinesVisible(m_markerBorderLines, visible);
            SetAxisLinesVisible(m_markerAxisLines, visible);
            SetAxisLinesVisible(m_rightTcpAxisLines, visible);
            SetAxisLinesVisible(m_robotBaseAxisLines, visible && m_hasRobotBaseToMarker);
        }

        private static void SetAxisLinesVisible(LineRenderer[] lines, bool visible)
        {
            foreach (var line in lines)
            {
                if (line != null)
                {
                    line.enabled = visible;
                }
            }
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

        private static Material CreateMaterial(Color color)
        {
            var shader = Shader.Find("Sprites/Default");
            var material = new Material(shader);
            material.color = color;
            return material;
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

        private static PoseValue RightTcpToDetectedMarkerPose()
        {
            return new PoseValue(Vector3.zero, Quaternion.AngleAxis(-90f, Vector3.up));
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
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

        private readonly struct PoseValue
        {
            public readonly Vector3 position;
            public readonly Quaternion rotation;

            public PoseValue(Vector3 position, Quaternion rotation)
            {
                this.position = position;
                this.rotation = rotation;
            }
        }

        [Serializable]
        private class PoseFileMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public Vector3 ToVector3() => new(x, y, z);
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public Quaternion ToQuaternion() => new(x, y, z, w);
        }
    }
}
