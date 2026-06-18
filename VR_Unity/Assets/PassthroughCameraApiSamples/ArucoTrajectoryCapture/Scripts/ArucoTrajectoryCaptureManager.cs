// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Reflection;
using System.Threading;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.ArucoTrajectoryCapture
{
    public enum ArucoTrajectoryTargetMode
    {
        Left,
        Right,
        Both
    }

    [MetaCodeSample("PassthroughCameraApiSamples-ArucoTrajectoryCapture")]
    public class ArucoTrajectoryCaptureManager : MonoBehaviour
    {
        private enum HoverAction
        {
            None,
            CaptureReference,
            ToggleRecording
        }

        private static bool s_hasPendingTargetMode;
        private static ArucoTrajectoryTargetMode s_pendingTargetMode;
        private static readonly FieldInfo s_cameraTimestampNsMonotonicField = typeof(PassthroughCameraAccess).GetField(
            "_timestampNsMonotonic",
            BindingFlags.Instance | BindingFlags.NonPublic);

        [SerializeField] private PassthroughCameraAccess m_leftCameraAccess;
        [SerializeField] private PassthroughCameraAccess m_rightCameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 60;
        [SerializeField] private string m_captureDirectoryName = "ArucoTrajectoryCaptures";
        [SerializeField] private string m_umiCalibrationDirectoryName = "UMICalibrationCaptures";
        [SerializeField] private ArucoTrajectoryTargetMode m_targetMode = ArucoTrajectoryTargetMode.Right;
        [SerializeField] private bool m_captureBothReferenceCameras = true;
        [SerializeField] private PassthroughCameraAccess.CameraPositionType m_referenceCamera = PassthroughCameraAccess.CameraPositionType.Left;
        [SerializeField] private PassthroughCameraAccess.CameraPositionType m_visualizedHeadCamera = PassthroughCameraAccess.CameraPositionType.Left;
        [SerializeField] private float m_sampleRateHz = 60f;
        [SerializeField] private bool m_flushDuringRecording;
        [SerializeField] private float m_flushIntervalSeconds = 1f;
        [SerializeField] private float m_statusUpdateIntervalSeconds = 0.25f;
        [SerializeField] private float m_markerSizeMeters = 0.012f;
        [SerializeField] private int m_maxVisibleMarkers = 3000;
        [SerializeField] private float m_hoverActivationSeconds = 2f;
        [SerializeField] private float m_recordingStartDelaySeconds = 3f;
        [SerializeField] private float m_trimTailSeconds = 3f;
        [SerializeField] private float m_rayMaxDistance = 5f;
        [SerializeField] private Vector3 m_controlPanelLocalPosition = new(0f, 0.12f, 1.2f);
        [SerializeField] private bool m_detectArucoMarkers = true;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_maxDetectedArucoMarkers = 32;

        private Transform m_head;
        private Transform m_trackingSpace;
        private Transform m_leftController;
        private Transform m_rightController;
        private TextMesh m_statusText;
        private TextMesh m_recordButtonText;
        private Material m_targetMarkerMaterial;
        private Material m_cameraMarkerMaterial;
        private Material m_referenceMarkerMaterial;
        private Material m_axisXMaterial;
        private Material m_axisYMaterial;
        private Material m_axisZMaterial;
        private Material m_buttonMaterial;
        private Material m_buttonHoverMaterial;
        private Material m_buttonActiveMaterial;
        private Renderer m_captureButtonRenderer;
        private Renderer m_recordButtonRenderer;
        private LineRenderer m_leftTargetLine;
        private LineRenderer m_rightTargetLine;
        private LineRenderer m_cameraLine;
        private LineRenderer m_leftRayLine;
        private LineRenderer m_rightRayLine;
        private readonly List<Vector3> m_leftTargetLinePoints = new();
        private readonly List<Vector3> m_rightTargetLinePoints = new();
        private readonly List<Vector3> m_cameraLinePoints = new();
        private readonly Dictionary<Collider, HoverAction> m_hoverActions = new();
        private readonly Queue<GameObject> m_visibleMarkers = new();
        private readonly List<GameObject> m_currentRecordingVisuals = new();
        private readonly object m_pngWriteLock = new();
        private readonly Queue<PngWriteJob> m_pngWriteQueue = new();
        private readonly HashSet<string> m_cancelledPngWritePaths = new();
        private SessionMetadata m_sessionMetadata;
        private string m_sessionId;
        private string m_sessionDir;
        private string m_currentRecordingDir;
        private string m_currentRecordingImageDir;
        private int m_nextReferenceIndex;
        private int m_nextSampleIndex;
        private int m_nextRecordingIndex;
        private int m_currentRecordingIndex = -1;
        private int m_currentRecordingStartTrajectoryIndex;
        private float m_currentRecordingStartRealtime;
        private string m_currentRecordingStartUtc;
        private DateTime m_currentRecordingStartLeftCameraTimestamp;
        private DateTime m_currentRecordingStartRightCameraTimestamp;
        private bool m_hasCurrentRecordingStartLeftCameraTimestamp;
        private bool m_hasCurrentRecordingStartRightCameraTimestamp;
        private float m_nextSampleTime;
        private float m_nextFlushTime;
        private float m_nextStatusUpdateTime;
        private bool m_recording;
        private bool m_sessionEnding;
        private bool m_referenceCaptureInProgress;
        private HoverAction m_hoverAction;
        private HoverAction m_blockedHoverAction;
        private float m_hoverStartedAt;
        private Coroutine m_clearStatusCoroutine;
        private Coroutine m_recordingStartCoroutine;
        private Coroutine m_returnToStartCoroutine;
        private Thread m_pngWriterThread;
        private bool m_pngWriterRunning;
        private int m_pendingPngWriteCount;
        private bool m_hasLeftControllerToTcp;
        private bool m_hasRightControllerToTcp;
        private PoseValue m_leftControllerToTcp = PoseValue.Identity;
        private PoseValue m_rightControllerToTcp = PoseValue.Identity;
        private string m_leftControllerToTcpPath;
        private string m_rightControllerToTcpPath;

        public static void SetNextTargetMode(ArucoTrajectoryTargetMode targetMode)
        {
            s_pendingTargetMode = targetMode;
            s_hasPendingTargetMode = true;
        }

        private void OnEnable() => OVRManager.display.RecenteredPose += OnRecenteredPose;

        private void OnDisable() => OVRManager.display.RecenteredPose -= OnRecenteredPose;

        private void OnDestroy() => StopPngWriter();

        private void OnApplicationQuit() => StopPngWriter();

        private void Awake()
        {
            StartPngWriter();
            m_head = FindTransform("CenterEyeAnchor");
            m_trackingSpace = FindTransform("TrackingSpace");
            m_leftController = FindTransform("LeftControllerAnchor");
            m_rightController = FindTransform("RightControllerAnchor");
            m_leftCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Left, m_leftCameraAccess);
            m_rightCameraAccess = FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType.Right, m_rightCameraAccess);
            if (s_hasPendingTargetMode)
            {
                m_targetMode = s_pendingTargetMode;
                s_hasPendingTargetMode = false;
            }

            m_sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            m_sessionDir = Path.Combine(Application.persistentDataPath, m_captureDirectoryName, m_sessionId);
            Directory.CreateDirectory(m_sessionDir);
            LoadUmiControllerTcpCalibrations();
            m_sessionMetadata = new SessionMetadata
            {
                session_id = m_sessionId,
                started_utc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture),
                target_controller = TargetModeLabel(m_targetMode),
                control_controller = "ray_hover",
                sample_rate_hz = m_sampleRateHz,
                tcp_pose_source = "UMICalibration mean_controller_marker",
                left_controller_tcp_calibration_json = m_leftControllerToTcpPath,
                right_controller_tcp_calibration_json = m_rightControllerToTcpPath,
                left_controller_tcp_calibration_loaded = m_hasLeftControllerToTcp,
                right_controller_tcp_calibration_loaded = m_hasRightControllerToTcp,
                references = new List<ReferenceImageMetadata>(),
                recordings = new List<RecordingSegmentMetadata>(),
                trajectory = new List<TrajectorySampleMetadata>()
            };

            CreateStatusText();
            CreateTrajectoryVisuals();
            CreateHoverControls();
            WriteSessionFile();
            Debug.Log($"Aruco trajectory capture will be saved to: {m_sessionDir}");
        }

        private void LoadUmiControllerTcpCalibrations()
        {
            m_hasLeftControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "left_controller",
                out m_leftControllerToTcp,
                out m_leftControllerToTcpPath);
            m_hasRightControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "right_controller",
                out m_rightControllerToTcp,
                out m_rightControllerToTcpPath);

            Debug.Log(
                $"ArucoTrajectoryCapture UMI TCP calibration: " +
                $"left={(m_hasLeftControllerToTcp ? m_leftControllerToTcpPath : "missing")}, " +
                $"right={(m_hasRightControllerToTcp ? m_rightControllerToTcpPath : "missing")}");
        }

        private bool TryLoadUmiControllerTcpCalibration(string controllerName, out PoseValue controllerToTcp, out string path)
        {
            controllerToTcp = PoseValue.Identity;
            path = "";
            var fileName = $"controller_marker_calibration_{controllerName}.json";
            string bestPath = null;
            var bestWriteTime = DateTime.MinValue;
            foreach (var root in UmiCalibrationRoots())
            {
                if (!Directory.Exists(root))
                {
                    continue;
                }

                foreach (var candidate in Directory.GetFiles(root, fileName, SearchOption.AllDirectories))
                {
                    var writeTime = File.GetLastWriteTimeUtc(candidate);
                    if (bestPath != null && writeTime <= bestWriteTime)
                    {
                        continue;
                    }

                    bestPath = candidate;
                    bestWriteTime = writeTime;
                }
            }

            if (string.IsNullOrEmpty(bestPath))
            {
                return false;
            }

            try
            {
                var calibration = JsonUtility.FromJson<UmiControllerMarkerCalibrationFile>(File.ReadAllText(bestPath));
                if (!string.IsNullOrEmpty(calibration?.target_controller) && calibration.target_controller != controllerName)
                {
                    Debug.LogWarning(
                        $"UMI calibration target mismatch: expected {controllerName}, " +
                        $"file says {calibration.target_controller}: {bestPath}");
                    return false;
                }

                if (calibration?.summary?.mean_controller_marker == null || !calibration.summary.mean_controller_marker.valid)
                {
                    Debug.LogWarning($"UMI calibration has no valid mean_controller_marker: {bestPath}");
                    return false;
                }

                controllerToTcp = calibration.summary.mean_controller_marker.ToPoseValue();
                path = bestPath;
                return true;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Failed to load UMI calibration from {bestPath}: {e}");
                return false;
            }
        }

        private IEnumerable<string> UmiCalibrationRoots()
        {
            yield return Path.Combine(Application.persistentDataPath, m_umiCalibrationDirectoryName);
            yield return Path.Combine(Application.dataPath, "..", "ArucoCalibrationCaptures", m_umiCalibrationDirectoryName);
        }

        private void Update()
        {
            if (m_sessionEnding)
            {
                return;
            }

            UpdateRayVisuals();
            HandleHoverControls();

            var recording = m_recording;
            if (recording && Time.unscaledTime >= m_nextSampleTime)
            {
                var interval = 1f / Mathf.Max(1f, m_sampleRateHz);
                m_nextSampleTime = Time.unscaledTime + interval;
                AppendTrajectorySample();
            }

            if (recording && m_flushDuringRecording && Time.unscaledTime >= m_nextFlushTime)
            {
                m_nextFlushTime = Time.unscaledTime + Mathf.Max(0.2f, m_flushIntervalSeconds);
                WriteSessionFile();
                WriteCurrentRecordingFile();
            }

            if (recording && m_hoverAction == HoverAction.None && Time.unscaledTime >= m_nextStatusUpdateTime)
            {
                m_nextStatusUpdateTime = Time.unscaledTime + Mathf.Max(0.05f, m_statusUpdateIntervalSeconds);
                ShowStatus(BuildStatusText(), 0f);
            }
        }

        private static Transform FindTransform(string objectName)
        {
            var go = GameObject.Find(objectName);
            return go == null ? null : go.transform;
        }

        private void OnRecenteredPose()
        {
            if (m_sessionEnding)
            {
                return;
            }

            m_sessionEnding = true;
            m_recording = false;
            if (m_recordingStartCoroutine != null)
            {
                StopCoroutine(m_recordingStartCoroutine);
                m_recordingStartCoroutine = null;
            }

            WriteSessionFile();
            ShowStatus("Recenter detected\nEnding session", 0f);
            Debug.Log("ArucoTrajectoryCapture recenter detected. Ending session and returning to StartScene.");
            if (m_returnToStartCoroutine == null)
            {
                m_returnToStartCoroutine = StartCoroutine(ReturnToStartSceneAfterDelay(2f));
            }
        }

        private IEnumerator ReturnToStartSceneAfterDelay(float seconds)
        {
            yield return new WaitForSeconds(seconds);
            SceneManager.LoadScene(0);
        }

        private PassthroughCameraAccess FindOrCreateCameraAccess(PassthroughCameraAccess.CameraPositionType position, PassthroughCameraAccess configured)
        {
            if (configured != null)
            {
                return ConfigureCameraAccess(configured, position);
            }

            foreach (var cameraAccess in FindObjectsByType<PassthroughCameraAccess>(FindObjectsSortMode.None))
            {
                if (cameraAccess.CameraPosition == position)
                {
                    return ConfigureCameraAccess(cameraAccess, position);
                }
            }

            var go = new GameObject($"ArucoTrajectory{position}CameraAccess");
            go.SetActive(false);
            var created = go.AddComponent<PassthroughCameraAccess>();
            ConfigureCameraAccess(created, position);
            go.SetActive(true);
            return created;
        }

        private PassthroughCameraAccess ConfigureCameraAccess(PassthroughCameraAccess cameraAccess, PassthroughCameraAccess.CameraPositionType position)
        {
            var wasEnabled = cameraAccess.enabled;
            if (wasEnabled)
            {
                cameraAccess.enabled = false;
            }

            cameraAccess.CameraPosition = position;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
            cameraAccess.enabled = true;
            return cameraAccess;
        }

        private IEnumerator CaptureReferenceImages()
        {
            m_referenceCaptureInProgress = true;
            ShowStatus("Saving\nreference...", 0f);

            var cameras = m_captureBothReferenceCameras
                ? new[] { m_leftCameraAccess, m_rightCameraAccess }
                : new[] { CameraAccessFor(m_referenceCamera) };

            foreach (var cameraAccess in cameras)
            {
                while (!IsCameraReady(cameraAccess))
                {
                    yield return null;
                }
            }

            var referenceIndex = m_nextReferenceIndex++;
            var referenceUnityTime = Time.time;
            var referenceRealtime = Time.realtimeSinceStartup;
            var referenceUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            foreach (var cameraAccess in cameras)
            {
                var reference = CaptureReferenceCamera(cameraAccess, referenceIndex, referenceUnityTime, referenceRealtime, referenceUtc);
                m_sessionMetadata.references.Add(reference);
                CreateWorldMarker(reference.world_camera.position.ToVector3(), m_referenceMarkerMaterial, m_markerSizeMeters * 1.35f, "reference_camera");
            }

            WriteSessionFile();
            ShowStatus($"Saved\nreference {referenceIndex:D3}", 2f);
            m_referenceCaptureInProgress = false;
        }

        private ReferenceImageMetadata CaptureReferenceCamera(
            PassthroughCameraAccess cameraAccess,
            int referenceIndex,
            float sampleUnityTime,
            float sampleRealtime,
            string sampleUtc)
        {
            var label = CameraLabel(cameraAccess.CameraPosition);
            var fileName = $"reference_{referenceIndex:D3}_{label}.png";
            var resolution = cameraAccess.CurrentResolution;
            var pixels = CopyPixels(cameraAccess.GetColors(), resolution.x * resolution.y);
            SavePng(Path.Combine(m_sessionDir, fileName), pixels, resolution.x, resolution.y);

            var pose = cameraAccess.GetCameraPose();
            var intrinsics = cameraAccess.Intrinsics;
            return new ReferenceImageMetadata
            {
                reference_index = referenceIndex,
                camera = label,
                image_png = fileName,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                saved_utc = sampleUtc,
                camera_timestamp = cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                world_camera = PoseMetadata.Valid(pose.position, pose.rotation, sampleUnityTime, sampleRealtime, sampleUtc),
                intrinsics = new CameraIntrinsicsMetadata
                {
                    resolution = SerializableVector2Int.From(cameraAccess.CurrentResolution),
                    focal_length = SerializableVector2.From(intrinsics.FocalLength),
                    principal_point = SerializableVector2.From(intrinsics.PrincipalPoint),
                    sensor_resolution = SerializableVector2Int.From(intrinsics.SensorResolution),
                    lens_offset_position = SerializableVector3.From(intrinsics.LensOffset.position),
                    lens_offset_rotation_xyzw = SerializableQuaternion.From(intrinsics.LensOffset.rotation)
                }
            };
        }

        private void AppendTrajectorySample()
        {
            var sampleUnityTime = Time.time;
            var sampleRealtime = Time.realtimeSinceStartup;
            var sampleUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            var recordingTime = sampleRealtime - m_currentRecordingStartRealtime;
            var leftCamera = ReadCameraPose(
                m_leftCameraAccess,
                sampleUnityTime,
                sampleRealtime,
                sampleUtc,
                recordingTime,
                m_currentRecordingStartLeftCameraTimestamp,
                m_hasCurrentRecordingStartLeftCameraTimestamp);
            var rightCamera = ReadCameraPose(
                m_rightCameraAccess,
                sampleUnityTime,
                sampleRealtime,
                sampleUtc,
                recordingTime,
                m_currentRecordingStartRightCameraTimestamp,
                m_hasCurrentRecordingStartRightCameraTimestamp);
            var timestampCameraAccess = CameraAccessFor(m_visualizedHeadCamera);
            var hasControllerPoseQueryTime = TryGetCameraTimestampSecondsMonotonic(timestampCameraAccess, out var controllerPoseQueryTime);
            var sampleIndex = m_nextSampleIndex++;
            var cameraImage = SaveRecordingCameraImage(timestampCameraAccess, sampleIndex, sampleUnityTime, sampleRealtime, sampleUtc, recordingTime);
            var leftController = ReadControllerPose(
                OVRPlugin.Node.ControllerLeft,
                "ControllerLeft",
                m_leftController,
                sampleUnityTime,
                sampleRealtime,
                sampleUtc,
                recordingTime,
                controllerPoseQueryTime,
                hasControllerPoseQueryTime);
            var rightController = ReadControllerPose(
                OVRPlugin.Node.ControllerRight,
                "ControllerRight",
                m_rightController,
                sampleUnityTime,
                sampleRealtime,
                sampleUtc,
                recordingTime,
                controllerPoseQueryTime,
                hasControllerPoseQueryTime);
            var targetPose = TargetPoseForMode(leftController, rightController);
            var leftTcp = TcpPoseFromController(leftController, m_hasLeftControllerToTcp, m_leftControllerToTcp);
            var rightTcp = TcpPoseFromController(rightController, m_hasRightControllerToTcp, m_rightControllerToTcp);
            var targetTcp = TargetTcpPoseForMode(leftTcp, rightTcp);

            var sample = new TrajectorySampleMetadata
            {
                sample_index = sampleIndex,
                recording_index = m_currentRecordingIndex,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                saved_utc = sampleUtc,
                target_controller = targetPose,
                target_tcp = targetTcp,
                left_controller = leftController,
                right_controller = rightController,
                left_tcp = leftTcp,
                right_tcp = rightTcp,
                head = ReadTransformPose(m_head, sampleUnityTime, sampleRealtime, sampleUtc, recordingTime),
                left_camera = leftCamera,
                right_camera = rightCamera,
                saved_camera_image = cameraImage
            };
            m_sessionMetadata.trajectory.Add(sample);
        }

        private static PoseMetadata TcpPoseFromController(ControllerPoseMetadata controller, bool hasControllerToTcp, PoseValue controllerToTcp)
        {
            if (controller == null)
            {
                return PoseMetadata.Invalid(0f, 0f, "", 0f);
            }

            if (!controller.valid || !hasControllerToTcp)
            {
                return PoseMetadata.Invalid(
                    controller.unity_time,
                    controller.realtime_since_startup,
                    controller.sample_utc,
                    controller.recording_time_since_start);
            }

            var worldTcp = Compose(controller.ToPoseValue(), controllerToTcp);
            return PoseMetadata.Valid(
                worldTcp.position,
                worldTcp.rotation,
                controller.unity_time,
                controller.realtime_since_startup,
                controller.sample_utc,
                controller.recording_time_since_start);
        }

        private PassthroughCameraAccess CameraAccessFor(PassthroughCameraAccess.CameraPositionType cameraPosition)
        {
            return cameraPosition == PassthroughCameraAccess.CameraPositionType.Left ? m_leftCameraAccess : m_rightCameraAccess;
        }

        private ControllerPoseMetadata TargetPoseForMode(ControllerPoseMetadata leftController, ControllerPoseMetadata rightController)
        {
            return m_targetMode switch
            {
                ArucoTrajectoryTargetMode.Left => leftController,
                ArucoTrajectoryTargetMode.Right => rightController,
                _ => new ControllerPoseMetadata { valid = false }
            };
        }

        private PoseMetadata TargetTcpPoseForMode(PoseMetadata leftTcp, PoseMetadata rightTcp)
        {
            return m_targetMode switch
            {
                ArucoTrajectoryTargetMode.Left => leftTcp,
                ArucoTrajectoryTargetMode.Right => rightTcp,
                _ => new PoseMetadata { valid = false }
            };
        }

        private bool ShouldRecordLeft()
        {
            return m_targetMode == ArucoTrajectoryTargetMode.Left || m_targetMode == ArucoTrajectoryTargetMode.Both;
        }

        private bool ShouldRecordRight()
        {
            return m_targetMode == ArucoTrajectoryTargetMode.Right || m_targetMode == ArucoTrajectoryTargetMode.Both;
        }

        private void HandleHoverControls()
        {
            UpdateRecordButtonText();
            var action = RaycastHoverAction();
            UpdateHoverButtonVisuals(action);

            if (action == HoverAction.None)
            {
                m_hoverAction = HoverAction.None;
                m_blockedHoverAction = HoverAction.None;
                return;
            }

            if (action != m_hoverAction)
            {
                m_hoverAction = action;
                m_hoverStartedAt = Time.unscaledTime;
            }

            if (m_blockedHoverAction == action)
            {
                return;
            }

            var elapsed = Time.unscaledTime - m_hoverStartedAt;
            ShowStatus($"{HoverActionLabel(action)}\n{elapsed:F1}/{m_hoverActivationSeconds:F1}s", 0f);
            if (elapsed < m_hoverActivationSeconds)
            {
                return;
            }

            ActivateHoverAction(action);
            m_blockedHoverAction = action;
            m_hoverAction = HoverAction.None;
        }

        private HoverAction RaycastHoverAction()
        {
            if (TryRaycastHoverAction(m_rightController, out var rightAction))
            {
                return rightAction;
            }

            return TryRaycastHoverAction(m_leftController, out var leftAction) ? leftAction : HoverAction.None;
        }

        private bool TryRaycastHoverAction(Transform rayTransform, out HoverAction action)
        {
            action = HoverAction.None;
            if (rayTransform == null)
            {
                return false;
            }

            if (!Physics.Raycast(rayTransform.position, rayTransform.forward, out var hit, m_rayMaxDistance))
            {
                return false;
            }

            if (!m_hoverActions.TryGetValue(hit.collider, out action))
            {
                action = HoverAction.None;
                return false;
            }
            return true;
        }

        private void ActivateHoverAction(HoverAction action)
        {
            switch (action)
            {
                case HoverAction.CaptureReference:
                    if (!m_referenceCaptureInProgress)
                    {
                        StartCoroutine(CaptureReferenceImages());
                    }
                    break;
                case HoverAction.ToggleRecording:
                    ToggleRecording();
                    break;
            }
        }

        private void ToggleRecording()
        {
            if (m_recording)
            {
                StopRecording();
                return;
            }

            if (m_recordingStartCoroutine != null)
            {
                StopCoroutine(m_recordingStartCoroutine);
                m_recordingStartCoroutine = null;
                ShowStatus("Recording start\ncancelled", 2f);
                return;
            }

            m_recordingStartCoroutine = StartCoroutine(StartRecordingAfterDelay());
        }

        private IEnumerator StartRecordingAfterDelay()
        {
            var startAt = Time.unscaledTime + Mathf.Max(0f, m_recordingStartDelaySeconds);
            while (!m_sessionEnding && Time.unscaledTime < startAt)
            {
                var remaining = Mathf.Max(0f, startAt - Time.unscaledTime);
                ShowStatus($"Recording starts in\n{remaining:F1}s", 0f);
                yield return null;
            }

            m_recordingStartCoroutine = null;
            if (m_sessionEnding)
            {
                yield break;
            }

            StartRecordingSegment();
            m_recording = true;
            m_nextSampleTime = 0f;
            m_nextFlushTime = Time.unscaledTime + Mathf.Max(0.2f, m_flushIntervalSeconds);
            m_nextStatusUpdateTime = 0f;
            ShowStatus("Recording\nstarted", 2f);
        }

        private void StartRecordingSegment()
        {
            ClearCurrentRecordingVisualization();
            m_currentRecordingIndex = m_nextRecordingIndex++;
            m_currentRecordingStartTrajectoryIndex = m_sessionMetadata.trajectory.Count;
            m_currentRecordingStartRealtime = Time.realtimeSinceStartup;
            m_currentRecordingStartUtc = DateTime.UtcNow.ToString("O", CultureInfo.InvariantCulture);
            m_hasCurrentRecordingStartLeftCameraTimestamp = TryGetCameraTimestamp(m_leftCameraAccess, out m_currentRecordingStartLeftCameraTimestamp);
            m_hasCurrentRecordingStartRightCameraTimestamp = TryGetCameraTimestamp(m_rightCameraAccess, out m_currentRecordingStartRightCameraTimestamp);
            var cameraLabel = CameraLabel(m_visualizedHeadCamera);
            m_currentRecordingDir = Path.Combine(m_sessionDir, $"recording_{m_currentRecordingIndex:D3}");
            m_currentRecordingImageDir = Path.Combine(m_currentRecordingDir, $"{cameraLabel}_camera");
            Directory.CreateDirectory(m_currentRecordingImageDir);
        }

        private void StopRecording()
        {
            var stoppedRealtime = Time.realtimeSinceStartup;
            m_recording = false;
            var trimmedCount = TrimCurrentRecordingTail(stoppedRealtime);
            var savedCount = CurrentRecordingSampleCount();
            RebuildCurrentRecordingVisualization();
            m_sessionMetadata.recordings.Add(new RecordingSegmentMetadata
            {
                recording_index = m_currentRecordingIndex,
                started_utc = m_currentRecordingStartUtc,
                started_realtime_since_startup = m_currentRecordingStartRealtime,
                stopped_realtime_since_startup = stoppedRealtime,
                left_camera_start_timestamp = FormatOptionalTimestamp(
                    m_currentRecordingStartLeftCameraTimestamp,
                    m_hasCurrentRecordingStartLeftCameraTimestamp),
                right_camera_start_timestamp = FormatOptionalTimestamp(
                    m_currentRecordingStartRightCameraTimestamp,
                    m_hasCurrentRecordingStartRightCameraTimestamp),
                recording_folder = RelativeSessionPath(m_currentRecordingDir),
                saved_camera = CameraLabel(m_visualizedHeadCamera),
                saved_camera_image_folder = RelativeSessionPath(m_currentRecordingImageDir),
                trajectory_json = RelativeSessionPath(Path.Combine(m_currentRecordingDir, "trajectory.json")),
                trim_tail_seconds = m_trimTailSeconds,
                saved_sample_count = savedCount,
                trimmed_sample_count = trimmedCount
            });
            WriteSessionFile();
            WriteCurrentRecordingFile();
            ShowStatus($"Recording saved\n{savedCount} samples\ntrimmed {trimmedCount}", 2f);
        }

        private int TrimCurrentRecordingTail(float stoppedRealtime)
        {
            var cutoffRealtime = stoppedRealtime - Mathf.Max(0f, m_trimTailSeconds);
            var trimmedCount = 0;
            for (var i = m_sessionMetadata.trajectory.Count - 1; i >= m_currentRecordingStartTrajectoryIndex; i--)
            {
                var sample = m_sessionMetadata.trajectory[i];
                if (sample.recording_index != m_currentRecordingIndex)
                {
                    continue;
                }

                if (sample.realtime_since_startup <= cutoffRealtime)
                {
                    continue;
                }

                DeleteSavedCameraImage(sample);
                m_sessionMetadata.trajectory.RemoveAt(i);
                trimmedCount++;
            }
            return trimmedCount;
        }

        private int CurrentRecordingSampleCount()
        {
            var count = 0;
            for (var i = m_currentRecordingStartTrajectoryIndex; i < m_sessionMetadata.trajectory.Count; i++)
            {
                if (m_sessionMetadata.trajectory[i].recording_index == m_currentRecordingIndex)
                {
                    count++;
                }
            }
            return count;
        }

        private static string HoverActionLabel(HoverAction action)
        {
            return action switch
            {
                HoverAction.CaptureReference => "Capture reference",
                HoverAction.ToggleRecording => "Toggle recording",
                _ => string.Empty
            };
        }

        private static bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null && cameraAccess.enabled && cameraAccess.IsPlaying;
        }

        private static Color32[] CopyPixels(NativeArray<Color32> source, int pixelCount)
        {
            var pixels = new Color32[pixelCount];
            var copyCount = Mathf.Min(source.Length, pixelCount);
            for (var i = 0; i < copyCount; i++)
            {
                pixels[i] = source[i];
            }
            return pixels;
        }

        private CameraImageMetadata SaveRecordingCameraImage(
            PassthroughCameraAccess cameraAccess,
            int sampleIndex,
            float sampleUnityTime,
            float sampleRealtime,
            string sampleUtc,
            float recordingTime)
        {
            if (!IsCameraReady(cameraAccess) || string.IsNullOrEmpty(m_currentRecordingImageDir))
            {
                return CameraImageMetadata.InvalidImage(sampleUnityTime, sampleRealtime, sampleUtc, recordingTime);
            }

            var resolution = cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = cameraAccess.GetColors();
            var fileName = $"{sampleIndex:D6}.png";
            var imagePath = Path.Combine(m_currentRecordingImageDir, fileName);
            QueuePngWrite(imagePath, pixels, pixelCount, resolution.x, resolution.y);
            var hasMonotonicTimestamp = TryGetCameraTimestampNsMonotonic(cameraAccess, out var timestampNsMonotonic);
            var timestampSecondsMonotonic = hasMonotonicTimestamp ? timestampNsMonotonic * 1e-9 : 0.0;
            var arucoMarkers = DetectArucoMarkers(pixels, pixelCount, resolution.x, resolution.y);

            return new CameraImageMetadata
            {
                valid = true,
                camera = CameraLabel(cameraAccess.CameraPosition),
                image_png = RelativeSessionPath(imagePath),
                width = resolution.x,
                height = resolution.y,
                format = "png",
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc,
                camera_timestamp = cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture),
                has_timestamp_ns_monotonic = hasMonotonicTimestamp,
                timestamp_ns_monotonic = timestampNsMonotonic,
                timestamp_seconds_monotonic = timestampSecondsMonotonic,
                is_updated_this_frame = cameraAccess.IsUpdatedThisFrame,
                aruco = arucoMarkers
            };
        }

        private ArucoDetectionMetadata DetectArucoMarkers(NativeArray<Color32> pixels, int pixelCount, int width, int height)
        {
            if (!m_detectArucoMarkers)
            {
                return ArucoDetectionMetadata.NotAttempted();
            }

            var maxMarkers = Mathf.Max(1, m_maxDetectedArucoMarkers);
            var markerIds = new int[maxMarkers];
            var markerCorners = new float[maxMarkers * ArucoNative.CornerFloatsPerMarker];
            var rgbaPixels = CopyPixels(pixels, pixelCount);
            var succeeded = ArucoNative.TryDetectMarkers(
                rgbaPixels,
                width,
                height,
                m_arucoDictionary,
                markerIds,
                markerCorners,
                out var markerCount);

            markerCount = Mathf.Clamp(markerCount, 0, maxMarkers);
            var detectedIds = new int[markerCount];
            var detectedCorners = new float[markerCount * ArucoNative.CornerFloatsPerMarker];
            Array.Copy(markerIds, detectedIds, detectedIds.Length);
            Array.Copy(markerCorners, detectedCorners, detectedCorners.Length);

            return new ArucoDetectionMetadata
            {
                attempted = true,
                succeeded = succeeded,
                dictionary = m_arucoDictionary.ToString(),
                marker_count = markerCount,
                marker_ids = detectedIds,
                marker_corners = detectedCorners
            };
        }

        private void DeleteSavedCameraImage(TrajectorySampleMetadata sample)
        {
            var imagePath = sample.saved_camera_image?.image_png;
            if (string.IsNullOrEmpty(imagePath))
            {
                return;
            }

            var absolutePath = Path.Combine(m_sessionDir, imagePath);
            lock (m_pngWriteLock)
            {
                m_cancelledPngWritePaths.Add(absolutePath);
                Monitor.PulseAll(m_pngWriteLock);
            }

            if (File.Exists(absolutePath))
            {
                File.Delete(absolutePath);
            }
        }

        private string RelativeSessionPath(string absolutePath)
        {
            if (string.IsNullOrEmpty(absolutePath))
            {
                return "";
            }

            var normalizedSessionDir = Path.GetFullPath(m_sessionDir).TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar);
            var normalizedPath = Path.GetFullPath(absolutePath);
            if (!normalizedPath.StartsWith(normalizedSessionDir, StringComparison.Ordinal))
            {
                return normalizedPath;
            }

            return normalizedPath[(normalizedSessionDir.Length + 1)..].Replace(Path.DirectorySeparatorChar, '/');
        }

        private static void SavePng(string path, Color32[] pixels, int width, int height)
        {
            var texture = new Texture2D(width, height, TextureFormat.RGBA32, false);
            texture.SetPixels32(pixels);
            texture.Apply(false);
            File.WriteAllBytes(path, texture.EncodeToPNG());
            Destroy(texture);
        }

        private void StartPngWriter()
        {
            if (m_pngWriterThread != null)
            {
                return;
            }

            m_pngWriterRunning = true;
            m_pngWriterThread = new Thread(PngWriterLoop)
            {
                IsBackground = true,
                Name = "ArucoTrajectoryPngWriter"
            };
            m_pngWriterThread.Start();
        }

        private void StopPngWriter()
        {
            Thread writerThread;
            lock (m_pngWriteLock)
            {
                m_pngWriterRunning = false;
                Monitor.PulseAll(m_pngWriteLock);
                writerThread = m_pngWriterThread;
                m_pngWriterThread = null;
            }

            if (writerThread != null && writerThread.IsAlive)
            {
                writerThread.Join();
            }
        }

        private void QueuePngWrite(string path, NativeArray<Color32> pixels, int pixelCount, int width, int height)
        {
            var rgba = CopyRgbaBytes(pixels, pixelCount);
            lock (m_pngWriteLock)
            {
                m_cancelledPngWritePaths.Remove(path);
                m_pngWriteQueue.Enqueue(new PngWriteJob(path, rgba, width, height));
                m_pendingPngWriteCount = m_pngWriteQueue.Count;
                Monitor.PulseAll(m_pngWriteLock);
            }
        }

        private static byte[] CopyRgbaBytes(NativeArray<Color32> pixels, int pixelCount)
        {
            var copyCount = Mathf.Min(pixels.Length, pixelCount);
            var bytes = new byte[pixelCount * 4];
            for (var i = 0; i < copyCount; i++)
            {
                var offset = i * 4;
                var pixel = pixels[i];
                bytes[offset] = pixel.r;
                bytes[offset + 1] = pixel.g;
                bytes[offset + 2] = pixel.b;
                bytes[offset + 3] = pixel.a;
            }
            return bytes;
        }

        private void PngWriterLoop()
        {
            while (true)
            {
                PngWriteJob job;
                lock (m_pngWriteLock)
                {
                    while (m_pngWriterRunning && m_pngWriteQueue.Count == 0)
                    {
                        Monitor.Wait(m_pngWriteLock);
                    }

                    if (!m_pngWriterRunning && m_pngWriteQueue.Count == 0)
                    {
                        m_pendingPngWriteCount = 0;
                        return;
                    }

                    job = m_pngWriteQueue.Dequeue();
                    m_pendingPngWriteCount = m_pngWriteQueue.Count;
                    if (m_cancelledPngWritePaths.Remove(job.path))
                    {
                        continue;
                    }
                }

                try
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(job.path));
                    File.WriteAllBytes(job.path, EncodePngRgba(job.rgba, job.width, job.height));
                    lock (m_pngWriteLock)
                    {
                        if (!m_cancelledPngWritePaths.Remove(job.path))
                        {
                            continue;
                        }
                    }

                    if (File.Exists(job.path))
                    {
                        File.Delete(job.path);
                    }
                }
                catch (Exception e)
                {
                    Debug.LogError($"Failed to write trajectory PNG {job.path}: {e}");
                }
            }
        }

        private static byte[] EncodePngRgba(byte[] rgba, int width, int height)
        {
            using var output = new MemoryStream();
            WritePngSignature(output);
            WritePngChunk(output, "IHDR", BuildIhdr(width, height));

            using (var raw = new MemoryStream())
            {
                var stride = width * 4;
                for (var y = 0; y < height; y++)
                {
                    raw.WriteByte(0);
                    raw.Write(rgba, y * stride, stride);
                }

                WritePngChunk(output, "IDAT", BuildStoredZlibData(raw.ToArray()));
            }

            WritePngChunk(output, "IEND", Array.Empty<byte>());
            return output.ToArray();
        }

        private static byte[] BuildStoredZlibData(byte[] data)
        {
            using var output = new MemoryStream();
            output.WriteByte(0x78);
            output.WriteByte(0x01);

            var offset = 0;
            while (offset < data.Length)
            {
                var blockLength = Math.Min(65535, data.Length - offset);
                var finalBlock = offset + blockLength >= data.Length;
                output.WriteByte(finalBlock ? (byte)0x01 : (byte)0x00);
                output.WriteByte((byte)(blockLength & 0xff));
                output.WriteByte((byte)((blockLength >> 8) & 0xff));
                var nlen = (ushort)~blockLength;
                output.WriteByte((byte)(nlen & 0xff));
                output.WriteByte((byte)((nlen >> 8) & 0xff));
                output.Write(data, offset, blockLength);
                offset += blockLength;
            }

            WriteBigEndian(output, unchecked((int)Adler32(data)));
            return output.ToArray();
        }

        private static byte[] BuildIhdr(int width, int height)
        {
            var data = new byte[13];
            WriteBigEndian(data, 0, width);
            WriteBigEndian(data, 4, height);
            data[8] = 8;
            data[9] = 6;
            data[10] = 0;
            data[11] = 0;
            data[12] = 0;
            return data;
        }

        private static void WritePngSignature(Stream stream)
        {
            stream.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 }, 0, 8);
        }

        private static void WritePngChunk(Stream stream, string type, byte[] data)
        {
            var typeBytes = new[] { (byte)type[0], (byte)type[1], (byte)type[2], (byte)type[3] };
            WriteBigEndian(stream, data.Length);
            stream.Write(typeBytes, 0, typeBytes.Length);
            stream.Write(data, 0, data.Length);
            var crc = Crc32(typeBytes, data);
            WriteBigEndian(stream, unchecked((int)crc));
        }

        private static void WriteBigEndian(Stream stream, int value)
        {
            stream.WriteByte((byte)((value >> 24) & 0xff));
            stream.WriteByte((byte)((value >> 16) & 0xff));
            stream.WriteByte((byte)((value >> 8) & 0xff));
            stream.WriteByte((byte)(value & 0xff));
        }

        private static void WriteBigEndian(byte[] data, int offset, int value)
        {
            data[offset] = (byte)((value >> 24) & 0xff);
            data[offset + 1] = (byte)((value >> 16) & 0xff);
            data[offset + 2] = (byte)((value >> 8) & 0xff);
            data[offset + 3] = (byte)(value & 0xff);
        }

        private static uint Crc32(byte[] typeBytes, byte[] data)
        {
            var crc = 0xffffffffu;
            for (var i = 0; i < typeBytes.Length; i++)
            {
                crc = UpdateCrc32(crc, typeBytes[i]);
            }

            for (var i = 0; i < data.Length; i++)
            {
                crc = UpdateCrc32(crc, data[i]);
            }

            return crc ^ 0xffffffffu;
        }

        private static uint Adler32(byte[] data)
        {
            const uint mod = 65521;
            var a = 1u;
            var b = 0u;
            for (var i = 0; i < data.Length; i++)
            {
                a = (a + data[i]) % mod;
                b = (b + a) % mod;
            }

            return (b << 16) | a;
        }

        private static uint UpdateCrc32(uint crc, byte value)
        {
            crc ^= value;
            for (var i = 0; i < 8; i++)
            {
                crc = (crc & 1) != 0 ? 0xedb88320u ^ (crc >> 1) : crc >> 1;
            }

            return crc;
        }

        private static PoseMetadata ReadTransformPose(
            Transform transform,
            float sampleUnityTime,
            float sampleRealtime,
            string sampleUtc,
            float recordingTime)
        {
            return transform == null
                ? PoseMetadata.Invalid(sampleUnityTime, sampleRealtime, sampleUtc, recordingTime)
                : PoseMetadata.Valid(transform.position, transform.rotation, sampleUnityTime, sampleRealtime, sampleUtc, recordingTime);
        }

        private ControllerPoseMetadata ReadControllerPose(
            OVRPlugin.Node node,
            string nodeName,
            Transform unityAnchor,
            float sampleUnityTime,
            float sampleRealtime,
            string sampleUtc,
            float recordingTime,
            double poseQueryTime,
            bool hasPoseQueryTime)
        {
            var readBeforeRealtime = Time.realtimeSinceStartupAsDouble;
            var poseState = hasPoseQueryTime
                ? OVRPlugin.GetNodePoseStateAtTime(poseQueryTime, node)
                : OVRPlugin.GetNodePoseStateImmediate(node);
            var readAfterRealtime = Time.realtimeSinceStartupAsDouble;
            var positionValid = OVRPlugin.GetNodePositionValid(node);
            var orientationValid = OVRPlugin.GetNodeOrientationValid(node);
            var poseSource = hasPoseQueryTime ? "ovrplugin_camera_time" : "ovrplugin_immediate";

            if (m_trackingSpace == null || !positionValid || !orientationValid)
            {
                return ControllerPoseMetadata.InvalidController(
                    sampleUnityTime,
                    sampleRealtime,
                    sampleUtc,
                    recordingTime,
                    poseSource,
                    nodeName,
                    poseQueryTime,
                    hasPoseQueryTime,
                    poseState.Time,
                    readBeforeRealtime,
                    readAfterRealtime,
                    positionValid,
                    orientationValid);
            }

            var localPose = poseState.Pose.ToOVRPose();
            var worldPosition = m_trackingSpace.TransformPoint(localPose.position);
            var worldRotation = m_trackingSpace.rotation * localPose.orientation;
            return ControllerPoseMetadata.ValidController(
                worldPosition,
                worldRotation,
                sampleUnityTime,
                sampleRealtime,
                sampleUtc,
                recordingTime,
                poseSource,
                nodeName,
                poseQueryTime,
                hasPoseQueryTime,
                poseState.Time,
                readBeforeRealtime,
                readAfterRealtime,
                positionValid,
                orientationValid,
                localPose.position,
                localPose.orientation,
                unityAnchor);
        }

        private static CameraPoseMetadata ReadCameraPose(
            PassthroughCameraAccess cameraAccess,
            float sampleUnityTime,
            float sampleRealtime,
            string sampleUtc,
            float recordingTime,
            DateTime recordingStartCameraTimestamp,
            bool hasRecordingStartCameraTimestamp)
        {
            if (!IsCameraReady(cameraAccess))
            {
                return CameraPoseMetadata.InvalidCamera(sampleUnityTime, sampleRealtime, sampleUtc, recordingTime);
            }

            var pose = cameraAccess.GetCameraPose();
            var cameraTimestamp = cameraAccess.Timestamp;
            return new CameraPoseMetadata
            {
                valid = true,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc,
                camera_timestamp = cameraTimestamp.ToString("O", CultureInfo.InvariantCulture),
                has_camera_time_since_record_start = hasRecordingStartCameraTimestamp,
                camera_time_since_record_start = hasRecordingStartCameraTimestamp
                    ? (float)(cameraTimestamp - recordingStartCameraTimestamp).TotalSeconds
                    : 0f,
                position = SerializableVector3.From(pose.position),
                rotation_xyzw = SerializableQuaternion.From(pose.rotation)
            };
        }

        private static bool TryGetCameraTimestamp(PassthroughCameraAccess cameraAccess, out DateTime timestamp)
        {
            if (IsCameraReady(cameraAccess))
            {
                timestamp = cameraAccess.Timestamp;
                return true;
            }

            timestamp = default;
            return false;
        }

        private static bool TryGetCameraTimestampSecondsMonotonic(PassthroughCameraAccess cameraAccess, out double timestampSeconds)
        {
            timestampSeconds = 0.0;
            if (!TryGetCameraTimestampNsMonotonic(cameraAccess, out var timestampNs))
            {
                return false;
            }

            timestampSeconds = timestampNs * 1e-9;
            return true;
        }

        private static bool TryGetCameraTimestampNsMonotonic(PassthroughCameraAccess cameraAccess, out long timestampNs)
        {
            timestampNs = 0;
            if (!IsCameraReady(cameraAccess) || s_cameraTimestampNsMonotonicField == null)
            {
                return false;
            }

            var value = s_cameraTimestampNsMonotonicField.GetValue(cameraAccess);
            if (value is not long fieldValue || fieldValue <= 0)
            {
                return false;
            }

            timestampNs = fieldValue;
            return true;
        }

        private static string FormatOptionalTimestamp(DateTime timestamp, bool hasTimestamp)
        {
            return hasTimestamp ? timestamp.ToString("O", CultureInfo.InvariantCulture) : "";
        }

        private void CreateStatusText()
        {
            if (m_head == null)
            {
                return;
            }

            var go = new GameObject("ArucoTrajectoryStatusText");
            go.transform.SetParent(m_head, false);
            go.transform.localPosition = new Vector3(0f, -0.24f, 1.1f);
            go.transform.localRotation = Quaternion.identity;
            go.transform.localScale = Vector3.one * 0.01f;

            m_statusText = go.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 42;
            m_statusText.color = Color.green;
            m_statusText.text = BuildStatusText();
        }

        private void CreateTrajectoryVisuals()
        {
            m_targetMarkerMaterial = CreateMaterial(new Color(0.2f, 1f, 0.25f, 1f));
            m_cameraMarkerMaterial = CreateMaterial(new Color(0.15f, 0.85f, 1f, 1f));
            m_referenceMarkerMaterial = CreateMaterial(new Color(1f, 0.85f, 0.1f, 1f));
            m_axisXMaterial = CreateMaterial(Color.red);
            m_axisYMaterial = CreateMaterial(Color.green);
            m_axisZMaterial = CreateMaterial(Color.blue);
            m_buttonMaterial = CreateMaterial(new Color(0.08f, 0.08f, 0.08f, 0.92f));
            m_buttonHoverMaterial = CreateMaterial(new Color(0.2f, 0.5f, 1f, 0.95f));
            m_buttonActiveMaterial = CreateMaterial(new Color(0.1f, 0.7f, 0.25f, 0.95f));
            m_leftTargetLine = CreateLineRenderer("LeftTargetTcpTrajectory", m_targetMarkerMaterial);
            m_rightTargetLine = CreateLineRenderer("RightTargetTcpTrajectory", m_targetMarkerMaterial);
            m_cameraLine = CreateLineRenderer("HeadCameraTrajectory", m_cameraMarkerMaterial);
            m_leftRayLine = CreateLineRenderer("LeftHoverRay", CreateMaterial(new Color(1f, 0.2f, 1f, 0.95f)), 0.004f);
            m_rightRayLine = CreateLineRenderer("RightHoverRay", CreateMaterial(new Color(0.1f, 0.85f, 1f, 0.95f)), 0.004f);
        }

        private void CreateHoverControls()
        {
            if (m_head == null)
            {
                return;
            }

            var root = new GameObject("ArucoTrajectoryHoverControls");
            root.transform.position = m_head.TransformPoint(m_controlPanelLocalPosition);
            root.transform.rotation = ControlPanelRotation();

            m_captureButtonRenderer = CreateHoverButton(root.transform, "Capture Reference", new Vector3(-0.32f, 0f, 0f), HoverAction.CaptureReference, out _);
            m_recordButtonRenderer = CreateHoverButton(root.transform, "Start Recording", new Vector3(0.32f, 0f, 0f), HoverAction.ToggleRecording, out m_recordButtonText);
        }

        private Quaternion ControlPanelRotation()
        {
            var forward = Vector3.ProjectOnPlane(m_head.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f)
            {
                forward = m_head.forward;
            }
            return Quaternion.LookRotation(forward.normalized, Vector3.up);
        }

        private Renderer CreateHoverButton(Transform parent, string label, Vector3 localPosition, HoverAction action, out TextMesh textMesh)
        {
            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = $"ArucoTrajectory{action}Button";
            button.transform.SetParent(parent, false);
            button.transform.localPosition = localPosition;
            button.transform.localRotation = Quaternion.identity;
            button.transform.localScale = new Vector3(0.54f, 0.16f, 0.02f);

            var collider = button.GetComponent<Collider>();
            m_hoverActions[collider] = action;

            var renderer = button.GetComponent<Renderer>();
            renderer.sharedMaterial = m_buttonMaterial;

            var text = new GameObject($"{button.name}Text");
            text.transform.SetParent(parent, false);
            text.transform.localPosition = localPosition + new Vector3(0f, 0f, -0.018f);
            text.transform.localRotation = Quaternion.Euler(0f, 180f, 0f);
            text.transform.localScale = Vector3.one * 0.012f;

            textMesh = text.AddComponent<TextMesh>();
            textMesh.anchor = TextAnchor.MiddleCenter;
            textMesh.alignment = TextAlignment.Center;
            textMesh.fontSize = 44;
            textMesh.color = new Color(1f, 1f, 1f, 1f);
            textMesh.text = label;
            return renderer;
        }

        private static Material CreateMaterial(Color color)
        {
            var shader = Shader.Find("Sprites/Default");
            var material = new Material(shader);
            material.color = color;
            return material;
        }

        private static LineRenderer CreateLineRenderer(string name, Material material, float width = 0.006f)
        {
            var go = new GameObject(name);
            var line = go.AddComponent<LineRenderer>();
            line.material = material;
            line.widthMultiplier = width;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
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

        private static void AddTrajectoryPoint(LineRenderer line, List<Vector3> points, Vector3 position)
        {
            if (line == null)
            {
                return;
            }

            points.Add(position);
            line.positionCount = points.Count;
            line.SetPosition(points.Count - 1, position);
        }

        private void ClearCurrentRecordingVisualization()
        {
            ClearLine(m_leftTargetLine, m_leftTargetLinePoints);
            ClearLine(m_rightTargetLine, m_rightTargetLinePoints);
            ClearLine(m_cameraLine, m_cameraLinePoints);

            foreach (var visual in m_currentRecordingVisuals)
            {
                if (visual != null)
                {
                    Destroy(visual);
                }
            }
            m_currentRecordingVisuals.Clear();
        }

        private static void ClearLine(LineRenderer line, List<Vector3> points)
        {
            points.Clear();
            if (line != null)
            {
                line.positionCount = 0;
            }
        }

        private void RebuildCurrentRecordingVisualization()
        {
            ClearCurrentRecordingVisualization();
            for (var i = m_currentRecordingStartTrajectoryIndex; i < m_sessionMetadata.trajectory.Count; i++)
            {
                var sample = m_sessionMetadata.trajectory[i];
                if (sample.recording_index != m_currentRecordingIndex)
                {
                    continue;
                }

                DrawTrajectorySample(sample);
            }
        }

        private void DrawTrajectorySample(TrajectorySampleMetadata sample)
        {
            if (ShouldRecordLeft() && sample.left_tcp.valid)
            {
                AddTrajectoryPoint(m_leftTargetLine, m_leftTargetLinePoints, sample.left_tcp.position.ToVector3());
                CreateRecordingWorldMarker(sample.left_tcp.position.ToVector3(), m_targetMarkerMaterial, m_markerSizeMeters, "left_target_tcp");
                CreateRecordingPoseAxes(sample.left_tcp, "left_target_tcp_axes");
            }

            if (ShouldRecordRight() && sample.right_tcp.valid)
            {
                AddTrajectoryPoint(m_rightTargetLine, m_rightTargetLinePoints, sample.right_tcp.position.ToVector3());
                CreateRecordingWorldMarker(sample.right_tcp.position.ToVector3(), m_targetMarkerMaterial, m_markerSizeMeters, "right_target_tcp");
                CreateRecordingPoseAxes(sample.right_tcp, "right_target_tcp_axes");
            }

            var visualizedCamera = m_visualizedHeadCamera == PassthroughCameraAccess.CameraPositionType.Left ? sample.left_camera : sample.right_camera;
            if (visualizedCamera.valid)
            {
                AddTrajectoryPoint(m_cameraLine, m_cameraLinePoints, visualizedCamera.position.ToVector3());
                CreateRecordingWorldMarker(visualizedCamera.position.ToVector3(), m_cameraMarkerMaterial, m_markerSizeMeters, "head_camera");
            }
        }

        private void UpdateRecordButtonText()
        {
            if (m_recordButtonText != null)
            {
                m_recordButtonText.text = m_recording
                    ? "Stop Recording"
                    : m_recordingStartCoroutine != null
                        ? "Starting..."
                        : "Start Recording";
            }
        }

        private void UpdateHoverButtonVisuals(HoverAction hoveredAction)
        {
            if (m_captureButtonRenderer != null)
            {
                m_captureButtonRenderer.sharedMaterial = hoveredAction == HoverAction.CaptureReference ? m_buttonHoverMaterial : m_buttonMaterial;
            }

            if (m_recordButtonRenderer != null)
            {
                m_recordButtonRenderer.sharedMaterial = m_recording
                    ? m_buttonActiveMaterial
                    : hoveredAction == HoverAction.ToggleRecording
                        ? m_buttonHoverMaterial
                        : m_buttonMaterial;
            }
        }

        private void CreateWorldMarker(Vector3 position, Material material, float size, string name)
        {
            if (m_maxVisibleMarkers <= 0)
            {
                return;
            }

            if (m_visibleMarkers.Count >= m_maxVisibleMarkers)
            {
                Destroy(m_visibleMarkers.Dequeue());
            }

            var marker = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            marker.name = name;
            marker.transform.position = position;
            marker.transform.localScale = Vector3.one * size;
            marker.GetComponent<Renderer>().material = material;
            m_visibleMarkers.Enqueue(marker);
        }

        private void CreateRecordingWorldMarker(Vector3 position, Material material, float size, string name)
        {
            if (m_maxVisibleMarkers <= 0)
            {
                return;
            }

            if (m_visibleMarkers.Count >= m_maxVisibleMarkers)
            {
                Destroy(m_visibleMarkers.Dequeue());
            }

            var marker = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            marker.name = name;
            marker.transform.position = position;
            marker.transform.localScale = Vector3.one * size;
            marker.GetComponent<Renderer>().material = material;
            m_visibleMarkers.Enqueue(marker);
            m_currentRecordingVisuals.Add(marker);
        }

        private void CreateRecordingPoseAxes(PoseMetadata pose, string name)
        {
            if (m_maxVisibleMarkers <= 0)
            {
                return;
            }

            var origin = pose.position.ToVector3();
            var rotation = pose.rotation_xyzw.ToQuaternion();
            var axisLength = Mathf.Max(0.025f, m_markerSizeMeters * 3f);
            var root = new GameObject(name);
            CreateAxisLine(root.transform, "x", origin, origin + rotation * Vector3.right * axisLength, m_axisXMaterial);
            CreateAxisLine(root.transform, "y", origin, origin + rotation * Vector3.up * axisLength, m_axisYMaterial);
            CreateAxisLine(root.transform, "z", origin, origin + rotation * Vector3.forward * axisLength, m_axisZMaterial);
            m_visibleMarkers.Enqueue(root);
            m_currentRecordingVisuals.Add(root);
        }

        private static void CreateAxisLine(Transform parent, string name, Vector3 start, Vector3 end, Material material)
        {
            var go = new GameObject(name);
            go.transform.SetParent(parent, false);
            var line = go.AddComponent<LineRenderer>();
            line.material = material;
            line.widthMultiplier = 0.003f;
            line.useWorldSpace = true;
            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private void ShowStatus(string message, float clearAfterSeconds)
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
                m_statusText.text = BuildStatusText();
            }
            m_clearStatusCoroutine = null;
        }

        private string BuildStatusText()
        {
            var recording = m_recording ? "REC" : "idle";
            var pendingPngWrites = m_pendingPngWriteCount;
            var tcp = $"tcp L/R: {(m_hasLeftControllerToTcp ? "ok" : "missing")}/{(m_hasRightControllerToTcp ? "ok" : "missing")}";
            return $"{recording}\nTarget: {TargetModeLabel(m_targetMode)}\n{tcp}\nRay 2s: reference / record toggle\nrefs={m_sessionMetadata?.references?.Count ?? 0} samples={m_sessionMetadata?.trajectory?.Count ?? 0} png_queue={pendingPngWrites}";
        }

        private void WriteSessionFile()
        {
            File.WriteAllText(Path.Combine(m_sessionDir, "session.json"), JsonUtility.ToJson(m_sessionMetadata, true));
        }

        private void WriteCurrentRecordingFile()
        {
            if (string.IsNullOrEmpty(m_currentRecordingDir) || m_currentRecordingIndex < 0)
            {
                return;
            }

            Directory.CreateDirectory(m_currentRecordingDir);
            var trajectory = new List<TrajectorySampleMetadata>();
            for (var i = m_currentRecordingStartTrajectoryIndex; i < m_sessionMetadata.trajectory.Count; i++)
            {
                var sample = m_sessionMetadata.trajectory[i];
                if (sample.recording_index == m_currentRecordingIndex)
                {
                    trajectory.Add(sample);
                }
            }

            var output = new RecordingTrajectoryFileMetadata
            {
                session_id = m_sessionMetadata.session_id,
                recording_index = m_currentRecordingIndex,
                started_utc = m_currentRecordingStartUtc,
                started_realtime_since_startup = m_currentRecordingStartRealtime,
                saved_camera = CameraLabel(m_visualizedHeadCamera),
                sample_count = trajectory.Count,
                trajectory = trajectory
            };
            File.WriteAllText(Path.Combine(m_currentRecordingDir, "trajectory.json"), JsonUtility.ToJson(output, true));
        }

        private static string TargetModeLabel(ArucoTrajectoryTargetMode targetMode)
        {
            return targetMode switch
            {
                ArucoTrajectoryTargetMode.Left => "left_controller",
                ArucoTrajectoryTargetMode.Right => "right_controller",
                _ => "both_controllers"
            };
        }

        private static string CameraLabel(PassthroughCameraAccess.CameraPositionType cameraPosition)
        {
            return cameraPosition == PassthroughCameraAccess.CameraPositionType.Left ? "left" : "right";
        }

        private static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return new PoseValue(a.position + a.rotation * b.position, a.rotation * b.rotation);
        }

        [Serializable]
        private class SessionMetadata
        {
            public string session_id;
            public string started_utc;
            public string target_controller;
            public string control_controller;
            public float sample_rate_hz;
            public string tcp_pose_source;
            public string left_controller_tcp_calibration_json;
            public string right_controller_tcp_calibration_json;
            public bool left_controller_tcp_calibration_loaded;
            public bool right_controller_tcp_calibration_loaded;
            public List<ReferenceImageMetadata> references;
            public List<RecordingSegmentMetadata> recordings;
            public List<TrajectorySampleMetadata> trajectory;
        }

        [Serializable]
        private class RecordingSegmentMetadata
        {
            public int recording_index;
            public string started_utc;
            public float started_realtime_since_startup;
            public float stopped_realtime_since_startup;
            public string left_camera_start_timestamp;
            public string right_camera_start_timestamp;
            public string recording_folder;
            public string saved_camera;
            public string saved_camera_image_folder;
            public string trajectory_json;
            public float trim_tail_seconds;
            public int saved_sample_count;
            public int trimmed_sample_count;
        }

        [Serializable]
        private class RecordingTrajectoryFileMetadata
        {
            public string session_id;
            public int recording_index;
            public string started_utc;
            public float started_realtime_since_startup;
            public string saved_camera;
            public int sample_count;
            public List<TrajectorySampleMetadata> trajectory;
        }

        [Serializable]
        private class ReferenceImageMetadata
        {
            public int reference_index;
            public string camera;
            public string image_png;
            public float unity_time;
            public float realtime_since_startup;
            public string saved_utc;
            public string camera_timestamp;
            public PoseMetadata world_camera;
            public CameraIntrinsicsMetadata intrinsics;
        }

        [Serializable]
        private class TrajectorySampleMetadata
        {
            public int sample_index;
            public int recording_index;
            public float unity_time;
            public float realtime_since_startup;
            public float recording_time_since_start;
            public string saved_utc;
            public ControllerPoseMetadata target_controller;
            public PoseMetadata target_tcp;
            public ControllerPoseMetadata left_controller;
            public ControllerPoseMetadata right_controller;
            public PoseMetadata left_tcp;
            public PoseMetadata right_tcp;
            public PoseMetadata head;
            public CameraPoseMetadata left_camera;
            public CameraPoseMetadata right_camera;
            public CameraImageMetadata saved_camera_image;
        }

        [Serializable]
        private class PoseMetadata
        {
            public bool valid;
            public float unity_time;
            public float realtime_since_startup;
            public float recording_time_since_start;
            public string sample_utc;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata Valid(
                Vector3 position,
                Quaternion rotation,
                float sampleUnityTime,
                float sampleRealtime,
                string sampleUtc,
                float recordingTime = 0f) => new()
            {
                valid = true,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc,
                position = SerializableVector3.From(position),
                rotation_xyzw = SerializableQuaternion.From(rotation)
            };

            public static PoseMetadata Invalid(
                float sampleUnityTime,
                float sampleRealtime,
                string sampleUtc,
                float recordingTime = 0f) => new()
            {
                valid = false,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc
            };

            public PoseValue ToPoseValue() => new(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }

        [Serializable]
        private class UmiControllerMarkerCalibrationFile
        {
            public string target_controller;
            public UmiControllerMarkerCalibrationSummary summary;
        }

        [Serializable]
        private class UmiControllerMarkerCalibrationSummary
        {
            public PoseMetadata mean_controller_marker;
        }

        private readonly struct PoseValue
        {
            public static readonly PoseValue Identity = new(Vector3.zero, Quaternion.identity);

            public readonly Vector3 position;
            public readonly Quaternion rotation;

            public PoseValue(Vector3 position, Quaternion rotation)
            {
                this.position = position;
                this.rotation = rotation;
            }
        }

        [Serializable]
        private class CameraPoseMetadata : PoseMetadata
        {
            public string camera_timestamp;
            public bool has_camera_time_since_record_start;
            public float camera_time_since_record_start;

            public static CameraPoseMetadata InvalidCamera(
                float sampleUnityTime,
                float sampleRealtime,
                string sampleUtc,
                float recordingTime = 0f) => new()
            {
                valid = false,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc
            };
        }

        [Serializable]
        private class CameraImageMetadata
        {
            public bool valid;
            public string camera;
            public string image_png;
            public int width;
            public int height;
            public string format;
            public float unity_time;
            public float realtime_since_startup;
            public float recording_time_since_start;
            public string sample_utc;
            public string camera_timestamp;
            public bool has_timestamp_ns_monotonic;
            public long timestamp_ns_monotonic;
            public double timestamp_seconds_monotonic;
            public bool is_updated_this_frame;
            public ArucoDetectionMetadata aruco;

            public static CameraImageMetadata InvalidImage(float sampleUnityTime, float sampleRealtime, string sampleUtc, float recordingTime) => new()
            {
                valid = false,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc
            };
        }

        [Serializable]
        private class ArucoDetectionMetadata
        {
            public bool attempted;
            public bool succeeded;
            public string dictionary;
            public int marker_count;
            public int[] marker_ids;
            public float[] marker_corners;

            public static ArucoDetectionMetadata NotAttempted() => new()
            {
                attempted = false,
                succeeded = false,
                dictionary = "",
                marker_count = 0,
                marker_ids = Array.Empty<int>(),
                marker_corners = Array.Empty<float>()
            };
        }

        private readonly struct PngWriteJob
        {
            public readonly string path;
            public readonly byte[] rgba;
            public readonly int width;
            public readonly int height;

            public PngWriteJob(string path, byte[] rgba, int width, int height)
            {
                this.path = path;
                this.rgba = rgba;
                this.width = width;
                this.height = height;
            }
        }

        [Serializable]
        private class ControllerPoseMetadata : PoseMetadata
        {
            public string pose_source;
            public string ovr_node;
            public bool ovr_position_valid;
            public bool ovr_orientation_valid;
            public bool has_ovr_query_time;
            public double ovr_query_time;
            public double ovr_pose_time;
            public double read_before_realtime_since_startup;
            public double read_after_realtime_since_startup;
            public double read_mid_realtime_since_startup;
            public SerializableVector3 tracking_space_position;
            public SerializableQuaternion tracking_space_rotation_xyzw;
            public bool unity_anchor_valid;
            public SerializableVector3 unity_anchor_position;
            public SerializableQuaternion unity_anchor_rotation_xyzw;
            public float unity_anchor_position_delta_m;
            public float unity_anchor_rotation_delta_deg;

            public static ControllerPoseMetadata ValidController(
                Vector3 worldPosition,
                Quaternion worldRotation,
                float sampleUnityTime,
                float sampleRealtime,
                string sampleUtc,
                float recordingTime,
                string poseSource,
                string ovrNode,
                double ovrQueryTime,
                bool hasOvrQueryTime,
                double ovrPoseTime,
                double readBeforeRealtime,
                double readAfterRealtime,
                bool ovrPositionValid,
                bool ovrOrientationValid,
                Vector3 trackingSpacePosition,
                Quaternion trackingSpaceRotation,
                Transform unityAnchor)
            {
                var metadata = new ControllerPoseMetadata
                {
                    valid = true,
                    unity_time = sampleUnityTime,
                    realtime_since_startup = sampleRealtime,
                    recording_time_since_start = recordingTime,
                    sample_utc = sampleUtc,
                    position = SerializableVector3.From(worldPosition),
                    rotation_xyzw = SerializableQuaternion.From(worldRotation),
                    pose_source = poseSource,
                    ovr_node = ovrNode,
                    ovr_position_valid = ovrPositionValid,
                    ovr_orientation_valid = ovrOrientationValid,
                    has_ovr_query_time = hasOvrQueryTime,
                    ovr_query_time = ovrQueryTime,
                    ovr_pose_time = ovrPoseTime,
                    read_before_realtime_since_startup = readBeforeRealtime,
                    read_after_realtime_since_startup = readAfterRealtime,
                    read_mid_realtime_since_startup = (readBeforeRealtime + readAfterRealtime) * 0.5,
                    tracking_space_position = SerializableVector3.From(trackingSpacePosition),
                    tracking_space_rotation_xyzw = SerializableQuaternion.From(trackingSpaceRotation)
                };

                if (unityAnchor == null)
                {
                    return metadata;
                }

                metadata.unity_anchor_valid = true;
                metadata.unity_anchor_position = SerializableVector3.From(unityAnchor.position);
                metadata.unity_anchor_rotation_xyzw = SerializableQuaternion.From(unityAnchor.rotation);
                metadata.unity_anchor_position_delta_m = Vector3.Distance(worldPosition, unityAnchor.position);
                metadata.unity_anchor_rotation_delta_deg = Quaternion.Angle(worldRotation, unityAnchor.rotation);
                return metadata;
            }

            public static ControllerPoseMetadata InvalidController(
                float sampleUnityTime,
                float sampleRealtime,
                string sampleUtc,
                float recordingTime,
                string poseSource,
                string ovrNode,
                double ovrQueryTime,
                bool hasOvrQueryTime,
                double ovrPoseTime,
                double readBeforeRealtime,
                double readAfterRealtime,
                bool ovrPositionValid,
                bool ovrOrientationValid) => new()
            {
                valid = false,
                unity_time = sampleUnityTime,
                realtime_since_startup = sampleRealtime,
                recording_time_since_start = recordingTime,
                sample_utc = sampleUtc,
                pose_source = poseSource,
                ovr_node = ovrNode,
                ovr_position_valid = ovrPositionValid,
                ovr_orientation_valid = ovrOrientationValid,
                has_ovr_query_time = hasOvrQueryTime,
                ovr_query_time = ovrQueryTime,
                ovr_pose_time = ovrPoseTime,
                read_before_realtime_since_startup = readBeforeRealtime,
                read_after_realtime_since_startup = readAfterRealtime,
                read_mid_realtime_since_startup = (readBeforeRealtime + readAfterRealtime) * 0.5
            };
        }

        [Serializable]
        private class CameraIntrinsicsMetadata
        {
            public SerializableVector2Int resolution;
            public SerializableVector2 focal_length;
            public SerializableVector2 principal_point;
            public SerializableVector2Int sensor_resolution;
            public SerializableVector3 lens_offset_position;
            public SerializableQuaternion lens_offset_rotation_xyzw;
        }

        [Serializable]
        private struct SerializableVector2
        {
            public float x;
            public float y;

            public static SerializableVector2 From(Vector2 value) => new() { x = value.x, y = value.y };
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

            public Quaternion ToQuaternion() => new(x, y, z, w);

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };
        }
    }
}
