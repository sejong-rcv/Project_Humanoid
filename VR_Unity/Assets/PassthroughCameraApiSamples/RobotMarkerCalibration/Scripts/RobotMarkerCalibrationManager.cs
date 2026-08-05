// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Collections;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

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
        [SerializeField] private string m_tableMarkerToRobotMarkerOutputFileName = "T_TableMarker_RobotMarker.json";
        [SerializeField] private float m_robotBasePreviewAxisLengthMeters = 0.12f;
        [SerializeField] private bool m_showTcpMarkerAxisDiagnostic = true;
        [SerializeField] private float m_detectedRobotMarkerAxisLengthMeters = 0.06f;
        [SerializeField] private float m_inferredRightTcpAxisLengthMeters = 0.1f;
        [SerializeField] private float m_performanceLogIntervalSeconds = 1f;
        [SerializeField] private int m_debugImageSaveCount;
        [SerializeField] private float m_debugImageSaveIntervalSeconds = 1f;

        private RobotMarkerCalibrationView m_view;
        private RobotMarkerCalibrationCameraService m_cameraService;
        private RobotMarkerCalibrationMarkerService m_markerService;
        private RobotMarkerCalibrationKinematicsService m_kinematicsService;
        private RobotMarkerCalibrationSessionService m_sessionService;
        private CalibrationPairService m_pairService;
        private ArucoDetectionWorker<
            RobotMarkerCalibrationDetectionInput,
            RobotMarkerCalibrationDetectionResult> m_detectionWorker;
        private RobotMarkerCalibrationMarkerObservation m_currentRobotMarker;
        private RobotMarkerCalibrationMarkerObservation m_currentTableMarker;
        private RobotProfile m_robotProfile = RobotProfile.Default();
        private float m_nextDetectionTime;
        private string m_lastAxisDiagnostic;
        private string m_lastStatusMessage;

        #region Scene Flow

        private void UpdateScene()
        {
            m_view.UpdateControlsPoseAndRays();
            UpdateRawCameraPreview();
            m_view.PollSaveHover();
            PollDetectionResults();

            if (!m_cameraService.IsReady())
            {
                return;
            }

            if (!m_view.IsSaving &&
                Time.unscaledTime >= m_nextDetectionTime)
            {
                SubmitNormalDetection();
            }
        }

        private void UpdateRawCameraPreview()
        {
            var cameraReady = m_cameraService.IsReady();
            m_view.PollPreviewInput(cameraReady);
            var resolution = cameraReady
                ? m_cameraService.Camera.CurrentResolution
                : Vector2Int.zero;
            var texture = cameraReady && m_view.RequiresCameraTexture
                ? m_cameraService.Camera.GetTexture()
                : null;
            m_view.UpdateRawCameraPreview(texture, resolution, cameraReady);
        }

        private void SubmitNormalDetection()
        {
            m_nextDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_detectionIntervalSeconds);
            if (m_detectionWorker.IsBusy)
            {
                return;
            }

            if (!m_markerService.TryCapture(
                    m_cameraService.Camera,
                    false,
                    out var input,
                    out var error))
            {
                ShowStatus(error);
                return;
            }

            _ = m_detectionWorker.TrySubmitNormal(input);
        }

        private void PollDetectionResults()
        {
            while (m_detectionWorker.TryTakeCompleted(out var completed))
            {
                if (!completed.Succeeded)
                {
                    ShowStatus($"Detection worker error\n{completed.Error.Message}");
                    if (completed.Kind == ArucoDetectionJobKind.Save)
                    {
                        m_view.CompleteSaving(false);
                    }

                    continue;
                }

                if (completed.Kind == ArucoDetectionJobKind.Save)
                {
                    CompleteSave(completed.Result);
                }
                else
                {
                    ApplyDetectionResult(completed.Result, true);
                }
            }
        }

        private void ApplyDetectionResult(
            RobotMarkerCalibrationDetectionResult result,
            bool showDetectionStatus)
        {
            m_currentRobotMarker = result.robotObservation;
            m_currentTableMarker = result.tableObservation;
            m_view.UpdateMarkerVisuals(m_currentRobotMarker, m_currentTableMarker);
            UpdateAxisDiagnostic(result.succeeded);
            if (showDetectionStatus &&
                !m_view.IsControlHoverActive &&
                !m_view.IsSaving)
            {
                ShowStatus(result.succeeded
                    ? BuildDetectionSuccessStatus()
                    : m_markerService.BuildFailureStatus(m_sessionService.SampleCount));
            }

            m_markerService.LogDetectionPerformance(result);
            m_markerService.LogDetectionDiagnostic(m_cameraService.Camera, result);
            m_markerService.SaveDebugCameraImage(result);
        }

        private void UpdateAxisDiagnostic(bool hasBothMarkers)
        {
            if (!m_showTcpMarkerAxisDiagnostic || !hasBothMarkers ||
                m_currentRobotMarker == null || m_currentTableMarker == null)
            {
                m_view.HideAxisDiagnostic();
                m_lastAxisDiagnostic = string.Empty;
                return;
            }

            if (!m_sessionService.HasMeanTableMarkerToRobotMarker)
            {
                m_view.HideAxisDiagnostic();
                m_lastAxisDiagnostic = "axis diag: save sample first";
                return;
            }

            var diagnostic = m_kinematicsService.ComputeAxisDiagnostic(
                m_currentRobotMarker.vrMarker,
                m_currentTableMarker.vrMarker,
                m_sessionService.MeanTableMarkerToRobotMarker);
            m_view.UpdateAxisDiagnostic(diagnostic);
            m_lastAxisDiagnostic = diagnostic.status;
        }

        private string BuildDetectionSuccessStatus()
        {
            var status =
                $"Robot {m_robotMarkerId} + table {m_tableMarkerId}\n" +
                $"{m_markerService.Dictionary}\n" +
                $"Samples: {m_sessionService.SampleCount}";
            if (!string.IsNullOrEmpty(m_lastAxisDiagnostic))
            {
                status += $"\n{m_lastAxisDiagnostic}";
            }

            return status;
        }

        private bool SaveCapturedSample()
        {
            if (m_currentRobotMarker == null || m_currentTableMarker == null)
            {
                ShowStatus("Need both markers to save");
                return false;
            }

            var tableMarkerToRobotMarker = m_kinematicsService.ComputeTableMarkerToRobotMarker(
                m_currentRobotMarker.vrMarker,
                m_currentTableMarker.vrMarker);
            var hasRobotBaseEstimate = m_kinematicsService.Result.succeeded;
            var vrRobotBase = hasRobotBaseEstimate
                ? m_kinematicsService.ComputeVrRobotBase(m_currentRobotMarker.vrMarker)
                : new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity);
            var result = m_sessionService.SaveCurrentSample(
                m_currentRobotMarker,
                m_currentTableMarker,
                tableMarkerToRobotMarker,
                hasRobotBaseEstimate,
                vrRobotBase);

            if (result.saved && result.hasRobotBaseEstimate)
            {
                m_view.AddRobotBaseEstimateAxis(result.sampleIndex, result.robotBaseEstimate);
                LogSavePreviewDiagnostic(result);
            }

            var pair = result.saved
                ? m_pairService.RefreshFromRobotMarkerSession(result.sessionDirectory)
                : default;
            if (result.saved)
            {
                ShowStatus($"Samples: {result.sampleCount}");
                if (!string.IsNullOrEmpty(pair.status))
                {
                    Debug.Log($"RobotMarkerCalibration {AppendPairStatus(result.status, pair)}");
                }
            }
            else
            {
                ShowStatus(AppendPairStatus(result.status, pair));
            }
            return result.saved;
        }

        private void LogSavePreviewDiagnostic(RobotMarkerCalibrationSaveResult result)
        {
            if (m_currentTableMarker == null || !m_sessionService.HasMeanTableMarkerToRobotMarker)
            {
                return;
            }

            var tablePreviewRobotMarker = RobotMarkerCalibrationPose.Compose(
                m_currentTableMarker.vrMarker,
                m_sessionService.MeanTableMarkerToRobotMarker);
            var tablePreviewRobotBase = m_kinematicsService.ComputeVrRobotBase(tablePreviewRobotMarker);
            var previewDelta = RobotMarkerCalibrationPose.Compose(
                RobotMarkerCalibrationPose.Inverse(result.robotBaseEstimate),
                tablePreviewRobotBase);
            Debug.Log(
                $"RobotMarkerCalibration sample #{result.sampleIndex:D3} RobotBase estimate " +
                $"directFromRobotMarker position={result.robotBaseEstimate.position}, " +
                $"rotation={result.robotBaseEstimate.rotation.eulerAngles}; " +
                $"tableMeanPreviewDelta positionMm={previewDelta.position.magnitude * 1000f:F1}, " +
                $"angleDeg={Quaternion.Angle(Quaternion.identity, previewDelta.rotation):F1}");
        }

        private bool RemoveRecentSample()
        {
            var result = m_sessionService.RemoveRecentSample();
            if (result.removed)
            {
                m_view.RemoveRobotBaseEstimateAxis(result.removedSampleIndex);
            }

            var pair = result.removed
                ? result.sampleCount > 0
                    ? m_pairService.RefreshFromRobotMarkerSession(result.sessionDirectory)
                    : m_pairService.InvalidateRobotMarkerSession(result.sessionDirectory)
                : default;
            ShowStatus(AppendPairStatus(result.status, pair));
            return result.removed;
        }

        private static string AppendPairStatus(
            string calibrationStatus,
            CalibrationPairUpdateResult pair)
        {
            if (string.IsNullOrEmpty(pair.status))
            {
                return calibrationStatus;
            }

            var pairLabel = pair.succeeded
                ? pair.pairWritten
                    ? "pair saved"
                    : pair.counterpartMissing
                        ? "pair pending"
                        : "pair updated"
                : "pair failed";
            return $"{calibrationStatus}\n{pairLabel}: {pair.status}";
        }

        #endregion

        #region Unity Lifecycle

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            yield return RobotProfileService.LoadSelected(ApplyRobotProfile);

            var head = GameObject.Find("CenterEyeAnchor")?.transform;
            var leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            var rightController = GameObject.Find("RightControllerAnchor")?.transform;

            CreateCameraService();
            CreateSessionService();
            CreateKinematicsService();
            yield return m_kinematicsService.ComputeAndWriteRobotBaseToRightEe();
            m_sessionService.ApplyKinematicsResult(m_kinematicsService.Result);
            CreateMarkerService();
            CreateView(head, leftController, rightController);
            BindView();

            while (!m_cameraService.IsReady())
            {
                ShowStatus("Waiting for camera...");
                yield return null;
            }

            var texture = m_cameraService.Camera.GetTexture();
            var resolution = m_cameraService.Camera.CurrentResolution;
            m_view.InitializeCamera(texture, resolution);
            m_cameraService.LogInputConfiguration(texture, m_overlayFlipX, m_overlayFlipY);
            ShowStatus(
                $"Robot marker {m_robotMarkerId} + table marker {m_tableMarkerId}\n" +
                $"Samples: {m_sessionService.SampleCount}{m_sessionService.LastJsonSaveStatusSuffix}");
        }

        private void Update()
        {
            if (m_view != null && m_cameraService != null)
            {
                UpdateScene();
            }
        }

        private void OnDestroy()
        {
            UnbindView();
            m_detectionWorker?.Dispose();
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

        #endregion

        #region View Wiring

        private void BindView()
        {
            m_view.SaveRequested += BeginSaveCurrentSample;
            m_view.RemoveRecentRequested += RemoveRecentSample;
            m_view.StatusRequested += ShowStatus;
        }

        private void UnbindView()
        {
            if (m_view == null)
            {
                return;
            }

            m_view.SaveRequested -= BeginSaveCurrentSample;
            m_view.RemoveRecentRequested -= RemoveRecentSample;
            m_view.StatusRequested -= ShowStatus;
        }

        private bool BeginSaveCurrentSample()
        {
            if (!m_cameraService.IsReady())
            {
                ShowStatus("Camera not ready to save");
                return false;
            }

            if (!m_markerService.TryCapture(
                    m_cameraService.Camera,
                    true,
                    out var input,
                    out var error))
            {
                ShowStatus(error);
                return false;
            }

            var accepted = m_detectionWorker.TrySubmitSave(input);
            if (accepted)
            {
                ShowStatus($"Samples: {m_sessionService.SampleCount}");
            }

            return accepted;
        }

        private void CompleteSave(RobotMarkerCalibrationDetectionResult result)
        {
            ApplyDetectionResult(result, false);
            if (!result.succeeded ||
                result.robotObservation == null ||
                result.tableObservation == null)
            {
                ShowStatus(m_markerService.BuildFailureStatus(m_sessionService.SampleCount));
                m_view.CompleteSaving(false);
                return;
            }

            m_view.CompleteSaving(SaveCapturedSample());
        }

        private void ShowStatus(string message)
        {
            m_view?.SetStatus(message);
            if (m_lastStatusMessage == message)
            {
                return;
            }

            Debug.Log($"RobotMarkerCalibration status: {message}");
            m_lastStatusMessage = message;
        }

        #endregion

        #region Service Setup

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            Debug.Log(
                $"RobotMarkerCalibration selected robot profile '{m_robotProfile.robot_id}': " +
                $"qpos={m_robotProfile.qpos_streaming_relative_path}, " +
                $"urdf={m_robotProfile.urdf_streaming_relative_path}, " +
                $"ee={m_robotProfile.robot_marker_transform_name}");
        }

        private void CreateCameraService()
        {
            m_cameraService = new RobotMarkerCalibrationCameraService(
                m_cameraAccess,
                m_requestedResolution,
                m_maxFramerate);
            m_cameraAccess = m_cameraService.Camera;
        }

        private void CreateSessionService()
        {
            m_sessionService = new RobotMarkerCalibrationSessionService(
                Application.persistentDataPath,
                m_robotProfile.robot_marker_capture_directory_name,
                m_tableMarkerToRobotMarkerOutputFileName,
                m_arucoDictionary,
                m_robotMarkerId,
                m_robotMarkerSizeMeters,
                m_tableMarkerId,
                m_tableMarkerSizeMeters);
            m_pairService = new CalibrationPairService(
                Application.persistentDataPath,
                m_robotProfile,
                robotMarkerPoseFileName: m_tableMarkerToRobotMarkerOutputFileName);
        }

        private void CreateKinematicsService()
        {
            m_kinematicsService = new RobotMarkerCalibrationKinematicsService(
                Application.persistentDataPath,
                Application.streamingAssetsPath,
                m_robotProfile);
        }

        private void CreateMarkerService()
        {
            m_markerService = new RobotMarkerCalibrationMarkerService(
                m_arucoDictionary,
                m_robotMarkerId,
                m_robotMarkerSizeMeters,
                m_tableMarkerId,
                m_tableMarkerSizeMeters,
                m_axisLengthMeters,
                m_performanceLogIntervalSeconds,
                m_debugImageSaveCount,
                m_debugImageSaveIntervalSeconds,
                m_sessionService.SessionDirectory);
            m_detectionWorker = new ArucoDetectionWorker<
                RobotMarkerCalibrationDetectionInput,
                RobotMarkerCalibrationDetectionResult>(m_markerService.Detect);
        }

        private void CreateView(
            Transform head,
            Transform leftController,
            Transform rightController)
        {
            m_view = new RobotMarkerCalibrationView(
                head,
                leftController,
                rightController,
                m_overlayLocalPosition,
                m_overlaySize,
                m_overlayScale,
                m_overlayFlipX,
                m_overlayFlipY,
                m_lineThickness,
                m_robotMarkerId,
                m_robotMarkerSizeMeters,
                m_tableMarkerId,
                m_tableMarkerSizeMeters,
                m_axisLengthMeters,
                m_hoverActivationSeconds,
                m_rayMaxDistance,
                m_saveButtonLocalPosition,
                m_robotBasePreviewAxisLengthMeters,
                m_showTcpMarkerAxisDiagnostic,
                m_detectedRobotMarkerAxisLengthMeters,
                m_inferredRightTcpAxisLengthMeters);
        }

        #endregion
    }
}
