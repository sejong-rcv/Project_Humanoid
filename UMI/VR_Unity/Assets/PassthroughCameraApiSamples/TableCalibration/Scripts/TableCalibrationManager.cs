// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Collections;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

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
        [SerializeField] private float m_performanceLogIntervalSeconds = 1f;

        private TableCalibrationView m_view;
        private TableCalibrationCameraService m_cameraService;
        private TableCalibrationMarkerService m_markerService;
        private TableCalibrationSessionService m_sessionService;
        private RobotProfile m_robotProfile;
        private CalibrationPairService m_pairService;
        private ArucoDetectionWorker<TableCalibrationDetectionInput, TableCalibrationDetectionResult>
            m_detectionWorker;
        private TableCalibrationMarkerObservation m_currentMarker;
        private ArucoDictionary m_currentDetectionDictionary;
        private float m_nextDetectionTime;
        private bool m_hasCurrentMarker;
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

        private void SubmitNormalDetection()
        {
            m_nextDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_detectionIntervalSeconds);
            if (m_detectionWorker.IsBusy)
            {
                return;
            }

            m_currentDetectionDictionary = m_markerService.Dictionary;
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
            TableCalibrationDetectionResult result,
            bool showDetectionStatus)
        {
            m_currentMarker = result.observation;
            m_hasCurrentMarker = result.succeeded;
            if (result.succeeded)
            {
                m_view.UpdateMarkerVisual(m_currentMarker, m_targetMarkerId, m_markerSizeMeters);
            }
            else
            {
                m_view.HideMarkerVisual();
            }

            if (showDetectionStatus &&
                !m_view.IsControlHoverActive &&
                !m_view.IsSaving)
            {
                ShowStatus(result.succeeded
                    ? $"Table marker {m_targetMarkerId}\n{m_currentDetectionDictionary}\nSamples: {m_sessionService.SampleCount}"
                    : m_markerService.BuildFailureStatus(m_sessionService.SampleCount));
            }

            m_markerService.LogDetectionPerformance(result);
            m_markerService.LogDetectionDiagnostic(m_cameraService.Camera, result);
        }

        private void UpdateRawCameraPreview()
        {
            var cameraReady = m_cameraService.IsReady();
            var previewRequested = m_view.PollPreviewInput(cameraReady);
            var resolution = cameraReady
                ? m_cameraService.Camera.CurrentResolution
                : Vector2Int.zero;
            var texture = cameraReady && m_view.RequiresCameraTexture
                ? m_cameraService.Camera.GetTexture()
                : null;
            var fieldOfView = cameraReady && previewRequested
                ? m_cameraService.CurrentFieldOfView()
                : Vector2.zero;
            m_view.UpdateRawCameraPreview(texture, resolution, fieldOfView, cameraReady);
        }

        private void ShowStatus(string message)
        {
            m_view?.SetStatus(message);
            if (m_lastStatusMessage == message)
            {
                return;
            }

            Debug.Log($"TableCalibration status: {message}");
            m_lastStatusMessage = message;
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

            CreateServices();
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
            ShowStatus($"Table marker ID {m_targetMarkerId}\nSamples: 0");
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
            Debug.Log("TableCalibration disabled OVRManager.AllowRecenter for calibration stability.");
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

        private void CompleteSave(TableCalibrationDetectionResult result)
        {
            ApplyDetectionResult(result, false);
            if (!result.succeeded || result.observation == null)
            {
                ShowStatus(m_markerService.BuildFailureStatus(m_sessionService.SampleCount));
                m_view.CompleteSaving(false);
                return;
            }

            var save = m_sessionService.SaveCurrentSample(result.observation);
            var pair = save.saved && !m_robotProfile.use_table_marker_only_placement
                ? m_pairService.RefreshFromTableSession(save.sessionDirectory)
                : default;
            if (save.saved)
            {
                UpdateRobotBaseVisual(
                    result.observation.vrTableMarker,
                    save.sampleCount);
                ShowStatus($"Samples: {save.sampleCount}");
                if (!string.IsNullOrEmpty(pair.status))
                {
                    Debug.Log($"TableCalibration {AppendPairStatus(save.status, pair)}");
                }
            }
            else
            {
                ShowStatus(AppendPairStatus(save.status, pair));
            }
            m_view.CompleteSaving(save.saved);
        }

        private bool RemoveRecentSample()
        {
            var remove = m_sessionService.RemoveRecentSample();
            var pair = remove.removed && !m_robotProfile.use_table_marker_only_placement
                ? remove.sampleCount > 0
                    ? m_pairService.RefreshFromTableSession(remove.sessionDirectory)
                    : m_pairService.InvalidateTableSession(remove.sessionDirectory)
                : default;
            if (remove.removed)
            {
                if (m_robotProfile.use_table_marker_only_placement)
                {
                    m_view.RemoveMostRecentRobotBaseVisual();
                }
            }
            ShowStatus(AppendPairStatus(remove.status, pair));
            return remove.removed;
        }

        private void UpdateRobotBaseVisual(
            TableCalibrationPose vrTableMarker,
            int sampleCount)
        {
            if (!m_robotProfile.use_table_marker_only_placement)
            {
                return;
            }

            var tableMarkerFrameCorrection = new TableCalibrationPose(
                Vector3.zero,
                m_robotProfile.TableMarkerFrameCorrection());
            var correctedVrTableMarker = TableCalibrationPose.Compose(
                vrTableMarker,
                tableMarkerFrameCorrection);
            var tableMarkerToRobotBase = new TableCalibrationPose(
                m_robotProfile.table_marker_to_robot_base_position_meters,
                m_robotProfile.TableMarkerToRobotBaseRotation());
            var vrRobotBase = TableCalibrationPose.Compose(
                correctedVrTableMarker,
                tableMarkerToRobotBase);
            m_view.AddRobotBaseVisual(vrRobotBase, sampleCount);
            Debug.Log(
                $"TableCalibration RobotBase preview: " +
                $"T_VR_RobotBase=(T_VR_TableMarkerDetected*R_TableMarkerCorrection)" +
                "*T_TableMarker_RobotBase, " +
                $"sample={sampleCount:D3}, " +
                $"position={vrRobotBase.position}, rotation={vrRobotBase.rotation}");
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

        #region Service Setup

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            Debug.Log(
                $"TableCalibration selected robot profile " +
                $"'{m_robotProfile.robot_id}'.");
        }

        private void CreateServices()
        {
            m_cameraService = new TableCalibrationCameraService(
                m_cameraAccess,
                m_requestedResolution,
                m_maxFramerate);
            m_cameraAccess = m_cameraService.Camera;
            m_markerService = new TableCalibrationMarkerService(
                m_arucoDictionary,
                m_targetMarkerId,
                m_markerSizeMeters,
                m_axisLengthMeters,
                m_performanceLogIntervalSeconds);
            m_detectionWorker =
                new ArucoDetectionWorker<TableCalibrationDetectionInput, TableCalibrationDetectionResult>(
                    m_markerService.Detect);
            m_sessionService = new TableCalibrationSessionService(
                Application.persistentDataPath,
                m_captureDirectoryName,
                m_meanVrTableMarkerOutputFileName,
                m_arucoDictionary,
                m_targetMarkerId,
                m_markerSizeMeters);
            m_pairService = new CalibrationPairService(
                Application.persistentDataPath,
                m_robotProfile,
                m_captureDirectoryName,
                m_meanVrTableMarkerOutputFileName);
        }

        private void CreateView(
            Transform head,
            Transform leftController,
            Transform rightController)
        {
            m_view = new TableCalibrationView(
                head,
                leftController,
                rightController,
                m_overlayLocalPosition,
                m_overlaySize,
                m_overlayScale,
                m_overlayFlipX,
                m_overlayFlipY,
                m_lineThickness,
                m_axisLengthMeters,
                m_hoverActivationSeconds,
                m_rayMaxDistance,
                m_saveButtonLocalPosition);
        }

        #endregion
    }
}
