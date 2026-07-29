// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Globalization;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using UnityEngine;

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
        [SerializeField] private float m_visualDetectionIntervalSeconds = 0.05f;
        [SerializeField] private Vector3 m_previewLocalPosition = new(0f, 0f, 1.1f);
        [SerializeField] private Vector2 m_previewSize = new(960f, 720f);
        [SerializeField] private float m_previewScale = 0.001f;
        [SerializeField] private Vector3 m_statusLocalPosition = new(-0.48f, 0.27f, 1.1f);

        private bool m_captureInProgress;
        private Coroutine m_clearStatusCoroutine;
        private Transform m_leftController;
        private Transform m_rightController;
        private UMICalibrationPose m_leftFirstCapturePose;
        private UMICalibrationPose m_rightFirstCapturePose;
        private bool m_hasLeftFirstCapturePose;
        private bool m_hasRightFirstCapturePose;
        private bool m_hasVisualMarker;
        private float m_nextVisualDetectionTime;

        private UMICalibrationView m_view;
        private UMICalibrationCameraService m_cameraService;
        private UMICalibrationMarkerService m_markerService;
        private UMICalibrationSessionService m_sessionService;

        #region Scene Flow

        private void UpdateScene()
        {
            UpdateRawCameraPreview();
            UpdateLiveMarkerDetection();
            UpdateIdleStatus();

            if (!m_captureInProgress)
            {
                m_view.PollSaveInput();
            }
        }

        private void UpdateRawCameraPreview()
        {
            var leftCamera = m_cameraService.LeftCamera;
            var previewRequested = m_view.PollPreviewInput();
            var cameraReady = previewRequested && m_cameraService.IsReady(leftCamera);
            m_view.UpdateRawCameraPreview(
                cameraReady ? leftCamera.GetTexture() : null,
                cameraReady ? leftCamera.CurrentResolution : Vector2Int.zero,
                cameraReady,
                m_hasVisualMarker);
        }

        private void UpdateLiveMarkerDetection()
        {
            if (Time.unscaledTime < m_nextVisualDetectionTime)
            {
                return;
            }

            m_nextVisualDetectionTime = Time.unscaledTime + Mathf.Max(0.01f, m_visualDetectionIntervalSeconds);
            UMICalibrationMarkerObservation observation = default;
            m_hasVisualMarker = m_cameraService.IsReady(m_cameraService.LeftCamera) &&
                                m_markerService.TryDetect(m_cameraService.LeftCamera, out observation);
            if (!m_hasVisualMarker)
            {
                m_view.HideMarkerVisual();
                return;
            }

            m_view.UpdateMarkerVisual(observation, m_markerId, m_markerSizeMeters, m_axisLengthMeters);
            UpdateRawCameraPreview();
        }

        private IEnumerator SaveCalibrationSample(TargetController targetController)
        {
            m_captureInProgress = true;
            m_targetController = targetController;
            m_sessionService.SelectTarget(targetController);
            ShowStatus("Saving...");

            while (!m_cameraService.IsReady(m_cameraService.LeftCamera) ||
                   !m_cameraService.IsReady(m_cameraService.RightCamera))
            {
                yield return null;
            }

            var controllerPose = ReadControllerPose(targetController);
            if (!controllerPose.valid)
            {
                ShowStatus($"{UMICalibrationSessionService.TargetControllerName(targetController)} pose invalid", 2f);
                m_captureInProgress = false;
                yield break;
            }

            var captureIndex = m_sessionService.NextCaptureIndex(targetController);
            var savedCount = 0;
            savedCount += TryAppendCameraSample(captureIndex, "left", m_cameraService.LeftCamera, targetController, controllerPose) ? 1 : 0;
            savedCount += TryAppendCameraSample(captureIndex, "right", m_cameraService.RightCamera, targetController, controllerPose) ? 1 : 0;

            if (savedCount > 0)
            {
                RememberFirstCapturePose(targetController, controllerPose);
                m_sessionService.WriteOutput(targetController);
                ShowStatus($"Saved\n#{captureIndex:D3}\n+{savedCount}", 2f);
                Debug.Log($"Saved UMICalibration capture #{captureIndex:D3}: detections={savedCount}, output={m_sessionService.OutputPath(targetController)}");
            }
            else
            {
                ShowStatus("Marker not found", 2f);
                Debug.LogWarning($"UMICalibration capture #{captureIndex:D3}: marker {m_markerId} not found in either camera.");
            }

            m_captureInProgress = false;
        }

        private bool TryAppendCameraSample(
            int captureIndex,
            string cameraLabel,
            PassthroughCameraAccess cameraAccess,
            TargetController targetController,
            UMICalibrationPose controllerPose)
        {
            if (!m_markerService.TryDetect(cameraAccess, out var observation))
            {
                return false;
            }

            m_sessionService.AppendSample(
                targetController,
                captureIndex,
                cameraLabel,
                controllerPose,
                observation,
                cameraAccess.Timestamp.ToString("O", CultureInfo.InvariantCulture));
            return true;
        }

        #endregion

        #region Unity Lifecycle

        private void Awake()
        {
            DisableRuntimeRecenter();
            CreateServices();
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            CreateView();
            BindView();
            if (m_view.HasStatus)
            {
                m_view.UpdateIdleStatus(BuildViewState());
            }
            Debug.Log($"UMICalibration output will be saved to: {m_sessionService.SessionDirectory}");
        }

        private void Update()
        {
            UpdateScene();
        }

        private void OnDestroy()
        {
            UnbindView();
        }

        #endregion

        #region View Wiring

        private void CreateView()
        {
            m_view = new UMICalibrationView(
                m_previewLocalPosition,
                m_previewSize,
                m_previewScale,
                m_statusLocalPosition);
        }

        private void BindView()
        {
            m_view.SaveRequested += OnSaveRequested;
        }

        private void UnbindView()
        {
            if (m_view != null)
            {
                m_view.SaveRequested -= OnSaveRequested;
            }
        }

        private void OnSaveRequested(TargetController targetController)
        {
            StartCoroutine(SaveCalibrationSample(targetController));
        }

        private void UpdateIdleStatus()
        {
            if (!m_view.HasStatus || m_captureInProgress || m_clearStatusCoroutine != null)
            {
                return;
            }

            m_view.UpdateIdleStatus(BuildViewState());
        }

        private UMICalibrationViewState BuildViewState()
        {
            m_leftController ??= GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController ??= GameObject.Find("RightControllerAnchor")?.transform;
            return new UMICalibrationViewState(
                m_sessionService.SampleCount(m_targetController),
                m_leftController,
                m_rightController,
                m_leftFirstCapturePose,
                m_rightFirstCapturePose,
                m_hasLeftFirstCapturePose,
                m_hasRightFirstCapturePose);
        }

        private void ShowStatus(string message, float clearAfterSeconds = 0f)
        {
            if (!m_view.HasStatus)
            {
                return;
            }

            m_view.SetStatus(message);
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
            m_view.UpdateIdleStatus(BuildViewState());
            m_clearStatusCoroutine = null;
        }

        #endregion

        #region Service Setup

        private void CreateServices()
        {
            m_cameraService = new UMICalibrationCameraService(
                m_leftCameraAccess,
                m_rightCameraAccess,
                m_requestedResolution,
                m_maxFramerate);
            m_leftCameraAccess = m_cameraService.LeftCamera;
            m_rightCameraAccess = m_cameraService.RightCamera;
            m_markerService = new UMICalibrationMarkerService(
                m_arucoDictionary,
                m_markerId,
                m_markerSizeMeters,
                m_axisLengthMeters);

            var sessionId = DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
            m_sessionService = new UMICalibrationSessionService(
                sessionId,
                Application.persistentDataPath,
                m_captureDirectoryName,
                m_arucoDictionary,
                m_markerId,
                m_markerSizeMeters,
                m_targetController);
        }

        private static UMICalibrationPose ReadControllerPose(TargetController targetController)
        {
            var objectName = targetController == TargetController.Left ? "LeftControllerAnchor" : "RightControllerAnchor";
            var controller = GameObject.Find(objectName);
            return controller == null
                ? UMICalibrationPose.Invalid
                : new UMICalibrationPose(controller.transform.position, controller.transform.rotation);
        }

        private void RememberFirstCapturePose(TargetController targetController, UMICalibrationPose controllerPose)
        {
            if (targetController == TargetController.Left)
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

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("UMICalibration disabled OVRManager.AllowRecenter for calibration stability.");
        }

        #endregion

        internal enum TargetController
        {
            Left,
            Right
        }
    }
}
