// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Collections;
using Meta.XR;
using Meta.XR.Samples;
using UnityEngine;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    [MetaCodeSample("PassthroughCameraApiSamples-RealTrajectorySend")]
    public class RealTrajectorySendManager : MonoBehaviour
    {
        [SerializeField] private string m_robotMarkerCaptureDirectoryName = "RobotMarkerCalibrationCaptures";
        [SerializeField] private string m_tableCalibrationCaptureDirectoryName = "TableCalibrationCaptures";
        [SerializeField] private string m_tableMarkerToRobotMarkerSessionFileName = "T_TableMarker_RobotMarker.json";
        [SerializeField] private string m_meanVrTableMarkerSessionFileName = "T_VR_TableMarker.json";
        [SerializeField] private string m_robotQposStreamingRelativePath = "RobotMarkerCalibrationInputs/robot_qpos.json";
        [SerializeField] private string m_robotUrdfStreamingRelativePath = "Robots/my_yor/rcv_yor.urdf";
        [SerializeField] private GameObject m_robotPrefab;
        [SerializeField] private Transform m_robotRoot;
        [SerializeField] private string m_robotRootName = "rcv_yor";
        [SerializeField] private string m_robotBaseTransformName = "root";
        [SerializeField] private string m_robotMarkerTransformName = "right_tcp";
        [SerializeField] private Vector3 m_robotRootEulerCorrectionDegrees = Vector3.zero;
        [SerializeField] private float m_robotScale = 1f;
        [SerializeField] private bool m_useTeleportRoot = true;
        [SerializeField] private bool m_freezeRobotPhysics = true;
        [SerializeField] private bool m_disableArticulationSimulationAfterQpos = true;
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(320, 240);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private float m_axisLengthMeters = 0.18f;
        [SerializeField] private string m_poseDebugLogDirectoryName = "RobotPlacementLogs";
        [SerializeField] private string m_tableMarkerToRobotBaseInputFileName = "T_TableMarker_RobotBase.json";
        [SerializeField] private string m_vrRobotBaseInputFileName = "T_VR_RobotBase.json";
        [SerializeField] private Vector3 m_statusLocalPosition = new(-0.48f, 0.27f, 1.1f);
        [SerializeField] private string m_umiCalibrationDirectoryName = "UMICalibrationCaptures";
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private bool m_zmqSendImage = true;
        [SerializeField] private bool m_zmqSendRgb = true;
        [SerializeField] private bool m_zmqImageFlipV = true;
        [SerializeField] private Vector3 m_rawPreviewLocalPosition = new(0.34f, 0.2f, 1.1f);
        [SerializeField] private Vector2 m_rawPreviewSize = new(320f, 240f);
        [SerializeField] private float m_rawPreviewScale = 0.00065f;
        [SerializeField] private bool m_showControllerRawAxes = true;
        [SerializeField] private bool m_showControllerTcpAxes = true;

        private RealTrajectorySendView m_view;
        private RealTrajectorySendCameraService m_cameraService;
        private RealTrajectorySendPlacementService m_placementService;
        private RealTrajectorySendControllerPoseService m_controllerPoseService;
        private RealTrajectorySendPublisherService m_publisherService;
        private Transform m_leftController;
        private Transform m_rightController;
        private Transform m_trackingSpace;
        private Transform m_head;
        private RobotProfile m_robotProfile = RobotProfile.Default();

        #region Scene Flow

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            yield return RobotProfileService.LoadSelected(ApplyRobotProfile);
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
            m_trackingSpace = GameObject.Find("TrackingSpace")?.transform ??
                              m_leftController?.parent ??
                              m_rightController?.parent;
            CreateServices();
            m_controllerPoseService.LoadUmiControllerTcpCalibrations();
            m_cameraService.Initialize();
            m_cameraAccess = m_cameraService.Camera;
            m_view.CreateRawCameraPreview();
            StartCoroutine(m_view.InitializeRawCameraPreview(m_cameraService.Camera));
            SetStatus("Loading robot placement inputs...");

            yield return m_placementService.PrepareRobot();
            if (!m_placementService.IsPrepared)
            {
                SetStatus(
                    "Robot placement failed\n" +
                    m_placementService.PreparationError);
                yield break;
            }

            if (m_placementService.TryLoadAndPlaceRobot())
            {
                ApplyCurrentPlacementPose();
                m_publisherService.Start();
                yield break;
            }

            SetStatus("Placement unavailable\n" + m_publisherService.BuildStatus());
        }

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            m_robotMarkerCaptureDirectoryName = m_robotProfile.robot_marker_capture_directory_name;
            m_robotQposStreamingRelativePath = m_robotProfile.qpos_streaming_relative_path;
            m_robotUrdfStreamingRelativePath = m_robotProfile.urdf_streaming_relative_path;
            m_robotRootName = m_robotProfile.robot_root_name;
            m_robotBaseTransformName = m_robotProfile.robot_base_transform_name;
            m_robotMarkerTransformName = m_robotProfile.robot_marker_transform_name;
            m_poseDebugLogDirectoryName = m_robotProfile.robot_placement_log_directory_name;
            Debug.Log(
                $"RealTrajectorySend selected robot profile '{m_robotProfile.robot_id}': " +
                $"root={m_robotRootName}, marker={m_robotMarkerTransformName}, qpos={m_robotQposStreamingRelativePath}, urdf={m_robotUrdfStreamingRelativePath}");
        }

        private void ApplyCurrentPlacementPose()
        {
            var vrTableMarker = m_placementService.CurrentVrTableMarker;
            var vrRobotBase = m_placementService.CurrentVrRobotBase;
            m_view.UpdateTableMarkerAxes(vrTableMarker.position, vrTableMarker.rotation);
            m_view.UpdateRobotEeAxes(
                m_placementService.LeftEeTransform,
                m_placementService.RightEeTransform);
            m_view.UpdateRobotBaseAxes(vrRobotBase.position, vrRobotBase.rotation);

            // Preserve the pre-bind "not sending" status update after placement.
            SetStatus(m_publisherService.BuildStatus(), false);
        }

        private void ApplyPublisherUpdate(PublisherUpdateResult result)
        {
            if (result.hasVisualization)
            {
                UpdateControllerAxes(result.visualization);
            }

            if (result.hasStatus)
            {
                m_view.SetStatus(result.status);
            }
        }

        private void UpdateControllerAxes(ControllerPoseVisualization visualization)
        {
            m_view.UpdateControllerRawAxes(
                visualization.hasLeftController,
                visualization.leftController.position,
                visualization.leftController.rotation,
                visualization.hasRightController,
                visualization.rightController.position,
                visualization.rightController.rotation);
            m_view.UpdateControllerTcpAxes(
                visualization.hasLeftTcp,
                visualization.leftTcp.position,
                visualization.leftTcp.rotation,
                visualization.hasRightTcp,
                visualization.rightTcp.position,
                visualization.rightTcp.rotation);
        }

        private void SetStatus(string message, bool log = true)
        {
            m_view?.SetStatus(message);
            if (log)
            {
                Debug.Log($"RobotPlacement status: {message}");
            }
        }

        #endregion

        #region Unity Lifecycle

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log("RobotPlacement disabled OVRManager.AllowRecenter for placement stability.");
        }

        private void Update()
        {
            if (m_publisherService != null)
            {
                ApplyPublisherUpdate(m_publisherService.Update());
            }
        }

        private void OnApplicationQuit()
        {
            m_publisherService?.Stop();
        }

        private void OnDisable()
        {
            m_publisherService?.Stop();
            m_view?.Disable();
        }

        private void OnDestroy()
        {
            m_publisherService?.Stop();
            m_view?.Cleanup();
        }

        #endregion

        #region Service Setup

        private void CreateServices()
        {
            m_view = new RealTrajectorySendView(
                m_head,
                m_statusLocalPosition,
                m_rawPreviewLocalPosition,
                m_rawPreviewSize,
                m_rawPreviewScale,
                m_axisLengthMeters,
                m_showControllerRawAxes,
                m_showControllerTcpAxes);
            m_cameraService = new RealTrajectorySendCameraService(
                m_cameraAccess,
                m_requestedResolution,
                m_maxFramerate);
            m_placementService = new RealTrajectorySendPlacementService(
                m_robotMarkerCaptureDirectoryName,
                m_tableCalibrationCaptureDirectoryName,
                m_tableMarkerToRobotMarkerSessionFileName,
                m_meanVrTableMarkerSessionFileName,
                m_robotQposStreamingRelativePath,
                m_robotUrdfStreamingRelativePath,
                m_robotPrefab,
                m_robotRoot,
                m_robotRootName,
                m_robotBaseTransformName,
                m_robotMarkerTransformName,
                m_robotRootEulerCorrectionDegrees,
                m_robotScale,
                m_useTeleportRoot,
                m_freezeRobotPhysics,
                m_disableArticulationSimulationAfterQpos,
                m_poseDebugLogDirectoryName,
                m_tableMarkerToRobotBaseInputFileName,
                m_vrRobotBaseInputFileName);
            m_controllerPoseService = new RealTrajectorySendControllerPoseService(
                m_leftController,
                m_rightController,
                m_trackingSpace,
                m_head,
                m_robotProfile,
                m_umiCalibrationDirectoryName);
            m_publisherService = new RealTrajectorySendPublisherService(
                m_cameraService,
                m_placementService,
                m_controllerPoseService,
                m_zmqBindAddress,
                m_zmqPublishRateHz,
                m_zmqSendImage,
                m_zmqSendRgb,
                m_zmqImageFlipV);
        }

        #endregion
    }
}
