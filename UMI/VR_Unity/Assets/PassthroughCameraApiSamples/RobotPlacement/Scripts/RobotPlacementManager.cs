// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Collections;
using Meta.XR.Samples;
using UnityEngine;

namespace PassthroughCameraSamples.RobotPlacement
{
    [MetaCodeSample("PassthroughCameraApiSamples-RobotPlacement")]
    public class RobotPlacementManager : MonoBehaviour
    {
        [SerializeField] private string m_tableCalibrationCaptureDirectoryName =
            "TableCalibrationCaptures";
        [SerializeField] private string m_tableMarkerToRobotMarkerSessionFileName =
            "T_TableMarker_RobotMarker.json";
        [SerializeField] private string m_meanVrTableMarkerSessionFileName =
            "T_VR_TableMarker.json";
        [SerializeField] private GameObject m_robotPrefab;
        [SerializeField] private Transform m_robotRoot;
        [SerializeField] private Vector3 m_robotRootEulerCorrectionDegrees =
            Vector3.zero;
        [SerializeField] private float m_robotScale = 1f;
        [SerializeField] private bool m_useTeleportRoot = true;
        [SerializeField] private bool m_freezeRobotPhysics = true;
        [SerializeField] private bool m_disableArticulationSimulationAfterQpos = true;
        [SerializeField] private float m_axisLengthMeters = 0.18f;
        [SerializeField] private bool m_enableControllerPlacementAdjustment = true;
        [SerializeField] private float m_rotationAdjustDegreesPerSecond = 2f;
        [SerializeField] private float m_translationAdjustMetersPerSecond = 0.005f;
        [SerializeField] private Vector3 m_statusLocalPosition =
            new(0f, -0.35f, 1.2f);

        private RobotProfile m_robotProfile = RobotProfile.Default();
        private RobotPlacementService m_placementService;
        private RobotPlacementAdjustmentService m_adjustmentService;
        private RobotPlacementView m_view;
        private RobotPlacementPose m_initialPlacement;
        private PoseValue m_currentVrRobotBase;
        private bool m_hasInitialPlacement;

        #region Core Logic

        private void InitializePlacement()
        {
            if (!m_placementService.TryLoadInitialPlacement(
                    out m_initialPlacement,
                    out var error))
            {
                ShowFailure("Placement unavailable", error);
                return;
            }

            m_adjustmentService.Initialize(
                m_initialPlacement.originalVrRobotBase,
                m_initialPlacement.effectiveVrRobotBase);
            m_hasInitialPlacement = true;
            m_view.UpdateTableMarkerAxes(m_initialPlacement.vrTableMarker);
            if (!m_placementService.UsesTableMarkerOnlyPlacement)
            {
                m_view.UpdateRobotMarkerAxes(m_initialPlacement.vrRobotMarker);
            }
            ApplyPlacement(m_initialPlacement.effectiveVrRobotBase, true);
            RefreshStatus(true);
        }

        private void ProcessPlacementAdjustment()
        {
            var update = m_adjustmentService.Poll(m_initialPlacement.originalVrRobotBase);
            if (update.resetRequested)
            {
                var deleted = m_placementService.DeleteAdjusted(
                    m_initialPlacement.pair,
                    update.saveReason);
                if (deleted)
                {
                    ApplyPlacement(
                        m_initialPlacement.originalVrRobotBase,
                        false);
                }
                else
                {
                    m_adjustmentService.Initialize(
                        m_initialPlacement.originalVrRobotBase,
                        m_currentVrRobotBase);
                }
            }
            else
            {
                if (update.poseChanged)
                {
                    ApplyPlacement(update.pose, false);
                }

                if (update.saveRequested)
                {
                    m_placementService.SaveAdjusted(
                        m_initialPlacement.pair,
                        update.pose,
                        update.saveReason);
                }
            }

            if (update.poseChanged ||
                update.statusChanged ||
                update.saveRequested ||
                update.resetRequested)
            {
                RefreshStatus(false);
            }
        }

        private void ApplyPlacement(PoseValue vrRobotBase, bool logPlacement)
        {
            m_placementService.PlaceRobotBase(vrRobotBase, logPlacement);
            m_view.UpdateRobotBaseAxes(vrRobotBase);
            m_currentVrRobotBase = vrRobotBase;
        }

        private void RefreshStatus(bool log)
        {
            var message =
                "Robot placement ready\n" +
                $"Calibration: {m_placementService.CalibrationStatus}\n" +
                (m_placementService.UsesTableMarkerOnlyPlacement
                    ? "Table marker only placement\n"
                    : "Y: rotation/translation   X: axis   A/B: +/-   A+B: reset\n") +
                $"Adjustment: {m_adjustmentService.ModeName} " +
                $"{m_adjustmentService.AxisName}\n" +
                m_placementService.LastJsonSaveStatus;
            m_view.SetStatus(message);
            if (log)
            {
                Debug.Log($"RobotPlacement status: {message}");
            }
        }

        #endregion

        #region Scene Flow

        private void ShowLoading()
        {
            var message = "Loading robot placement inputs...";
            m_view.SetStatus(message);
            Debug.Log($"RobotPlacement status: {message}");
        }

        private void ShowFailure(string title, string error)
        {
            var message =
                $"{title}\n{error}\n" +
                $"Calibration: {m_placementService.CalibrationStatus}\n" +
                "Y: rotation/translation   X: axis   A/B: +/-   A+B: reset";
            m_view.SetStatus(message);
            Debug.LogWarning($"RobotPlacement status: {message}");
        }

        #endregion

        #region Unity Lifecycle

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            yield return RobotProfileService.LoadSelected(ApplyRobotProfile);
            CreateServicesAndView();
            ShowLoading();
            yield return m_placementService.PrepareRobot();
            if (!m_placementService.IsPrepared)
            {
                ShowFailure(
                    "Robot placement failed",
                    m_placementService.PreparationError);
                yield break;
            }

            InitializePlacement();
        }

        private void Update()
        {
            if (m_hasInitialPlacement &&
                !m_placementService.UsesTableMarkerOnlyPlacement)
            {
                ProcessPlacementAdjustment();
            }
        }

        #endregion

        #region Service Setup

        private void ApplyRobotProfile(RobotProfile profile)
        {
            m_robotProfile = profile ?? RobotProfile.Default();
            Debug.Log(
                $"RobotPlacement selected profile '{m_robotProfile.robot_id}': " +
                $"root={m_robotProfile.robot_root_name}, " +
                $"base={m_robotProfile.robot_base_transform_name}, " +
                $"marker={m_robotProfile.robot_marker_transform_name}, " +
                $"qpos={m_robotProfile.qpos_streaming_relative_path}, " +
                $"urdf={m_robotProfile.urdf_streaming_relative_path}, " +
                $"output={m_robotProfile.robot_placement_log_directory_name}");
        }

        private void CreateServicesAndView()
        {
            var head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_view = new RobotPlacementView(
                head,
                m_statusLocalPosition,
                m_axisLengthMeters);
            m_placementService = new RobotPlacementService(
                m_robotProfile,
                m_robotPrefab,
                m_robotRoot,
                m_tableCalibrationCaptureDirectoryName,
                m_tableMarkerToRobotMarkerSessionFileName,
                m_meanVrTableMarkerSessionFileName,
                m_robotRootEulerCorrectionDegrees,
                m_robotScale,
                m_useTeleportRoot,
                m_freezeRobotPhysics,
                m_disableArticulationSimulationAfterQpos);
            m_adjustmentService = new RobotPlacementAdjustmentService(
                m_enableControllerPlacementAdjustment,
                m_rotationAdjustDegreesPerSecond,
                m_translationAdjustMetersPerSecond);
        }

        private static void DisableRuntimeRecenter()
        {
            if (OVRManager.instance == null)
            {
                return;
            }

            OVRManager.instance.AllowRecenter = false;
            Debug.Log(
                "RobotPlacement disabled OVRManager.AllowRecenter " +
                "for placement stability.");
        }

        #endregion
    }
}
