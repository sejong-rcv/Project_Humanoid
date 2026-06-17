// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.ArucoDetection;
using Unity.Collections;
using UnityEngine;
using UnityEngine.Networking;

namespace PassthroughCameraSamples.RobotPlacement
{
    [MetaCodeSample("PassthroughCameraApiSamples-RobotPlacement")]
    public class RobotPlacementManager : MonoBehaviour
    {
        [SerializeField] private string m_robotMarkerCaptureDirectoryName = "RobotMarkerCalibrationCaptures";
        [SerializeField] private string m_baseCalibrationCaptureDirectoryName = "BaseCalibrationCaptures";
        [SerializeField] private string m_tableMarkerToRobotBaseSessionFileName = "T_TableMarker_RobotBase.json";
        [SerializeField] private string m_meanVrTableMarkerSessionFileName = "T_VR_TableMarker.json";
        [SerializeField] private string m_robotQposStreamingRelativePath = "RobotMarkerCalibrationInputs/robot_qpos.json";
        [SerializeField] private string m_robotBaseToRobotMarkerOutputRelativePath = "RobotMarkerCalibrationInputs/robot_base_to_robot_marker.json";
        [SerializeField] private GameObject m_robotPrefab;
        [SerializeField] private Transform m_robotRoot;
        [SerializeField] private string m_robotRootName = "rcv_yor";
        [SerializeField] private string m_robotBaseTransformName = "root";
        [SerializeField] private string m_robotMarkerTransformName = "right_tcp";
        [SerializeField] private bool m_exportRobotBaseToRobotMarker = true;
        [SerializeField] private Vector3 m_robotRootEulerCorrectionDegrees = Vector3.zero;
        [SerializeField] private float m_robotScale = 1f;
        [SerializeField] private bool m_useTeleportRoot = true;
        [SerializeField] private bool m_freezeRobotPhysics = true;
        [SerializeField] private bool m_holdQposWithJointDrives = true;
        [SerializeField] private bool m_disableArticulationSimulationAfterQpos = true;
        [SerializeField] private int m_qposSettleFixedUpdateCount = 8;
        [SerializeField] private float m_qposSettleTimeoutSeconds = 2f;
        [SerializeField] private float m_qposRevoluteToleranceDegrees = 1f;
        [SerializeField] private float m_qposPrismaticToleranceMeters = 0.001f;
        [SerializeField] private float m_holdJointStiffness = 400f;
        [SerializeField] private float m_holdJointDamping = 40f;
        [SerializeField] private float m_holdJointForceLimit = 870f;
        [SerializeField] private bool m_useLiveTableMarkerPlacement;
        [SerializeField] private PassthroughCameraAccess m_cameraAccess;
        [SerializeField] private Vector2Int m_requestedResolution = new(1280, 960);
        [SerializeField] private int m_maxFramerate = 30;
        [SerializeField] private ArucoDictionary m_arucoDictionary = ArucoDictionary.Dict6X6_100;
        [SerializeField] private int m_tableMarkerId = 1;
        [SerializeField] private float m_tableMarkerSizeMeters = 0.08f;
        [SerializeField] private float m_liveDetectionIntervalSeconds = 0.1f;
        [SerializeField] private float m_axisLengthMeters = 0.18f;
        [SerializeField] private Vector3 m_statusLocalPosition = new(0f, -0.35f, 1.2f);

        private readonly List<string> m_warnings = new();
        private TextMesh m_statusText;
        private Transform m_robotInstanceRoot;
        private Transform m_head;
        private PoseValue m_tableMarkerToRobotBase;
        private bool m_hasTableMarkerToRobotBase;
        private bool m_robotReady;
        private bool m_hasPlacedRobot;
        private float m_nextLiveDetectionTime;
        private float[] m_tableMarkerCorners;
        private float[] m_tableAxisPoints;
        private float[] m_tableMarkerPose;
        private Color32[] m_fullResolutionPixels;
        private LineRenderer[] m_robotBaseAxes;
        private string m_loadedQposText;
        private string m_loadedQposSource = "none";
        private readonly Dictionary<ArticulationBody, string> m_appliedQposBodies = new();

        private IEnumerator Start()
        {
            DisableRuntimeRecenter();
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            CreateStatusText();
            SetStatus("Loading robot placement inputs...");

            yield return LoadQposText();
            var qpos = ParseQpos(m_loadedQposText);
            if (!TryPrepareRobotRoot(out var rootStatus))
            {
                SetStatus(
                    "Robot placement failed\n" +
                    rootStatus + "\n" +
                    "Import URDF with Unity Robotics URDF Importer and set robot root");
                yield break;
            }

            var frozenBodyCount = ConfigureRobotPhysicsForPlacement();
            var appliedJointCount = ApplyQpos(qpos);
            var qposSettled = appliedJointCount == 0;
            if (appliedJointCount > 0)
            {
                yield return WaitForQposSettle(qpos);
                qposSettled = IsQposSettled(qpos, out var settleSummary);
                Debug.Log($"RobotPlacement qpos settle result: settled={qposSettled}, {settleSummary}");
                yield return null;
            }
            var disabledBodyCount = qposSettled ? DisableRobotArticulationSimulationAfterQpos() : 0;
            if (appliedJointCount > 0 && !qposSettled)
            {
                m_warnings.Add("qpos did not settle before timeout; articulation simulation left enabled");
                Debug.LogWarning("RobotPlacement qpos did not settle before timeout; leaving ArticulationBody simulation enabled so joint drives can continue toward qpos.");
            }

            var markerExportStatus = qposSettled
                ? ExportRobotBaseToRobotMarker()
                : "robot marker export: skipped because qpos did not settle";
            m_hasTableMarkerToRobotBase = TryLoadTableMarkerToRobotBase(out m_tableMarkerToRobotBase, out var tableMarkerToRobotBaseSource);
            m_robotReady = true;

            var qposStatus = qpos.Count == 0
                ? "qpos: empty/default zero"
                : $"qpos joints: {qpos.Count}, applied: {appliedJointCount}";

            if (TryLoadPlacementPose(out var vrRobotBase, out var placementSource))
            {
                PlaceRobotRoot(vrRobotBase);
                m_hasPlacedRobot = true;
                var visibleRendererCount = CountVisibleRenderers();
                LogRobotRenderers();
                CreateRobotBaseAxes(vrRobotBase);

                SetStatus(
                    $"Robot placed\n{placementSource}\n{qposStatus}\n" +
                    $"qpos source: {m_loadedQposSource}\n" +
                    $"renderers: {visibleRendererCount}\n" +
                    $"frozen bodies: {frozenBodyCount}\n" +
                    $"disabled bodies: {disabledBodyCount}\n" +
                    "live table: not used\n" +
                    $"{markerExportStatus}\n" +
                    $"root: {m_robotInstanceRoot.name}\n" +
                    $"warnings: {m_warnings.Count}");
                yield break;
            }

            if (m_useLiveTableMarkerPlacement && m_hasTableMarkerToRobotBase)
            {
                InitializeLiveTableMarkerPlacement();
                SetRobotVisible(false);
                SetStatus(
                    $"Robot marker prepared\n{qposStatus}\n" +
                    $"qpos source: {m_loadedQposSource}\n" +
                    $"{markerExportStatus}\n" +
                    $"frozen bodies: {frozenBodyCount}\n" +
                    $"disabled bodies: {disabledBodyCount}\n" +
                    $"live table: {tableMarkerToRobotBaseSource}\n" +
                    "placement: waiting for live table marker");
                yield break;
            }

            SetStatus(
                $"Robot marker prepared\n{qposStatus}\n" +
                $"qpos source: {m_loadedQposSource}\n" +
                $"{markerExportStatus}\n" +
                $"frozen bodies: {frozenBodyCount}\n" +
                $"disabled bodies: {disabledBodyCount}\n" +
                $"live table: {(m_hasTableMarkerToRobotBase ? "available but disabled" : "no TableMarker_to_RobotBase")}\n" +
                "placement: no saved VR RobotBase pose");
        }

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
            UpdateLiveTableMarkerPlacement();
        }

        private IEnumerator LoadQposText()
        {
            var streamingPath = CombineStreamingPath(Application.streamingAssetsPath, m_robotQposStreamingRelativePath);
            yield return LoadStreamingText(streamingPath, text =>
            {
                m_loadedQposText = text;
                m_loadedQposSource = $"streaming:{Path.GetFileName(streamingPath)}";
                Debug.Log($"RobotPlacement loaded qpos default: {streamingPath}");
            });
        }

        private bool TryPrepareRobotRoot(out string status)
        {
            status = string.Empty;
            if (m_robotRoot != null)
            {
                m_robotInstanceRoot = m_robotRoot;
                return true;
            }

            if (m_robotPrefab != null)
            {
                m_robotInstanceRoot = Instantiate(m_robotPrefab).transform;
                m_robotInstanceRoot.name = m_robotPrefab.name;
                return true;
            }

            if (!string.IsNullOrWhiteSpace(m_robotRootName))
            {
                var existing = GameObject.Find(m_robotRootName);
                if (existing != null)
                {
                    m_robotInstanceRoot = existing.transform;
                    return true;
                }
            }

            status = $"Robot root not found: {m_robotRootName}";
            return false;
        }

        private void PlaceRobotRoot(PoseValue vrRobotBase, bool logPlacement = true)
        {
            SetRobotVisible(true);
            var rotation = vrRobotBase.rotation * Quaternion.Euler(m_robotRootEulerCorrectionDegrees);
            m_robotInstanceRoot.localScale = Vector3.one * m_robotScale;
            var robotBase = ResolveRobotBaseTransform();

            if (m_useTeleportRoot &&
                robotBase != null &&
                robotBase.TryGetComponent<ArticulationBody>(out var robotBaseBody) &&
                robotBaseBody.enabled)
            {
                robotBaseBody.TeleportRoot(vrRobotBase.position, rotation);
            }
            else
            {
                PlaceInstanceRootFromBasePose(robotBase, new PoseValue(vrRobotBase.position, rotation));
            }

            if (logPlacement)
            {
                Debug.Log(
                    $"RobotPlacement placed RobotBase '{robotBase?.name ?? "<missing>"}' at " +
                    $"position={vrRobotBase.position}, rotation={rotation.eulerAngles}. " +
                    $"instanceRoot={m_robotInstanceRoot.name}");
            }
        }

        private int ConfigureRobotPhysicsForPlacement()
        {
            if (!m_freezeRobotPhysics || m_robotInstanceRoot == null)
            {
                return 0;
            }

            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.useGravity = false;
            }

            var robotBase = ResolveRobotBaseTransform();
            var robotBaseBody = robotBase != null ? robotBase.GetComponent<ArticulationBody>() : null;
            if (robotBaseBody != null)
            {
                robotBaseBody.immovable = true;
            }

            Debug.Log(
                $"RobotPlacement configured robot physics for AR placement: " +
                $"bodies={articulationBodies.Length}, robotBase={robotBase?.name ?? "<none>"}, " +
                $"gravity=false, robotBaseImmovable={robotBaseBody != null}");
            return articulationBodies.Length;
        }

        private void SetRobotVisible(bool visible)
        {
            if (m_robotInstanceRoot != null && m_robotInstanceRoot.gameObject.activeSelf != visible)
            {
                m_robotInstanceRoot.gameObject.SetActive(visible);
            }
        }

        private int DisableRobotArticulationSimulationAfterQpos()
        {
            if (!m_disableArticulationSimulationAfterQpos || m_robotInstanceRoot == null)
            {
                return 0;
            }

            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);
            foreach (var body in articulationBodies)
            {
                body.linearVelocity = Vector3.zero;
                body.angularVelocity = Vector3.zero;
                body.useGravity = false;
                body.enabled = false;
            }

            Physics.SyncTransforms();
            Debug.Log($"RobotPlacement disabled ArticulationBody simulation after qpos: bodies={articulationBodies.Length}");
            return articulationBodies.Length;
        }

        private Transform ResolveRobotBaseTransform()
        {
            if (m_robotInstanceRoot == null)
            {
                return null;
            }

            var robotBase = FindChildByName(m_robotInstanceRoot, m_robotBaseTransformName);
            if (robotBase == null)
            {
                var warning = $"robot base transform not found: {m_robotBaseTransformName}";
                if (!m_warnings.Contains(warning))
                {
                    m_warnings.Add(warning);
                }
                Debug.LogWarning($"RobotPlacement {warning}. Falling back to instance root '{m_robotInstanceRoot.name}'.");
                return m_robotInstanceRoot;
            }

            return robotBase;
        }

        private void PlaceInstanceRootFromBasePose(Transform robotBase, PoseValue desiredBasePose)
        {
            if (robotBase == null || robotBase == m_robotInstanceRoot)
            {
                m_robotInstanceRoot.SetPositionAndRotation(desiredBasePose.position, desiredBasePose.rotation);
                return;
            }

            var instancePose = new PoseValue(m_robotInstanceRoot.position, m_robotInstanceRoot.rotation);
            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var instanceToBase = Compose(Inverse(instancePose), basePose);
            var desiredInstance = Compose(desiredBasePose, Inverse(instanceToBase));
            m_robotInstanceRoot.SetPositionAndRotation(desiredInstance.position, desiredInstance.rotation);
        }

        private int CountVisibleRenderers()
        {
            if (m_robotInstanceRoot == null)
            {
                return 0;
            }

            return m_robotInstanceRoot
                .GetComponentsInChildren<Renderer>(true)
                .Count(robotRenderer => robotRenderer.enabled && robotRenderer.gameObject.activeInHierarchy);
        }

        private void LogRobotRenderers()
        {
            if (m_robotInstanceRoot == null)
            {
                return;
            }

            var renderers = m_robotInstanceRoot.GetComponentsInChildren<Renderer>(true);
            Debug.Log($"RobotPlacement renderer diagnostics: total={renderers.Length}, root={m_robotInstanceRoot.name}");

            foreach (var robotRenderer in renderers.Take(40))
            {
                var materialSummary = string.Join(
                    ", ",
                    robotRenderer.sharedMaterials.Select(material =>
                    {
                        if (material == null)
                        {
                            return "<null material>";
                        }

                        var shaderName = material.shader != null ? material.shader.name : "<null shader>";
                        return $"{material.name}/{shaderName}";
                    }));

                if (string.IsNullOrEmpty(materialSummary))
                {
                    materialSummary = "<no materials>";
                }

                Debug.Log(
                    "RobotPlacement renderer " +
                    $"path={GetHierarchyPath(robotRenderer.transform)}, " +
                    $"enabled={robotRenderer.enabled}, active={robotRenderer.gameObject.activeInHierarchy}, " +
                    $"boundsCenter={robotRenderer.bounds.center}, boundsSize={robotRenderer.bounds.size}, " +
                    $"materials={materialSummary}");
            }

            if (renderers.Length > 40)
            {
                Debug.Log($"RobotPlacement renderer diagnostics truncated: {renderers.Length - 40} more renderers");
            }
        }

        private static string GetHierarchyPath(Transform transform)
        {
            var names = new Stack<string>();
            var current = transform;
            while (current != null)
            {
                names.Push(current.name);
                current = current.parent;
            }

            return string.Join("/", names);
        }

        private int ApplyQpos(Dictionary<string, float> qpos)
        {
            if (m_robotInstanceRoot == null || qpos.Count == 0)
            {
                return 0;
            }

            m_appliedQposBodies.Clear();
            var qposNames = new HashSet<string>(qpos.Keys);
            var appliedNames = new HashSet<string>();
            var articulationBodies = m_robotInstanceRoot.GetComponentsInChildren<ArticulationBody>(true);

            foreach (var body in articulationBodies)
            {
                if (!TryResolveJointName(body, qposNames, out var jointName))
                {
                    continue;
                }

                var drive = body.xDrive;
                if (body.jointType == ArticulationJointType.RevoluteJoint)
                {
                    var radians = qpos[jointName];
                    SetJointState(body, radians);
                    drive.target = radians * Mathf.Rad2Deg;
                }
                else if (body.jointType == ArticulationJointType.PrismaticJoint)
                {
                    var meters = qpos[jointName];
                    SetJointState(body, meters);
                    drive.target = meters;
                }
                else
                {
                    continue;
                }

                if (m_holdQposWithJointDrives)
                {
                    drive.stiffness = m_holdJointStiffness;
                    drive.damping = m_holdJointDamping;
                    drive.forceLimit = m_holdJointForceLimit;
                }

                body.xDrive = drive;
                m_appliedQposBodies[body] = jointName;
                appliedNames.Add(jointName);
                Debug.Log(
                    $"RobotPlacement applied qpos joint={jointName}, body={GetHierarchyPath(body.transform)}, " +
                    $"value={qpos[jointName].ToString(CultureInfo.InvariantCulture)}, target={drive.target.ToString(CultureInfo.InvariantCulture)}");
            }

            foreach (var missingName in qposNames.Where(name => !appliedNames.Contains(name)).OrderBy(name => name))
            {
                m_warnings.Add($"qpos joint not found in imported robot: {missingName}");
                Debug.LogWarning($"RobotPlacement qpos joint not found in imported robot: {missingName}");
            }

            Physics.SyncTransforms();
            Debug.Log($"RobotPlacement applied qpos to {appliedNames.Count}/{qpos.Count} joints");
            return appliedNames.Count;
        }

        private IEnumerator WaitForQposSettle(Dictionary<string, float> qpos)
        {
            var settleCount = Mathf.Max(1, m_qposSettleFixedUpdateCount);
            for (var i = 0; i < settleCount; i++)
            {
                yield return new WaitForFixedUpdate();
            }

            var deadline = Time.realtimeSinceStartup + Mathf.Max(0f, m_qposSettleTimeoutSeconds);
            while (!IsQposSettled(qpos, out _) && Time.realtimeSinceStartup < deadline)
            {
                yield return new WaitForFixedUpdate();
            }
        }

        private bool IsQposSettled(Dictionary<string, float> qpos, out string summary)
        {
            var maxError = 0f;
            string maxErrorJoint = null;
            var checkedCount = 0;

            foreach (var pair in m_appliedQposBodies)
            {
                var body = pair.Key;
                var jointName = pair.Value;
                if (body == null || !qpos.TryGetValue(jointName, out var target))
                {
                    continue;
                }

                var actual = GetJointPosition(body);
                var error = Mathf.Abs(actual - target);
                var tolerance = body.jointType == ArticulationJointType.RevoluteJoint
                    ? Mathf.Max(0.01f, m_qposRevoluteToleranceDegrees) * Mathf.Deg2Rad
                    : Mathf.Max(0.00001f, m_qposPrismaticToleranceMeters);

                checkedCount++;
                if (error > maxError)
                {
                    maxError = error;
                    maxErrorJoint = jointName;
                }

                if (error > tolerance)
                {
                    summary =
                        $"checked={checkedCount}, maxErrorJoint={jointName}, " +
                        $"target={target.ToString(CultureInfo.InvariantCulture)}, " +
                        $"actual={actual.ToString(CultureInfo.InvariantCulture)}, " +
                        $"error={error.ToString(CultureInfo.InvariantCulture)}, " +
                        $"tolerance={tolerance.ToString(CultureInfo.InvariantCulture)}";
                    return false;
                }
            }

            summary =
                $"checked={checkedCount}, maxErrorJoint={maxErrorJoint ?? "<none>"}, " +
                $"maxError={maxError.ToString(CultureInfo.InvariantCulture)}";
            return checkedCount == m_appliedQposBodies.Count;
        }

        private static float GetJointPosition(ArticulationBody body)
        {
            var jointPosition = body.jointPosition;
            return jointPosition.dofCount > 0 ? jointPosition[0] : 0f;
        }

        private static void SetJointState(ArticulationBody body, float value)
        {
            body.jointPosition = new ArticulationReducedSpace(value, 0f, 0f);
            body.jointVelocity = new ArticulationReducedSpace(0f, 0f, 0f);
        }

        private string ExportRobotBaseToRobotMarker()
        {
            if (!m_exportRobotBaseToRobotMarker)
            {
                return "robot marker export: disabled";
            }

            if (m_robotInstanceRoot == null)
            {
                return "robot marker export: no root";
            }

            var robotBase = ResolveRobotBaseTransform();
            var robotMarker = FindChildByName(m_robotInstanceRoot, m_robotMarkerTransformName);
            if (robotMarker == null)
            {
                var warning = $"robot marker transform not found: {m_robotMarkerTransformName}";
                m_warnings.Add(warning);
                Debug.LogWarning($"RobotPlacement {warning}");
                return "robot marker export: missing";
            }

            var basePose = new PoseValue(robotBase.position, robotBase.rotation);
            var markerPose = new PoseValue(robotMarker.position, robotMarker.rotation);
            var robotBaseToRobotMarker = Compose(Inverse(basePose), markerPose);
            var path = Path.Combine(Application.persistentDataPath, m_robotBaseToRobotMarkerOutputRelativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(path));
            File.WriteAllText(path, JsonUtility.ToJson(PoseMetadata.From(robotBaseToRobotMarker), true));

            Debug.Log(
                $"RobotPlacement exported RobotBase_to_RobotMarker from '{m_robotMarkerTransformName}' to {path}. " +
                $"robotBase='{robotBase.name}', position={robotBaseToRobotMarker.position}, " +
                $"rotation={robotBaseToRobotMarker.rotation.eulerAngles}");
            return $"robot marker: {m_robotMarkerTransformName}";
        }

        private void InitializeLiveTableMarkerPlacement()
        {
            m_tableMarkerCorners = new float[ArucoNative.CornerFloatsPerMarker];
            m_tableAxisPoints = new float[ArucoNative.AxisPointFloatsPerMarker];
            m_tableMarkerPose = new float[ArucoNative.PoseFloatsPerMarker];
            m_cameraAccess = FindOrCreateCameraAccess(m_cameraAccess);
            Debug.Log("RobotPlacement live table marker placement enabled.");
        }

        private void UpdateLiveTableMarkerPlacement()
        {
            if (!m_useLiveTableMarkerPlacement ||
                !m_robotReady ||
                !m_hasTableMarkerToRobotBase ||
                m_cameraAccess == null ||
                Time.unscaledTime < m_nextLiveDetectionTime)
            {
                return;
            }

            m_nextLiveDetectionTime = Time.unscaledTime + Mathf.Max(0.02f, m_liveDetectionIntervalSeconds);
            if (!IsCameraReady(m_cameraAccess))
            {
                return;
            }

            var resolution = m_cameraAccess.CurrentResolution;
            var pixelCount = resolution.x * resolution.y;
            var pixels = CopyPixels(m_cameraAccess.GetColors(), pixelCount, ref m_fullResolutionPixels);
            var cameraMatrix = CameraMatrixFromIntrinsics(m_cameraAccess, resolution);
            if (!ArucoNative.TryDetectMarkerPose(
                    pixels,
                    resolution.x,
                    resolution.y,
                    m_arucoDictionary,
                    m_tableMarkerId,
                    m_tableMarkerSizeMeters,
                    cameraMatrix.fx,
                    cameraMatrix.fy,
                    cameraMatrix.cx,
                    cameraMatrix.cy,
                    m_axisLengthMeters,
                    m_tableMarkerCorners,
                    m_tableAxisPoints,
                    m_tableMarkerPose))
            {
                return;
            }

            var cameraPose = m_cameraAccess.GetCameraPose();
            var vrTableMarker = Compose(
                new PoseValue(cameraPose.position, cameraPose.rotation),
                new PoseValue(
                    new Vector3(m_tableMarkerPose[3], m_tableMarkerPose[4], m_tableMarkerPose[5]),
                    RotationFromRvec(m_tableMarkerPose[0], m_tableMarkerPose[1], m_tableMarkerPose[2])));
            var vrRobotBase = Compose(vrTableMarker, m_tableMarkerToRobotBase);

            PlaceRobotRoot(vrRobotBase, false);
            CreateRobotBaseAxes(vrRobotBase);
            if (!m_hasPlacedRobot)
            {
                m_hasPlacedRobot = true;
                SetStatus(
                    $"Robot placed from live table marker\n" +
                    $"marker id: {m_tableMarkerId}\n" +
                    $"root: {m_robotInstanceRoot.name}\n" +
                    $"warnings: {m_warnings.Count}");
            }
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

            var go = new GameObject("RobotPlacementCameraAccess");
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
            if (cameraAccess.enabled)
            {
                Debug.Log($"Using running {nameof(PassthroughCameraAccess)} with resolution {cameraAccess.CurrentResolution}.");
                return;
            }

            cameraAccess.CameraPosition = PassthroughCameraAccess.CameraPositionType.Left;
            cameraAccess.RequestedResolution = m_requestedResolution;
            cameraAccess.MaxFramerate = m_maxFramerate;
        }

        private static bool IsCameraReady(PassthroughCameraAccess cameraAccess)
        {
            return cameraAccess != null &&
                   cameraAccess.enabled &&
                   cameraAccess.GetTexture() != null &&
                   cameraAccess.CurrentResolution.x > 0 &&
                   cameraAccess.CurrentResolution.y > 0 &&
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

        private static Transform FindChildByName(Transform root, string name)
        {
            if (root == null || string.IsNullOrWhiteSpace(name))
            {
                return null;
            }

            foreach (var child in root.GetComponentsInChildren<Transform>(true))
            {
                if (child.name == name)
                {
                    return child;
                }
            }

            return null;
        }

        private static bool TryResolveJointName(ArticulationBody body, HashSet<string> qposNames, out string jointName)
        {
            if (qposNames.Contains(body.name))
            {
                jointName = body.name;
                return true;
            }

            var trimmedName = body.name.EndsWith("_vis", StringComparison.Ordinal)
                ? body.name.Substring(0, body.name.Length - 4)
                : body.name;
            if (qposNames.Contains(trimmedName))
            {
                jointName = trimmedName;
                return true;
            }

            if (TryResolveJointNameFromLinkName(trimmedName, qposNames, out jointName))
            {
                return true;
            }

            foreach (var component in body.GetComponents<Component>())
            {
                if (component == null || TryReadJointName(component, out var reflectedJointName) == false)
                {
                    continue;
                }

                if (qposNames.Contains(reflectedJointName))
                {
                    jointName = reflectedJointName;
                    return true;
                }
            }

            jointName = null;
            return false;
        }

        private static bool TryResolveJointNameFromLinkName(string linkName, HashSet<string> qposNames, out string jointName)
        {
            var match = Regex.Match(linkName, "^(?<side>left|right)_link(?<index>[1-6])$");
            if (match.Success)
            {
                var candidate = $"{match.Groups["side"].Value}_joint{match.Groups["index"].Value}";
                if (qposNames.Contains(candidate))
                {
                    jointName = candidate;
                    return true;
                }
            }

            jointName = null;
            return false;
        }

        private static bool TryReadJointName(Component component, out string jointName)
        {
            try
            {
                const BindingFlags Flags = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
                var type = component.GetType();
                var field = type.GetField("jointName", Flags);
                if (field?.GetValue(component) is string fieldValue && !string.IsNullOrWhiteSpace(fieldValue))
                {
                    jointName = fieldValue;
                    return true;
                }

                var property = type.GetProperty("jointName", Flags);
                if (property?.GetValue(component) is string propertyValue && !string.IsNullOrWhiteSpace(propertyValue))
                {
                    jointName = propertyValue;
                    return true;
                }
            }
            catch (Exception)
            {
            }

            jointName = null;
            return false;
        }

        private bool TryLoadPlacementPose(out PoseValue vrRobotBase, out string source)
        {
            vrRobotBase = new PoseValue(Vector3.zero, Quaternion.identity);
            source = string.Empty;

            if (!TryLoadLatestBaseCalibrationMeanTable(out var vrTable, out var basePath))
            {
                return false;
            }

            if (!TryLoadTableMarkerToRobotBase(out var tableMarkerToRobotBase, out var tableMarkerToRobotBasePath))
            {
                return false;
            }

            vrRobotBase = Compose(vrTable, tableMarkerToRobotBase);
            source =
                $"base: {Path.GetFileName(Path.GetDirectoryName(basePath))}\n" +
                $"table-base: {Path.GetFileName(tableMarkerToRobotBasePath)}";
            Debug.Log(
                $"RobotPlacement computed T_VR_RobotBase = T_VR_TableMarker * T_TableMarker_RobotBase. " +
                $"baseSession={basePath}, tableMarkerToRobotBase={tableMarkerToRobotBasePath}");
            return true;
        }

        private bool TryLoadTableMarkerToRobotBase(out PoseValue tableMarkerToRobotBase, out string path)
        {
            tableMarkerToRobotBase = new PoseValue(Vector3.zero, Quaternion.identity);
            var sessionDir = FindLatestSessionDirectory(m_robotMarkerCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDir))
            {
                path = Path.Combine(sessionDir, m_tableMarkerToRobotBaseSessionFileName);
                if (TryLoadPoseFile(path, out tableMarkerToRobotBase))
                {
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDir)
                ? null
                : Path.Combine(sessionDir, m_tableMarkerToRobotBaseSessionFileName);
            return false;
        }

        private bool TryLoadLatestBaseCalibrationMeanTable(out PoseValue vrTable, out string path)
        {
            vrTable = new PoseValue(Vector3.zero, Quaternion.identity);
            var sessionDir = FindLatestSessionDirectory(m_baseCalibrationCaptureDirectoryName);
            if (!string.IsNullOrEmpty(sessionDir))
            {
                var posePath = Path.Combine(sessionDir, m_meanVrTableMarkerSessionFileName);
                if (TryLoadPoseFile(posePath, out vrTable))
                {
                    path = posePath;
                    return true;
                }
            }

            path = string.IsNullOrEmpty(sessionDir)
                ? null
                : Path.Combine(sessionDir, m_meanVrTableMarkerSessionFileName);
            return false;
        }

        private bool TryLoadPoseFile(string path, out PoseValue pose)
        {
            pose = new PoseValue(Vector3.zero, Quaternion.identity);
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                return false;
            }

            try
            {
                var metadata = JsonUtility.FromJson<PoseMetadata>(File.ReadAllText(path));
                if (!metadata.HasRotation())
                {
                    Debug.LogWarning($"Pose file has no valid rotation: {path}");
                    return false;
                }

                pose = metadata.ToPoseValue();
                return true;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Failed to load pose file {path}: {e}");
                return false;
            }
        }

        private string FindLatestSessionDirectory(string directoryName)
        {
            var root = Path.Combine(Application.persistentDataPath, directoryName);
            if (!Directory.Exists(root))
            {
                return null;
            }

            return Directory.GetDirectories(root)
                .OrderByDescending(File.GetLastWriteTimeUtc)
                .FirstOrDefault();
        }

        private Dictionary<string, float> ParseQpos(string json)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                m_warnings.Add("qpos file missing; using zero for all joints");
                return qpos;
            }

            var qposMatch = Regex.Match(json, "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}", RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                m_warnings.Add("qpos object missing; using zero for all joints");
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

            Debug.Log($"RobotPlacement loaded qpos joints: {qpos.Count}");
            return qpos;
        }

        private void CreateRobotBaseAxes(PoseValue vrRobotBase)
        {
            m_robotBaseAxes ??= new[]
            {
                CreateAxis("RobotBase +X", Color.red),
                CreateAxis("RobotBase +Y", Color.green),
                CreateAxis("RobotBase +Z", Color.blue)
            };

            SetAxis(m_robotBaseAxes[0], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(m_robotBaseAxes[1], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(m_robotBaseAxes[2], vrRobotBase.position, vrRobotBase.position + vrRobotBase.rotation * Vector3.forward * m_axisLengthMeters);
        }

        private LineRenderer CreateAxis(string name, Color color)
        {
            var lineGo = new GameObject(name);
            var line = lineGo.AddComponent<LineRenderer>();
            line.material = CreateMaterial(color);
            line.widthMultiplier = 0.01f;
            line.useWorldSpace = true;
            line.positionCount = 2;
            return line;
        }

        private static void SetAxis(LineRenderer line, Vector3 start, Vector3 end)
        {
            if (line == null)
            {
                return;
            }

            line.positionCount = 2;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private void CreateStatusText()
        {
            var root = new GameObject("RobotPlacementStatus");
            if (m_head != null)
            {
                root.transform.SetParent(m_head, false);
                root.transform.localPosition = m_statusLocalPosition;
                root.transform.localRotation = Quaternion.identity;
            }
            else
            {
                root.transform.position = new Vector3(0f, 1.4f, 1.2f);
            }

            m_statusText = root.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.MiddleCenter;
            m_statusText.alignment = TextAlignment.Center;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.012f;
            m_statusText.color = Color.green;
        }

        private void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }

            Debug.Log($"RobotPlacement status: {message}");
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
                        m_warnings.Add($"failed to read: {path}");
                        Debug.LogWarning($"Failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }
            else
            {
                m_warnings.Add($"file not found: {path}");
            }

            onLoaded(text);
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }

        private static Material CreateMaterial(Color color)
        {
            var material = new Material(FindDefaultShader());
            material.color = color;
            return material;
        }

        private static Shader FindDefaultShader()
        {
            return Shader.Find("Standard") ??
                   Shader.Find("Universal Render Pipeline/Lit") ??
                   Shader.Find("Sprites/Default");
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
            return new PoseValue(position, NormalizeQuaternion(new Quaternion(quaternionSum.x, quaternionSum.y, quaternionSum.z, quaternionSum.w)));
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
                this.rotation = NormalizeQuaternion(rotation);
            }
        }

        [Serializable]
        private struct PoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(PoseValue value) => new()
            {
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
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
    }
}
