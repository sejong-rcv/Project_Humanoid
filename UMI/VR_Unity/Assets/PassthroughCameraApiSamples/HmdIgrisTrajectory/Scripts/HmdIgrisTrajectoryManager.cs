using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using Meta.XR;
using Meta.XR.Samples;
using PassthroughCameraSamples.RealTrajectorySend;
using UnityEngine;
using UnityEngine.Networking;
using UnityEngine.UI;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    [MetaCodeSample("PassthroughCameraApiSamples-HmdIgrisTrajectory")]
    public sealed class HmdIgrisTrajectoryManager : MonoBehaviour
    {
        private const string RobotId = "igris_c";
        private const float HoverSeconds = 3f;
        private const float RayDistanceMeters = 5f;
        private const int RobotPreviewLayer = 29;
        private const int RobotPreviewOverlayLayer = 28;
        private const float EeAxisLengthMeters = 0.14f;

        [SerializeField] private TextAsset m_jointTrajectoryAsset;
        [SerializeField] private float m_pelvisWorldHeightMeters = 0.86f;
        [SerializeField] private string m_zmqBindAddress = "tcp://*:5557";
        [SerializeField] private float m_zmqPublishRateHz = 30f;
        [SerializeField] private string m_ikQposBindAddress = "tcp://*:5558";

        private Transform m_head;
        private Transform m_leftController;
        private Transform m_rightController;
        private Transform m_robotRoot;
        private Transform m_robotBase;
        private Transform m_robotPelvis;
        private Transform m_robotHead;
        private Transform m_robotLeftWrist;
        private Transform m_robotRightWrist;
        private PoseValue m_rootToPelvis;
        private PoseValue m_zmqRobotBasePose;
        private bool m_ready;
        private PoseOnlyZmqPublisher m_publisher;
        private IgrisRealtimeIkReceiver m_ikReceiver;
        private IgrisJointTrajectoryPlayer m_trajectoryPlayer;
        private Collider m_playButtonCollider;
        private Renderer m_playButtonRenderer;
        private TextMesh m_playButtonText;
        private Collider m_updatePelvisButtonCollider;
        private Renderer m_updatePelvisButtonRenderer;
        private TextMesh m_updatePelvisButtonText;
        private TextMesh m_statusText;
        private Camera m_robotPreviewCamera;
        private RenderTexture m_robotPreviewTexture;
        private LineRenderer[] m_targetLeftControllerAxes;
        private LineRenderer[] m_targetRightControllerAxes;
        private LineRenderer[] m_robotLeftWristAxes;
        private LineRenderer[] m_robotRightWristAxes;
        private LineRenderer[] m_hmdAxes;
        private LineRenderer[] m_pelvisAxes;
        private LineRenderer[] m_leftControllerAxes;
        private LineRenderer[] m_rightControllerAxes;
        private TextMesh m_targetLeftControllerLabel;
        private TextMesh m_targetRightControllerLabel;
        private TextMesh m_hmdLabel;
        private TextMesh m_pelvisLabel;
        private float m_hoverStartedAt = -1f;
        private bool m_hoverConsumed;
        private float m_updatePelvisHoverStartedAt = -1f;
        private bool m_updatePelvisHoverConsumed;
        private float m_nextStatusUpdate;

        private IEnumerator Start()
        {
            if (OVRManager.instance != null)
            {
                OVRManager.instance.AllowRecenter = false;
            }

            ResolveRigTransforms();
            if (m_head == null || m_leftController == null || m_rightController == null)
            {
                Debug.LogError("HmdIgrisTrajectory: CenterEyeAnchor or controller anchors are missing.");
                yield break;
            }

            CreateHeadLockedUi();
            SetStatus("Loading IGRIS-C home pose...");

            RobotProfile profile = null;
            yield return RobotProfileService.LoadById(RobotId, loaded => profile = loaded);
            if (profile == null)
            {
                SetStatus("IGRIS-C profile not found");
                yield break;
            }

            string homeQposText = null;
            string urdfText = null;
            yield return LoadStreamingText(profile.qpos_streaming_relative_path, text => homeQposText = text);
            yield return LoadStreamingText(profile.urdf_streaming_relative_path, text => urdfText = text);
            var homeQpos = ParseQpos(homeQposText);
            if (homeQpos.Count == 0 || string.IsNullOrWhiteSpace(urdfText))
            {
                SetStatus("IGRIS-C home qpos or URDF is missing");
                yield break;
            }

            var robotPrefab = Resources.Load<GameObject>($"Robots/{RobotId}");
            if (robotPrefab == null)
            {
                SetStatus("Resources/Robots/igris_c prefab not found");
                yield break;
            }

            m_robotRoot = Instantiate(robotPrefab).transform;
            m_robotRoot.name = RobotId;
            DisableArticulationSimulation(m_robotRoot);
            if (!RobotUrdfFkApplier.TryApplyQposToLinkTransforms(
                    m_robotRoot,
                    urdfText,
                    homeQpos,
                    out _,
                    out var fkStatus))
            {
                SetStatus($"Home FK failed: {fkStatus}");
                yield break;
            }

            m_robotPelvis = FindChild(m_robotRoot, "pelvis");
            m_robotHead = FindChild(m_robotRoot, "head");
            m_robotLeftWrist = FindChild(m_robotRoot, "l_wrist_connector");
            m_robotRightWrist = FindChild(m_robotRoot, "r_wrist_connector");
            m_robotBase = FindChild(m_robotRoot, profile.robot_base_transform_name) ?? m_robotRoot;
            if (m_robotPelvis == null ||
                m_robotHead == null ||
                m_robotLeftWrist == null ||
                m_robotRightWrist == null)
            {
                SetStatus("IGRIS-C pelvis, head, or wrist connector link not found");
                yield break;
            }

            m_rootToPelvis = RelativePose(m_robotRoot, m_robotPelvis);
            PlaceRobotFromCurrentHmdPose();
            CreateRobotPreview();
            UpdateRobotPreviewCamera();

            m_trajectoryPlayer = new IgrisJointTrajectoryPlayer(m_robotRoot, urdfText, homeQpos);
            var trajectoryAsset = m_jointTrajectoryAsset != null
                ? m_jointTrajectoryAsset
                : Resources.Load<TextAsset>("Trajectories/teleop_0005");
            m_trajectoryPlayer.Load(trajectoryAsset);
            m_publisher = new PoseOnlyZmqPublisher(
                m_leftController,
                m_rightController,
                homeQpos,
                m_zmqBindAddress,
                m_zmqPublishRateHz);
            m_publisher.Start(out var publisherStatus);
            m_ikReceiver = new IgrisRealtimeIkReceiver(m_robotRoot, urdfText, m_ikQposBindAddress);
            m_ikReceiver.Start(out var ikStatus);
            m_ready = true;
            Debug.Log(
                $"HmdIgrisTrajectory ready: {fkStatus}, " +
                $"pelvis world Y={m_pelvisWorldHeightMeters:F3} m, " +
                $"robot base fixed, {publisherStatus}, {ikStatus}");
            UpdateStatusText();
        }

        private void Update()
        {
            UpdateHover();
            UpdatePelvisPlacementHover();
            var trajectoryWasPlaying = m_trajectoryPlayer?.IsPlaying == true;
            m_trajectoryPlayer?.Update();
            var trajectoryIsPlaying = m_trajectoryPlayer?.IsPlaying == true;
            m_ikReceiver?.Update(!trajectoryWasPlaying && !trajectoryIsPlaying);
        }

        private void LateUpdate()
        {
            if (!m_ready)
            {
                return;
            }

            UpdateRobotPreviewCamera();
            var hmdPose = new PoseValue(m_head.position, m_head.rotation);
            var visualization = ControllerPoseVisualization.Empty;
            m_publisher?.Update(m_zmqRobotBasePose, hmdPose, out visualization);
            UpdateControllerAxes(visualization);
            UpdateRobotPreviewAxes(visualization);
            if (Time.unscaledTime >= m_nextStatusUpdate)
            {
                m_nextStatusUpdate = Time.unscaledTime + 0.25f;
                UpdateStatusText();
            }
        }

        private void OnDisable()
        {
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
        }
        private void OnDestroy()
        {
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
            if (m_robotPreviewTexture != null)
            {
                m_robotPreviewTexture.Release();
                Destroy(m_robotPreviewTexture);
                m_robotPreviewTexture = null;
            }
        }
        private void OnApplicationQuit()
        {
            m_ikReceiver?.Dispose();
            m_publisher?.Dispose();
        }

        private void ResolveRigTransforms()
        {
            m_head = GameObject.Find("CenterEyeAnchor")?.transform;
            m_leftController = GameObject.Find("LeftControllerAnchor")?.transform;
            m_rightController = GameObject.Find("RightControllerAnchor")?.transform;
        }

        private void PlaceRobotFromCurrentHmdPose()
        {
            var worldPelvisRotation = Quaternion.Euler(0f, m_head.eulerAngles.y, 0f);
            var pelvisToHead = RelativePose(m_robotPelvis, m_robotHead);
            var worldPelvisPosition = m_head.position - worldPelvisRotation * pelvisToHead.position;
            worldPelvisPosition.y = m_pelvisWorldHeightMeters;
            var worldPelvis = new PoseValue(worldPelvisPosition, worldPelvisRotation);
            var worldRoot = PoseValue.Compose(worldPelvis, PoseValue.Inverse(m_rootToPelvis));
            m_robotRoot.SetPositionAndRotation(worldRoot.position, worldRoot.rotation);
            m_zmqRobotBasePose = new PoseValue(m_robotBase.position, m_robotBase.rotation);
        }

        private void CreateHeadLockedUi()
        {
            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = "PlayIgrisTrajectoryButton";
            button.transform.SetParent(m_head, false);
            button.transform.localPosition = new Vector3(0.30f, 0.10f, 0.80f);
            button.transform.localScale = new Vector3(0.22f, 0.065f, 0.012f);
            m_playButtonCollider = button.GetComponent<Collider>();
            m_playButtonRenderer = button.GetComponent<Renderer>();

            var label = new GameObject("PlayIgrisTrajectoryLabel");
            label.transform.SetParent(m_head, false);
            label.transform.localPosition = new Vector3(0.30f, 0.10f, 0.786f);
            label.transform.localScale = Vector3.one * 0.0035f;
            m_playButtonText = label.AddComponent<TextMesh>();
            m_playButtonText.anchor = TextAnchor.MiddleCenter;
            m_playButtonText.alignment = TextAlignment.Center;
            m_playButtonText.fontSize = 42;
            m_playButtonText.color = Color.white;

            var updatePelvisButton = GameObject.CreatePrimitive(PrimitiveType.Cube);
            updatePelvisButton.name = "UpdateIgrisPelvisButton";
            updatePelvisButton.transform.SetParent(m_head, false);
            updatePelvisButton.transform.localPosition = new Vector3(0.30f, 0.02f, 0.80f);
            updatePelvisButton.transform.localScale = new Vector3(0.22f, 0.065f, 0.012f);
            m_updatePelvisButtonCollider = updatePelvisButton.GetComponent<Collider>();
            m_updatePelvisButtonRenderer = updatePelvisButton.GetComponent<Renderer>();

            var updatePelvisLabel = new GameObject("UpdateIgrisPelvisLabel");
            updatePelvisLabel.transform.SetParent(m_head, false);
            updatePelvisLabel.transform.localPosition = new Vector3(0.30f, 0.02f, 0.786f);
            updatePelvisLabel.transform.localScale = Vector3.one * 0.0035f;
            m_updatePelvisButtonText = updatePelvisLabel.AddComponent<TextMesh>();
            m_updatePelvisButtonText.anchor = TextAnchor.MiddleCenter;
            m_updatePelvisButtonText.alignment = TextAlignment.Center;
            m_updatePelvisButtonText.fontSize = 42;
            m_updatePelvisButtonText.color = Color.white;

            var status = new GameObject("HmdIgrisTrajectoryStatus");
            status.transform.SetParent(m_head, false);
            status.transform.localPosition = new Vector3(-0.36f, 0.23f, 0.80f);
            status.transform.localScale = Vector3.one * 0.0027f;
            m_statusText = status.AddComponent<TextMesh>();
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 36;
            m_statusText.color = Color.white;
            SetButtonVisual(false, 0f);
            SetUpdatePelvisButtonVisual(false, 0f);
        }

        private void CreateRobotPreview()
        {
            SetLayerRecursively(m_robotRoot.gameObject, RobotPreviewLayer);
            if (Camera.main != null)
            {
                Camera.main.cullingMask |= 1 << RobotPreviewLayer;
                Camera.main.cullingMask &= ~(1 << RobotPreviewOverlayLayer);
            }

            m_robotPreviewTexture = new RenderTexture(600, 400, 24, RenderTextureFormat.ARGB32)
            {
                name = "IgrisRobotPreviewTexture"
            };
            m_robotPreviewTexture.Create();

            var cameraObject = new GameObject("IgrisRobotPreviewCamera");
            m_robotPreviewCamera = cameraObject.AddComponent<Camera>();
            m_robotPreviewCamera.stereoTargetEye = StereoTargetEyeMask.None;
            m_robotPreviewCamera.targetTexture = m_robotPreviewTexture;
            m_robotPreviewCamera.clearFlags = CameraClearFlags.SolidColor;
            m_robotPreviewCamera.backgroundColor = new Color(0.68f, 0.74f, 0.80f, 1f);
            m_robotPreviewCamera.fieldOfView = 55f;
            m_robotPreviewCamera.nearClipPlane = 0.05f;
            m_robotPreviewCamera.farClipPlane = 20f;
            m_robotPreviewCamera.allowHDR = false;
            m_robotPreviewCamera.allowMSAA = false;
            m_robotPreviewCamera.cullingMask =
                (1 << RobotPreviewLayer) |
                (1 << RobotPreviewOverlayLayer);

            var lightObject = new GameObject("IgrisRobotPreviewKeyLight");
            lightObject.transform.SetParent(cameraObject.transform, false);
            lightObject.transform.localPosition = Vector3.zero;
            lightObject.transform.localRotation = Quaternion.identity;
            var keyLight = lightObject.AddComponent<Light>();
            keyLight.type = LightType.Spot;
            keyLight.color = new Color(1f, 0.96f, 0.90f);
            keyLight.intensity = 4f;
            keyLight.range = 6f;
            keyLight.spotAngle = 90f;
            keyLight.innerSpotAngle = 55f;
            keyLight.shadows = LightShadows.None;
            keyLight.cullingMask = 1 << RobotPreviewLayer;

            var canvasObject = new GameObject("IgrisRobotPreviewCanvas");
            canvasObject.layer = 5;
            canvasObject.transform.SetParent(m_head, false);
            canvasObject.transform.localPosition = new Vector3(-0.03f, 0.21f, 0.78f);
            canvasObject.transform.localRotation = Quaternion.identity;
            canvasObject.transform.localScale = Vector3.one * 0.00055f;
            var canvas = canvasObject.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.overrideSorting = true;
            canvas.sortingOrder = 10;
            canvasObject.AddComponent<CanvasScaler>();
            var canvasRect = canvasObject.GetComponent<RectTransform>();
            canvasRect.sizeDelta = new Vector2(360f, 240f);

            var imageObject = new GameObject("IgrisRobotPreviewImage");
            imageObject.layer = 5;
            imageObject.transform.SetParent(canvasObject.transform, false);
            var imageRect = imageObject.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            var image = imageObject.AddComponent<RawImage>();
            image.raycastTarget = false;
            image.texture = m_robotPreviewTexture;

            m_targetLeftControllerAxes = CreatePoseAxes("TargetLeftController", RobotPreviewOverlayLayer);
            m_targetRightControllerAxes = CreatePoseAxes("TargetRightController", RobotPreviewOverlayLayer);
            m_robotLeftWristAxes = CreatePoseAxes("RobotLeftWrist", RobotPreviewLayer);
            m_robotRightWristAxes = CreatePoseAxes("RobotRightWrist", RobotPreviewLayer);
            m_hmdAxes = CreatePoseAxes("HMD", RobotPreviewOverlayLayer);
            m_pelvisAxes = CreatePoseAxes("Pelvis", RobotPreviewOverlayLayer);
            m_leftControllerAxes = CreatePoseAxes("LeftController", 0);
            m_rightControllerAxes = CreatePoseAxes("RightController", 0);
            m_targetLeftControllerLabel = CreateEeLabel(
                "TargetLeftControllerLabel",
                "TARGET L CTRL",
                new Color(1f, 0.15f, 0.8f));
            m_targetRightControllerLabel = CreateEeLabel(
                "TargetRightControllerLabel",
                "TARGET R CTRL",
                Color.cyan);
            m_hmdLabel = CreateEeLabel("HMDLabel", "HMD", Color.yellow);
            m_pelvisLabel = CreateEeLabel("PelvisLabel", "PELVIS", new Color(1f, 0.55f, 0.1f));
        }

        private static void SetLayerRecursively(GameObject root, int layer)
        {
            root.layer = layer;
            foreach (Transform child in root.transform)
            {
                SetLayerRecursively(child.gameObject, layer);
            }
        }

        private void UpdateRobotPreviewCamera()
        {
            if (m_robotPreviewCamera == null || m_robotPelvis == null || m_robotRoot == null)
            {
                return;
            }

            var robotRotation = m_robotRoot.rotation;
            var target = m_robotPelvis.position + robotRotation * new Vector3(0f, -0.14f, 0f);
            var cameraOffset = robotRotation * new Vector3(0.75f, 0.40f, 1.65f);
            var cameraPosition = target + cameraOffset;
            var up = robotRotation * Vector3.up;
            m_robotPreviewCamera.transform.SetPositionAndRotation(
                cameraPosition,
                Quaternion.LookRotation(target - cameraPosition, up));
        }

        private void UpdateControllerAxes(ControllerPoseVisualization visualization)
        {
            UpdatePoseAxes(
                m_leftControllerAxes,
                visualization.hasLeftController,
                visualization.leftController);
            UpdatePoseAxes(
                m_rightControllerAxes,
                visualization.hasRightController,
                visualization.rightController);
        }

        private void UpdateRobotPreviewAxes(ControllerPoseVisualization visualization)
        {
            UpdateEeAxes(m_hmdAxes, m_head);
            UpdateEeAxes(m_pelvisAxes, m_robotPelvis);
            UpdateEeAxes(m_robotLeftWristAxes, m_robotLeftWrist);
            UpdateEeAxes(m_robotRightWristAxes, m_robotRightWrist);
            UpdateEeLabel(m_hmdLabel, m_head);
            UpdateEeLabel(m_pelvisLabel, m_robotPelvis);

            UpdatePoseAxes(
                m_targetLeftControllerAxes,
                visualization.hasLeftController,
                visualization.leftController);
            UpdatePoseAxes(
                m_targetRightControllerAxes,
                visualization.hasRightController,
                visualization.rightController);
            UpdatePoseLabel(
                m_targetLeftControllerLabel,
                visualization.hasLeftController,
                visualization.leftController);
            UpdatePoseLabel(
                m_targetRightControllerLabel,
                visualization.hasRightController,
                visualization.rightController);
        }

        private static LineRenderer[] CreatePoseAxes(string name, int layer)
        {
            return new[]
            {
                CreatePoseAxis($"{name} +X", Color.red, layer),
                CreatePoseAxis($"{name} +Y", Color.green, layer),
                CreatePoseAxis($"{name} +Z", Color.blue, layer)
            };
        }

        private static LineRenderer CreatePoseAxis(string name, Color color, int layer)
        {
            var axisObject = new GameObject(name);
            axisObject.layer = layer;
            var line = axisObject.AddComponent<LineRenderer>();
            var shader = Shader.Find("Sprites/Default") ??
                         Shader.Find("Universal Render Pipeline/Unlit") ??
                         Shader.Find("Standard");
            line.material = new Material(shader) { color = color };
            line.startColor = color;
            line.endColor = color;
            line.widthMultiplier = 0.012f;
            line.useWorldSpace = true;
            line.positionCount = 0;
            return line;
        }

        private static TextMesh CreateEeLabel(string name, string text, Color color)
        {
            var labelObject = new GameObject(name);
            labelObject.layer = RobotPreviewOverlayLayer;
            var label = labelObject.AddComponent<TextMesh>();
            label.text = text;
            label.anchor = TextAnchor.MiddleCenter;
            label.alignment = TextAlignment.Center;
            label.fontSize = 48;
            label.characterSize = 0.006f;
            label.color = color;
            return label;
        }

        private static void UpdateEeAxes(LineRenderer[] axes, Transform ee)
        {
            UpdatePoseAxes(
                axes,
                ee != null,
                ee != null ? new PoseValue(ee.position, ee.rotation) : PoseValue.Identity);
        }

        private static void UpdatePoseAxes(LineRenderer[] axes, bool valid, PoseValue pose)
        {
            if (axes == null)
            {
                return;
            }

            foreach (var axis in axes)
            {
                axis.positionCount = valid ? 2 : 0;
            }

            if (!valid)
            {
                return;
            }

            axes[0].SetPosition(0, pose.position);
            axes[0].SetPosition(1, pose.position + pose.rotation * Vector3.right * EeAxisLengthMeters);
            axes[1].SetPosition(0, pose.position);
            axes[1].SetPosition(1, pose.position + pose.rotation * Vector3.up * EeAxisLengthMeters);
            axes[2].SetPosition(0, pose.position);
            axes[2].SetPosition(1, pose.position + pose.rotation * Vector3.forward * EeAxisLengthMeters);
        }

        private void UpdateEeLabel(TextMesh label, Transform ee)
        {
            UpdatePoseLabel(
                label,
                ee != null,
                ee != null ? new PoseValue(ee.position, ee.rotation) : PoseValue.Identity);
        }

        private void UpdatePoseLabel(TextMesh label, bool valid, PoseValue pose)
        {
            if (label == null)
            {
                return;
            }

            label.gameObject.SetActive(valid);
            if (!valid || m_robotPreviewCamera == null)
            {
                return;
            }

            label.transform.SetPositionAndRotation(
                pose.position + m_robotRoot.up * 0.08f,
                m_robotPreviewCamera.transform.rotation);
        }

        private void UpdateHover()
        {
            if (m_playButtonCollider == null)
            {
                return;
            }

            var leftHovering = IsHovering(m_leftController, m_playButtonCollider);
            var rightHovering = IsHovering(m_rightController, m_playButtonCollider);
            var hovering = leftHovering || rightHovering;
            if (!hovering)
            {
                m_hoverStartedAt = -1f;
                m_hoverConsumed = false;
                SetButtonVisual(false, 0f);
                return;
            }

            var clicked = leftHovering && OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger) ||
                          rightHovering && OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger);
            if (!m_hoverConsumed && clicked)
            {
                m_hoverConsumed = true;
                m_trajectoryPlayer?.Play();
                return;
            }

            if (m_hoverStartedAt < 0f)
            {
                m_hoverStartedAt = Time.unscaledTime;
            }

            var elapsed = Time.unscaledTime - m_hoverStartedAt;
            SetButtonVisual(true, elapsed);
            if (!m_hoverConsumed && elapsed >= HoverSeconds)
            {
                m_hoverConsumed = true;
                m_trajectoryPlayer?.Play();
            }
        }

        private void UpdatePelvisPlacementHover()
        {
            if (m_updatePelvisButtonCollider == null || !m_ready)
            {
                return;
            }

            var leftHovering = IsHovering(m_leftController, m_updatePelvisButtonCollider);
            var rightHovering = IsHovering(m_rightController, m_updatePelvisButtonCollider);
            var hovering = leftHovering || rightHovering;
            if (!hovering)
            {
                m_updatePelvisHoverStartedAt = -1f;
                m_updatePelvisHoverConsumed = false;
                SetUpdatePelvisButtonVisual(false, 0f);
                return;
            }

            var clicked = leftHovering && OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger) ||
                          rightHovering && OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger);
            if (!m_updatePelvisHoverConsumed && clicked)
            {
                UpdatePelvisPlacement();
                return;
            }

            if (m_updatePelvisHoverStartedAt < 0f)
            {
                m_updatePelvisHoverStartedAt = Time.unscaledTime;
            }

            var elapsed = Time.unscaledTime - m_updatePelvisHoverStartedAt;
            SetUpdatePelvisButtonVisual(true, elapsed);
            if (!m_updatePelvisHoverConsumed && elapsed >= HoverSeconds)
            {
                UpdatePelvisPlacement();
            }
        }

        private void UpdatePelvisPlacement()
        {
            m_updatePelvisHoverConsumed = true;
            PlaceRobotFromCurrentHmdPose();
            UpdateRobotPreviewCamera();
            Debug.Log(
                $"HmdIgrisTrajectory: pelvis updated from current HMD; " +
                $"robot base={FormatPose(m_zmqRobotBasePose)}");
        }

        private static bool IsHovering(Transform controller, Collider target)
        {
            return controller != null &&
                   Physics.Raycast(controller.position, controller.forward, out var hit, RayDistanceMeters) &&
                   hit.collider == target;
        }

        private void SetButtonVisual(bool hovering, float elapsed)
        {
            if (m_playButtonRenderer != null)
            {
                m_playButtonRenderer.material.color = hovering
                    ? Color.cyan
                    : new Color(0.10f, 0.18f, 0.26f);
            }

            if (m_playButtonText != null)
            {
                m_playButtonText.text = hovering
                    ? $"Play trajectory\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0"
                    : "Play trajectory";
            }
        }

        private void SetUpdatePelvisButtonVisual(bool hovering, float elapsed)
        {
            if (m_updatePelvisButtonRenderer != null)
            {
                m_updatePelvisButtonRenderer.material.color = hovering
                    ? Color.cyan
                    : new Color(0.10f, 0.18f, 0.26f);
            }

            if (m_updatePelvisButtonText != null)
            {
                m_updatePelvisButtonText.text = hovering
                    ? $"Update pelvis\n{Mathf.Min(elapsed, HoverSeconds):F1}/3.0"
                    : "Update pelvis";
            }
        }

        private void UpdateStatusText()
        {
            var publisher = m_publisher == null
                ? "ZMQ: not started"
                : $"ZMQ: {(m_publisher.IsReady ? "sending" : "off")} seq={m_publisher.Sequence}";
            var ik = m_ikReceiver?.Status ?? "IK qpos: not started";
            var publisherError = string.IsNullOrEmpty(m_publisher?.LastError)
                ? ""
                : $"\n{m_publisher.LastError}";
            SetStatus(
                $"IGRIS-C fixed placement: {(m_ready ? "on" : "loading")}\n" +
                $"{publisher}\n" +
                $"{ik}\n" +
                $"{m_trajectoryPlayer?.Status ?? "trajectory: loading"}" +
                publisherError,
                false);
        }

        private void SetStatus(string text, bool log = true)
        {
            if (m_statusText != null)
            {
                m_statusText.text = text;
            }

            if (log)
            {
                Debug.Log($"HmdIgrisTrajectory: {text}");
            }
        }

        private static PoseValue RelativePose(Transform parent, Transform child)
        {
            var inverseParentRotation = Quaternion.Inverse(parent.rotation);
            return new PoseValue(
                inverseParentRotation * (child.position - parent.position),
                inverseParentRotation * child.rotation);
        }

        private static Transform FindChild(Transform root, string name)
        {
            if (root == null)
            {
                return null;
            }

            if (root.name == name)
            {
                return root;
            }

            for (var i = 0; i < root.childCount; i++)
            {
                var found = FindChild(root.GetChild(i), name);
                if (found != null)
                {
                    return found;
                }
            }

            return null;
        }

        private static void DisableArticulationSimulation(Transform root)
        {
            foreach (var body in root.GetComponentsInChildren<ArticulationBody>(true))
            {
                body.linearVelocity = Vector3.zero;
                body.angularVelocity = Vector3.zero;
                body.useGravity = false;
                body.enabled = false;
            }
        }

        private static Dictionary<string, float> ParseQpos(string json)
        {
            var result = new Dictionary<string, float>();
            var qposMatch = Regex.Match(
                json ?? "",
                "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}",
                RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                return result;
            }

            foreach (Match match in Regex.Matches(
                         qposMatch.Groups["body"].Value,
                         "\"(?<name>[^\"]+)\"\\s*:\\s*(?<value>[-+0-9.eE]+)"))
            {
                if (float.TryParse(
                        match.Groups["value"].Value,
                        NumberStyles.Float,
                        CultureInfo.InvariantCulture,
                        out var value))
                {
                    result[match.Groups["name"].Value] = value;
                }
            }

            return result;
        }

        private static IEnumerator LoadStreamingText(string relativePath, Action<string> onLoaded)
        {
            var path = $"{Application.streamingAssetsPath.TrimEnd('/', '\\')}/{relativePath}";
            if (path.Contains("://") || path.StartsWith("jar:", StringComparison.Ordinal))
            {
                using var request = UnityWebRequest.Get(path);
                yield return request.SendWebRequest();
                onLoaded(request.result == UnityWebRequest.Result.Success ? request.downloadHandler.text : null);
                yield break;
            }

            onLoaded(File.Exists(path) ? File.ReadAllText(path) : null);
        }

        private static string FormatVector(Vector3 value) =>
            $"[{value.x:F4}, {value.y:F4}, {value.z:F4}]";

        private static string FormatPose(PoseValue value) =>
            $"p={FormatVector(value.position)}, q=[{value.rotation.x:F4}, {value.rotation.y:F4}, " +
            $"{value.rotation.z:F4}, {value.rotation.w:F4}]";
    }
}
