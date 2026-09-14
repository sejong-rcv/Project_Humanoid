// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using System;
using System.Collections.Generic;
using System.IO;
using Meta.XR.Samples;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.StartScene
{
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class StartSceneView : MonoBehaviour
    {
        private const int SceneHoverProgressSteps = 20;

        // room for extension:
        // support update funcs
        // fix bug where it seems to appear at a random offset
        // support remove

        // Convenience consts for clarity when using multiple debug panes.
        // But note that you can an arbitrary number of panes if you add them in the inspector.
        public const int DEBUG_PANE_CENTER = 0;
        public const int DEBUG_PANE_RIGHT = 1;
        public const int DEBUG_PANE_LEFT = 2;

        [SerializeField]
        private RectTransform m_buttonPrefab = null;

        [SerializeField]
        private RectTransform m_labelPrefab = null;

        [SerializeField]
        private RectTransform m_dividerPrefab = null;

        [SerializeField]
        private RectTransform m_radioPrefab = null;

        [SerializeField]
        private GameObject m_uiHelpersToInstantiate = null;

        [SerializeField]
        private Transform[] m_targetContentPanels = null;

        private bool[] m_reEnable;

        [SerializeField]
        private List<GameObject> m_toEnable = null;

        [SerializeField]
        private List<GameObject> m_toDisable = null;

        public static StartSceneView Instance;

        public delegate void OnClick();

        public delegate void OnToggleValueChange(Toggle t);

        public float ElementSpacing = 16.0f;
        public float MarginH = 16.0f;
        public float MarginV = 16.0f;
        private Vector2[] m_insertPositions;
        private List<RectTransform>[] m_insertedElements;
        private Vector3 m_menuOffset;
        private OVRCameraRig m_rig;
        private Transform m_centerEye;
        private Dictionary<string, ToggleGroup> m_radioGroups = new();
        private LaserPointer m_lp;
        private readonly RaycastHit[] m_sceneHoverHits = new RaycastHit[16];
        private readonly Dictionary<Collider, SceneHoverButton> m_sceneHoverButtons = new();
        private readonly Dictionary<int, SceneHoverButton> m_sceneHoverButtonsBySceneIndex = new();
        private readonly Dictionary<Collider, RobotHoverButton> m_robotHoverButtons = new();
        private readonly Dictionary<int, RobotHoverButton> m_robotHoverButtonsByIndex = new();
        private int m_sceneHoverLayerMask;
        private int m_robotHoverLayerMask;
        private SceneHoverButton m_displayedSceneHoverButton;
        private RobotHoverButton m_displayedRobotHoverButton;
        private Text m_footerLabel;
        private int m_displayedSceneHoverStep = -1;
        private int m_displayedRobotHoverStep = -1;

        [SerializeField]
        private bool m_followHead = true;
        private Vector3 m_headLocalOffset = new(0f, -0.15f, 4.0f);
        [SerializeField]
        private float m_headFollowSharpness = 18f;

        public void Awake()
        {
            Debug.Assert(Instance == null);
            Instance = this;
            m_menuOffset = transform.position;
            gameObject.SetActive(false);
            m_rig = FindFirstObjectByType<OVRCameraRig>();
            m_centerEye = ResolveHeadTransform();
            for (var i = 0; i < m_toEnable.Count; ++i)
            {
                m_toEnable[i].SetActive(false);
            }

            m_insertPositions = new Vector2[m_targetContentPanels.Length];
            for (var i = 0; i < m_insertPositions.Length; ++i)
            {
                m_insertPositions[i].x = MarginH;
                m_insertPositions[i].y = -MarginV;
            }

            m_insertedElements = new List<RectTransform>[m_targetContentPanels.Length];
            for (var i = 0; i < m_insertedElements.Length; ++i)
            {
                m_insertedElements[i] = new List<RectTransform>();
            }

            if (m_uiHelpersToInstantiate)
            {
                _ = Instantiate(m_uiHelpersToInstantiate);
            }

            m_lp = FindFirstObjectByType<LaserPointer>();
            if (!m_lp)
            {
                Debug.LogError("Debug UI requires use of a LaserPointer and will not function without it. " +
                            "Add one to your scene, or assign the UIHelpers prefab to the StartSceneView in the inspector.");
                return;
            }

            if (!m_toEnable.Contains(m_lp.gameObject))
            {
                m_toEnable.Add(m_lp.gameObject);
            }

            GetComponent<OVRRaycaster>().pointer = m_lp.gameObject;
            m_lp.gameObject.SetActive(false);
        }

        public void Show()
        {
            Relayout();
            gameObject.SetActive(true);
            if (m_followHead)
            {
                PositionAtHead(true);
            }
            else if (m_rig != null)
            {
                transform.position = m_rig.transform.TransformPoint(m_menuOffset);
                var newEulerRot = m_rig.transform.rotation.eulerAngles;
                newEulerRot.x = 0.0f;
                newEulerRot.z = 0.0f;
                transform.eulerAngles = newEulerRot;
            }

            if (m_reEnable == null || m_reEnable.Length < m_toDisable.Count) m_reEnable = new bool[m_toDisable.Count];
            m_reEnable.Initialize();
            var len = m_toDisable.Count;
            for (var i = 0; i < len; ++i)
            {
                if (m_toDisable[i])
                {
                    m_reEnable[i] = m_toDisable[i].activeSelf;
                    m_toDisable[i].SetActive(false);
                }
            }

            len = m_toEnable.Count;
            for (var i = 0; i < len; ++i)
            {
                m_toEnable[i].SetActive(true);
            }

            var numPanels = m_targetContentPanels.Length;
            for (var i = 0; i < numPanels; ++i)
            {
                m_targetContentPanels[i].gameObject.SetActive(m_insertedElements[i].Count > 0);
            }
        }

        private void LateUpdate()
        {
            if (m_followHead && gameObject.activeSelf)
            {
                PositionAtHead(false);
            }
        }

        private void PositionAtHead(bool instant)
        {
            var head = ResolveHeadTransform();
            if (head == null)
            {
                return;
            }

            var flatForward = Vector3.ProjectOnPlane(head.forward, Vector3.up);
            if (flatForward.sqrMagnitude < 0.0001f)
            {
                flatForward = Vector3.forward;
            }

            flatForward.Normalize();
            var targetPosition =
                head.position +
                head.right * m_headLocalOffset.x +
                Vector3.up * m_headLocalOffset.y +
                flatForward * m_headLocalOffset.z;
            var targetRotation = Quaternion.LookRotation(flatForward, Vector3.up);
            if (instant || m_headFollowSharpness <= 0f)
            {
                transform.SetPositionAndRotation(targetPosition, targetRotation);
                return;
            }

            var t = 1f - Mathf.Exp(-m_headFollowSharpness * Time.unscaledDeltaTime);
            transform.position = Vector3.Lerp(transform.position, targetPosition, t);
            transform.rotation = Quaternion.Slerp(transform.rotation, targetRotation, t);
        }

        private Transform ResolveHeadTransform()
        {
            if (m_centerEye != null)
            {
                return m_centerEye;
            }

            m_centerEye = Camera.main != null
                ? Camera.main.transform
                : GameObject.Find("CenterEyeAnchor")?.transform;
            return m_centerEye;
        }

        public void Hide()
        {
            gameObject.SetActive(false);

            for (var i = 0; i < m_reEnable.Length; ++i)
            {
                if (m_toDisable[i] && m_reEnable[i])
                {
                    m_toDisable[i].SetActive(true);
                }
            }

            var len = m_toEnable.Count;
            for (var i = 0; i < len; ++i)
            {
                m_toEnable[i].SetActive(false);
            }
        }

        // Currently a slow brute-force method that lays out every element.
        // As this is intended as a debug UI, it might be fine, but there are many simple optimizations we can make.
        private void StackedRelayout()
        {
            for (var panelIdx = 0; panelIdx < m_targetContentPanels.Length; ++panelIdx)
            {
                var canvasRect = m_targetContentPanels[panelIdx].GetComponent<RectTransform>();
                var elems = m_insertedElements[panelIdx];
                var elemCount = elems.Count;
                var x = MarginH;
                var y = -MarginV;
                var maxWidth = 0.0f;
                for (var elemIdx = 0; elemIdx < elemCount; ++elemIdx)
                {
                    var r = elems[elemIdx];
                    r.anchoredPosition = new Vector2(x, y);

                    y -= r.rect.height + ElementSpacing;

                    maxWidth = Mathf.Max(r.rect.width + 2 * MarginH, maxWidth);
                }

                canvasRect.SetSizeWithCurrentAnchors(RectTransform.Axis.Horizontal, maxWidth);
                canvasRect.SetSizeWithCurrentAnchors(RectTransform.Axis.Vertical, -y + MarginV);
            }
        }

        private void Relayout()
        {
            StackedRelayout();
        }

        private void AddRect(RectTransform r, int targetCanvas)
        {
            if (targetCanvas > m_targetContentPanels.Length)
            {
                Debug.LogError("Attempted to add debug panel to canvas " + targetCanvas + ", but only " +
                            m_targetContentPanels.Length +
                            " panels were provided. Fix in the inspector or pass a lower value for target canvas.");
                return;
            }

            r.transform.SetParent(m_targetContentPanels[targetCanvas], false);
            m_insertedElements[targetCanvas].Add(r);
            if (gameObject.activeInHierarchy)
            {
                Relayout();
            }
        }

        internal void BuildMenu(IReadOnlyList<RobotProfile> robotProfiles, string selectedRobotId,
            IReadOnlyList<Tuple<int, string>> scenes, Action<string> onRobotSelected,
            Action<int> onSceneSelected)
        {
            if (robotProfiles != null && robotProfiles.Count > 0)
            {
                _ = AddLabel("Robot", DEBUG_PANE_LEFT);
                for (var robotIndex = 0; robotIndex < robotProfiles.Count; ++robotIndex)
                {
                    var profile = robotProfiles[robotIndex];
                    var robotId = profile.robot_id;
                    var radio = AddRadio(
                        profile.DisplayName,
                        "RobotProfile",
                        toggle =>
                        {
                            if (toggle.isOn)
                            {
                                onRobotSelected?.Invoke(robotId);
                            }
                        },
                        DEBUG_PANE_LEFT);
                    var toggle = radio.GetComponentInChildren<Toggle>();
                    if (toggle != null)
                    {
                        toggle.isOn = robotId == selectedRobotId;
                    }

                    var collider = radio.gameObject.AddComponent<BoxCollider>();
                    collider.center = new Vector3(radio.rect.center.x, radio.rect.center.y, 0f);
                    collider.size = new Vector3(radio.rect.width, radio.rect.height, 1f);
                    m_robotHoverLayerMask |= 1 << radio.gameObject.layer;
                    var robotHoverButton = new RobotHoverButton(
                        robotIndex,
                        radio.GetComponentInChildren<Text>(),
                        toggle,
                        profile.DisplayName,
                        BuildRobotHoverLabels(profile.DisplayName));
                    m_robotHoverButtons.Add(collider, robotHoverButton);
                    m_robotHoverButtonsByIndex.Add(robotIndex, robotHoverButton);
                }

                _ = AddDivider(DEBUG_PANE_LEFT);
            }

            if (scenes != null && scenes.Count > 0)
            {
                _ = AddLabel("Passthrough Sample Scenes", DEBUG_PANE_LEFT);
                foreach (var scene in scenes)
                {
                    var sceneIndex = scene.Item1;
                    var originalLabel = Path.GetFileNameWithoutExtension(scene.Item2);
                    var buttonRT = AddButton(
                        originalLabel,
                        () => onSceneSelected?.Invoke(sceneIndex),
                        DEBUG_PANE_LEFT);
                    var collider = buttonRT.gameObject.AddComponent<BoxCollider>();
                    collider.center = new Vector3(
                        buttonRT.rect.center.x,
                        buttonRT.rect.center.y,
                        0f);
                    collider.size = new Vector3(
                        buttonRT.rect.width,
                        buttonRT.rect.height,
                        1f);
                    m_sceneHoverLayerMask |= 1 << buttonRT.gameObject.layer;

                    var sceneHoverButton = new SceneHoverButton(
                        sceneIndex,
                        originalLabel,
                        buttonRT.GetComponentInChildren<Text>(),
                        BuildSceneHoverLabels(originalLabel));
                    m_sceneHoverButtons.Add(collider, sceneHoverButton);
                    m_sceneHoverButtonsBySceneIndex.Add(sceneIndex, sceneHoverButton);
                }
            }

            m_footerLabel = AddLabel(
                "Hands: point + index pinch | Press ☰ to return to scene selection",
                DEBUG_PANE_CENTER).GetComponent<Text>();
        }

        public void SetHandPointer(Transform pointer)
        {
            m_lp?.SetPointerOverride(pointer);
        }

        public bool TryGetHoveredScene(Transform rayTransform, out int sceneIndex)
        {
            return TryGetHoveredScene(rayTransform, out sceneIndex, out _);
        }

        public bool TryGetHoveredRobot(Transform rayTransform, out int robotIndex)
        {
            return TryGetHoveredRobot(rayTransform, out robotIndex, out _);
        }

        public void ShowLoading(string message)
        {
            if (m_footerLabel != null)
            {
                m_footerLabel.text = message;
            }
        }

        public bool TryGetHoveredScene(out int sceneIndex)
        {
            sceneIndex = -1;
            if (m_rig == null || m_sceneHoverLayerMask == 0)
            {
                return false;
            }

            var hasRight = TryGetHoveredScene(m_rig.rightHandAnchor, out var rightSceneIndex, out _);
            var hasLeft = TryGetHoveredScene(m_rig.leftHandAnchor, out var leftSceneIndex, out _);
            if (hasRight)
            {
                sceneIndex = rightSceneIndex;
                return true;
            }

            if (hasLeft)
            {
                sceneIndex = leftSceneIndex;
                return true;
            }

            return false;
        }

        public bool TryGetHoveredRobot(out int robotIndex)
        {
            robotIndex = -1;
            if (m_rig == null || m_robotHoverLayerMask == 0)
            {
                return false;
            }

            var hasRight = TryGetHoveredRobot(m_rig.rightHandAnchor, out var rightRobotIndex, out _);
            var hasLeft = TryGetHoveredRobot(m_rig.leftHandAnchor, out var leftRobotIndex, out _);
            if (hasRight)
            {
                robotIndex = rightRobotIndex;
                return true;
            }

            if (hasLeft)
            {
                robotIndex = leftRobotIndex;
                return true;
            }

            return false;
        }

        public void ShowSceneHoverProgress(StartSceneHoverUpdate update)
        {
            if (!update.sceneIndex.HasValue ||
                !m_sceneHoverButtonsBySceneIndex.TryGetValue(
                    update.sceneIndex.Value,
                    out var sceneHoverButton))
            {
                ResetSceneHoverProgress();
                return;
            }

            if (m_displayedSceneHoverButton != sceneHoverButton)
            {
                ResetSceneHoverProgress();
                m_displayedSceneHoverButton = sceneHoverButton;
            }

            var progressStep = Mathf.Clamp(
                Mathf.CeilToInt(update.remaining * 10f),
                0,
                SceneHoverProgressSteps);
            if (m_displayedSceneHoverStep == progressStep)
            {
                return;
            }

            sceneHoverButton.label.text = sceneHoverButton.progressLabels[progressStep];
            m_displayedSceneHoverStep = progressStep;
        }

        public void ResetSceneHoverProgress()
        {
            if (m_displayedSceneHoverButton != null)
            {
                m_displayedSceneHoverButton.label.text =
                    m_displayedSceneHoverButton.originalLabel;
            }

            m_displayedSceneHoverButton = null;
            m_displayedSceneHoverStep = -1;
        }

        public void ShowRobotHoverProgress(StartSceneHoverUpdate update)
        {
            if (!update.sceneIndex.HasValue ||
                !m_robotHoverButtonsByIndex.TryGetValue(
                    update.sceneIndex.Value,
                    out var robotHoverButton))
            {
                ResetRobotHoverProgress();
                return;
            }

            if (m_displayedRobotHoverButton != robotHoverButton)
            {
                ResetRobotHoverProgress();
                m_displayedRobotHoverButton = robotHoverButton;
            }

            var progressStep = Mathf.Clamp(
                Mathf.CeilToInt(update.remaining * 10f),
                0,
                SceneHoverProgressSteps);
            if (m_displayedRobotHoverStep == progressStep)
            {
                return;
            }

            robotHoverButton.label.text = robotHoverButton.progressLabels[progressStep];
            m_displayedRobotHoverStep = progressStep;
        }

        public void ActivateHoveredRobot(int robotIndex)
        {
            if (m_robotHoverButtonsByIndex.TryGetValue(robotIndex, out var robotHoverButton) &&
                robotHoverButton.toggle != null)
            {
                robotHoverButton.toggle.isOn = true;
            }
        }

        public void ResetRobotHoverProgress()
        {
            if (m_displayedRobotHoverButton != null)
            {
                m_displayedRobotHoverButton.label.text =
                    m_displayedRobotHoverButton.originalLabel;
            }

            m_displayedRobotHoverButton = null;
            m_displayedRobotHoverStep = -1;
        }

        private bool TryGetHoveredScene(
            Transform rayTransform,
            out int sceneIndex,
            out float nearestDistance)
        {
            sceneIndex = -1;
            nearestDistance = float.PositiveInfinity;
            if (rayTransform == null)
            {
                return false;
            }

            var hitCount = Physics.RaycastNonAlloc(
                rayTransform.position,
                rayTransform.forward,
                m_sceneHoverHits,
                5f,
                m_sceneHoverLayerMask,
                QueryTriggerInteraction.Ignore);
            for (var hitIndex = 0; hitIndex < hitCount; ++hitIndex)
            {
                var hit = m_sceneHoverHits[hitIndex];
                if (m_sceneHoverButtons.TryGetValue(hit.collider, out var sceneHoverButton) &&
                    hit.distance < nearestDistance)
                {
                    sceneIndex = sceneHoverButton.sceneIndex;
                    nearestDistance = hit.distance;
                }
            }

            return sceneIndex >= 0;
        }

        private bool TryGetHoveredRobot(
            Transform rayTransform,
            out int robotIndex,
            out float nearestDistance)
        {
            robotIndex = -1;
            nearestDistance = float.PositiveInfinity;
            if (rayTransform == null)
            {
                return false;
            }

            var hitCount = Physics.RaycastNonAlloc(
                rayTransform.position,
                rayTransform.forward,
                m_sceneHoverHits,
                5f,
                m_robotHoverLayerMask,
                QueryTriggerInteraction.Ignore);
            for (var hitIndex = 0; hitIndex < hitCount; ++hitIndex)
            {
                var hit = m_sceneHoverHits[hitIndex];
                if (m_robotHoverButtons.TryGetValue(hit.collider, out var robotHoverButton) &&
                    hit.distance < nearestDistance)
                {
                    robotIndex = robotHoverButton.robotIndex;
                    nearestDistance = hit.distance;
                }
            }

            return robotIndex >= 0;
        }

        private static string[] BuildSceneHoverLabels(string originalLabel)
        {
            var labels = new string[SceneHoverProgressSteps + 1];
            for (var step = 0; step <= SceneHoverProgressSteps; ++step)
            {
                labels[step] = $"{originalLabel}\nOpen in {step / 10f:F1}s";
            }

            return labels;
        }

        private static string[] BuildRobotHoverLabels(string originalLabel)
        {
            var labels = new string[SceneHoverProgressSteps + 1];
            for (var step = 0; step <= SceneHoverProgressSteps; ++step)
            {
                labels[step] = $"{originalLabel}\nSelect in {step / 10f:F1}s";
            }

            return labels;
        }

        public RectTransform AddButton(string label, OnClick handler = null, int targetCanvas = 0)
        {
            var buttonRT = Instantiate(m_buttonPrefab).GetComponent<RectTransform>();
            var button = buttonRT.GetComponentInChildren<Button>();
            if (handler != null)
                button.onClick.AddListener(delegate { handler(); });

            ((Text)buttonRT.GetComponentsInChildren(typeof(Text), true)[0]).text = label;
            AddRect(buttonRT, targetCanvas);
            return buttonRT;
        }

        public RectTransform AddLabel(string label, int targetCanvas = 0)
        {
            var rt = Instantiate(m_labelPrefab).GetComponent<RectTransform>();
            rt.GetComponent<Text>().text = label;
            AddRect(rt, targetCanvas);
            return rt;
        }

        public RectTransform AddDivider(int targetCanvas = 0)
        {
            var rt = Instantiate(m_dividerPrefab);
            AddRect(rt, targetCanvas);
            return rt;
        }

        public RectTransform AddRadio(string label, string group, OnToggleValueChange handler, int targetCanvas = 0)
        {
            var rt = Instantiate(m_radioPrefab);
            AddRect(rt, targetCanvas);
            var buttonText = rt.GetComponentInChildren<Text>();
            buttonText.text = label;
            var tb = rt.GetComponentInChildren<Toggle>();
            group ??= "default";
            ToggleGroup tg = null;
            var isFirst = false;
            if (!m_radioGroups.ContainsKey(group))
            {
                tg = tb.gameObject.AddComponent<ToggleGroup>();
                m_radioGroups[group] = tg;
                isFirst = true;
            }
            else
            {
                tg = m_radioGroups[group];
            }

            tb.group = tg;
            tb.isOn = isFirst;
            tb.onValueChanged.AddListener(delegate { handler(tb); });
            return rt;
        }

        private sealed class SceneHoverButton
        {
            public readonly int sceneIndex;
            public readonly string originalLabel;
            public readonly Text label;
            public readonly string[] progressLabels;

            public SceneHoverButton(
                int sceneIndex,
                string originalLabel,
                Text label,
                string[] progressLabels)
            {
                this.sceneIndex = sceneIndex;
                this.originalLabel = originalLabel;
                this.label = label;
                this.progressLabels = progressLabels;
            }
        }

        private sealed class RobotHoverButton
        {
            public readonly int robotIndex;
            public readonly Text label;
            public readonly Toggle toggle;
            public readonly string originalLabel;
            public readonly string[] progressLabels;

            public RobotHoverButton(
                int robotIndex,
                Text label,
                Toggle toggle,
                string originalLabel,
                string[] progressLabels)
            {
                this.robotIndex = robotIndex;
                this.label = label;
                this.toggle = toggle;
                this.originalLabel = originalLabel;
                this.progressLabels = progressLabels;
            }
        }

    }
}
