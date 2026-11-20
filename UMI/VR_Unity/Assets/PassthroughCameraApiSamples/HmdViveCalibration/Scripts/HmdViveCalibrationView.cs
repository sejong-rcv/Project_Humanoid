using System;
using System.Text;
using System.Text.RegularExpressions;
using UnityEngine;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public sealed partial class HmdViveCalibrationView : IDisposable
    {
        private const float RayLength = 4f;
        private readonly GameObject m_root;
        private readonly TextMesh m_status;
        private readonly Collider[] m_buttons;
        private readonly Renderer[] m_renderers;
        private readonly Material m_buttonMaterial;
        private readonly Material m_axisMaterial;
        private readonly Material m_statusMaterial;
        private readonly Material m_statusFontMaterial;
        private readonly Transform[] m_controllerAxes = new Transform[2];
        private readonly LineRenderer[] m_controllerRays = new LineRenderer[2];
        private readonly TextMesh[] m_controllerLabels = new TextMesh[2];
        private readonly MaterialPropertyBlock m_colors = new MaterialPropertyBlock();
        private readonly string[] m_titles;
        private readonly int[] m_controllerActions = { 0, 1, 2, 3 };
        private readonly int m_actionButtonCount;
        private readonly float m_controllerAxisLength;
        private readonly float m_rayVisualMaxLength;
        private readonly bool m_largeCameraPreview;
        private readonly TextMesh[] m_labels;
        private int m_hover = -1;
        private float m_hoverStarted;
        private bool m_consumed;
        public bool RequireSelection { get; set; }
        public SceneArtifactBrowser Artifacts { get; private set; }
        public event Action<int> Clicked;

        public void ConfigureSavedArtifacts(string sceneTitle, params SceneArtifactGroup[] groups)
        {
            Artifacts = new SceneArtifactBrowser(m_root.transform.parent, sceneTitle, groups);
            Artifacts.VisibilityChanged += open => m_root.SetActive(!open);
        }

        public HmdViveCalibrationView(Transform head, string[] titles = null, string rootName = "HmdViveCalibrationUI",
            float controllerAxisLength = 0.14f, float rayVisualMaxLength = RayLength, bool cameraControls = false,
            bool largeCameraPreview = false, float statusTextScale = 0.006f, Shader statusShader = null)
        {
            var actionTitles = titles == null
                ? new[] { "X  Next Unassigned", "A  Capture pose", "Y  Solve + save", "B  Reset samples" }
                : (string[])titles.Clone();
            if (actionTitles.Length < 3 || actionTitles.Length > 11)
                throw new ArgumentException("Three to eleven button titles are required.", nameof(titles));
            m_cameraControls = cameraControls;
            m_largeCameraPreview = largeCameraPreview;
            m_actionButtonCount = actionTitles.Length;
            m_titles = new string[actionTitles.Length + (cameraControls ? 1 : 0)];
            Array.Copy(actionTitles, m_titles, actionTitles.Length);
            if (cameraControls) m_titles[m_actionButtonCount] = "Raw camera: OFF";
            m_buttons = new Collider[m_titles.Length];
            m_renderers = new Renderer[m_titles.Length];
            m_labels = new TextMesh[m_titles.Length];
            m_controllerAxisLength = controllerAxisLength;
            m_rayVisualMaxLength = rayVisualMaxLength;
            m_root = new GameObject(rootName);
            m_root.transform.SetParent(head, false);
            m_status = Text("Status", new Vector3(-0.49f, 0.35f, 1.1f), statusTextScale, TextAnchor.UpperLeft);
            if (statusShader != null)
            {
                var statusRenderer = m_status.GetComponent<Renderer>();
                m_statusFontMaterial = statusRenderer.sharedMaterial;
                m_statusMaterial = new Material(statusShader) { mainTexture = m_statusFontMaterial.mainTexture };
                statusRenderer.sharedMaterial = m_statusMaterial;
            }
            m_buttonMaterial = new Material(Shader.Find("Unlit/Color"));
            m_buttonMaterial.color = new Color(0.08f, 0.16f, 0.23f);
            for (var i = 0; i < m_buttons.Length; i++)
            {
                var cameraButton = cameraControls && i == m_actionButtonCount;
                var lastCenteredAction = m_actionButtonCount % 2 != 0 && i == m_actionButtonCount - 1;
                var compact = m_actionButtonCount > 5;
                var position = cameraButton
                    ? new Vector3(m_largeCameraPreview ? 0.40f : 0.34f,
                        m_largeCameraPreview ? 0.43f : 0.39f, 1.1f)
                    :
                    new Vector3(lastCenteredAction ? 0f : i % 2 == 0 ? -0.25f : 0.25f,
                        (compact ? -0.20f : -0.29f) - i / 2 *
                        (m_actionButtonCount > 9 ? 0.07f : compact ? 0.085f : 0.10f), 1.1f);
                var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
                button.name = m_titles[i];
                button.transform.SetParent(m_root.transform, false);
                button.transform.localPosition = position;
                button.transform.localScale = new Vector3(cameraButton ? 0.30f : 0.43f,
                    compact && !cameraButton ? 0.065f : 0.08f, 0.008f);
                m_buttons[i] = button.GetComponent<Collider>();
                m_renderers[i] = button.GetComponent<Renderer>();
                m_renderers[i].sharedMaterial = m_buttonMaterial;
                position.z -= 0.008f;
                m_labels[i] = Text("Label", position, cameraButton ? 0.0038f : compact ? 0.0042f : 0.0048f,
                    TextAnchor.MiddleCenter);
                m_labels[i].text = m_titles[i];
            }
            m_axisMaterial = new Material(Resources.Load<Shader>("ViveTracker/ViveTrackerPreview"));
            m_axisMaterial.SetFloat("_Shading", 0f);
            var colors = new[] { Color.red, Color.green, Color.blue };
            var directions = new[] { Vector3.right, Vector3.up, Vector3.forward };
            var names = new[] { "+X", "+Y", "+Z" };
            for (var hand = 0; hand < 2; hand++)
            {
                var name = hand == 0 ? "LeftControllerRaw" : "RightControllerRaw";
                var axes = new GameObject(name).transform;
                axes.SetParent(m_root.transform, false);
                m_controllerAxes[hand] = axes;
                for (var axis = 0; axis < 3; axis++)
                {
                    var line = new GameObject(names[axis]).AddComponent<LineRenderer>();
                    line.transform.SetParent(axes, false);
                    line.sharedMaterial = m_axisMaterial;
                    line.useWorldSpace = false;
                    line.startColor = line.endColor = colors[axis];
                    line.widthMultiplier = 0.012f;
                    line.positionCount = 2;
                    line.SetPosition(0, Vector3.zero);
                    line.SetPosition(1, directions[axis] * m_controllerAxisLength);
                }
                var label = Text(name + "Label", Vector3.zero, 0.0048f, TextAnchor.MiddleCenter);
                label.transform.SetParent(axes, false);
                label.transform.localPosition = Vector3.up * 0.18f;
                label.text = name;
                if (cameraControls) label.gameObject.SetActive(false);
                m_controllerLabels[hand] = label;
                axes.gameObject.SetActive(false);
                var ray = new GameObject(hand == 0 ? "LeftControllerRay" : "RightControllerRay").AddComponent<LineRenderer>();
                ray.transform.SetParent(m_root.transform, false);
                ray.sharedMaterial = m_axisMaterial;
                ray.useWorldSpace = true;
                ray.startColor = ray.endColor = hand == 0 ? new Color(1f, 0.2f, 1f) : new Color(0.1f, 0.85f, 1f);
                ray.widthMultiplier = 0.004f;
                ray.positionCount = 2;
                ray.enabled = false;
                m_controllerRays[hand] = ray;
            }
            if (cameraControls) CreateCameraPreview();
        }

        public void UpdateControllers(Transform left, bool leftTracked, Transform right, bool rightTracked)
        {
            UpdateController(0, left, leftTracked);
            UpdateController(1, right, rightTracked);
        }

        private void UpdateController(int index, Transform controller, bool tracked)
        {
            var axes = m_controllerAxes[index];
            axes.gameObject.SetActive(tracked && controller != null);
            if (!axes.gameObject.activeSelf) return;
            axes.SetPositionAndRotation(controller.position, controller.rotation);
            m_controllerLabels[index].transform.rotation = m_root.transform.rotation;
        }

        private TextMesh Text(string name, Vector3 position, float scale, TextAnchor anchor)
        {
            var text = new GameObject(name).AddComponent<TextMesh>();
            text.transform.SetParent(m_root.transform, false);
            text.transform.localPosition = position;
            text.transform.localScale = Vector3.one * scale;
            text.fontSize = 40;
            text.color = Color.white;
            text.anchor = anchor;
            return text;
        }

        public void SetStatus(string text)
        {
            var output = new StringBuilder();
            foreach (var line in text.Split('\n'))
            {
                var width = 0;
                foreach (var word in line.Split(' '))
                {
                    var visibleLength = Regex.Replace(word, "<[^>]+>", "").Length;
                    if (width > 0 && width + visibleLength + 1 > (m_cameraControls ? 38 : 58)) { output.Append('\n'); width = 0; }
                    if (width > 0) { output.Append(' '); width++; }
                    output.Append(word);
                    width += visibleLength;
                }
                output.Append('\n');
            }
            m_status.text = output.ToString();
            if (m_statusMaterial != null) m_statusMaterial.mainTexture = m_statusFontMaterial.mainTexture;
        }

        public void SetLocalPosition(Vector3 position)
        {
            m_root.transform.localPosition = position;
        }

        public void SetLogsAndButtonsVisible(bool visible)
        {
            foreach (var button in m_buttons) button.gameObject.SetActive(visible);
            foreach (var text in m_root.GetComponentsInChildren<TextMesh>(true))
                text.GetComponent<MeshRenderer>().enabled = visible;
            Artifacts?.SetVisible(visible);
        }

        public void SetButtonTitle(int index, string title)
        {
            if (index < 0 || index >= m_actionButtonCount || string.IsNullOrWhiteSpace(title)) return;
            m_titles[index] = title;
            m_labels[index].text = title;
        }

        public void SetButtonEnabled(int index, bool enabled)
        {
            if (index < 0 || index >= m_actionButtonCount) return;
            m_buttons[index].enabled = enabled;
            m_labels[index].color = enabled ? Color.white : new Color(0.65f, 0.68f, 0.71f);
            if (!enabled) m_labels[index].text = m_titles[index];
            m_colors.SetColor("_Color", enabled
                ? new Color(0.08f, 0.16f, 0.23f) : new Color(0.09f, 0.11f, 0.13f));
            m_renderers[index].SetPropertyBlock(m_colors);
        }

        private void ClickAction(int index)
        {
            if (index >= 0 && index < m_actionButtonCount && m_buttons[index].enabled) Clicked?.Invoke(index);
        }

        public void SetControllerActions(int xAction, int aAction, int yAction, int bAction)
        {
            var actions = new[] { xAction, aAction, yAction, bAction };
            if (Array.Exists(actions, action => action < -1 || action >= m_actionButtonCount))
                throw new ArgumentOutOfRangeException(nameof(xAction), "Controller action must identify an action button.");
            Array.Copy(actions, m_controllerActions, actions.Length);
        }

        private void PollControllerButtons(bool xPressed, bool aPressed, bool yPressed, bool bPressed)
        {
            if (xPressed) ClickAction(m_controllerActions[0]);
            if (aPressed) ClickAction(m_controllerActions[1]);
            if (yPressed) ClickAction(m_controllerActions[2]);
            if (bPressed) ClickAction(m_controllerActions[3]);
        }

        public void Poll(Transform left, Transform right, bool leftHand = false, bool rightHand = false,
            bool leftPressed = false, bool rightPressed = false)
        {
            if (Artifacts?.Poll(left, right, leftPressed, rightPressed) == true) return;
            UpdateRay(m_controllerRays[0], left);
            UpdateRay(m_controllerRays[1], right);
            PollControllerButtons(OVRInput.GetDown(OVRInput.RawButton.X),
                OVRInput.GetDown(OVRInput.RawButton.A), OVRInput.GetDown(OVRInput.RawButton.Y),
                OVRInput.GetDown(OVRInput.RawButton.B));
            var hovered = -1;
            var handHovered = false;
            var pressed = false;
            for (var i = 0; i < m_buttons.Length; i++)
            {
                if (!m_buttons[i].enabled) continue;
                var leftHit = Hits(left, m_buttons[i]);
                var rightHit = Hits(right, m_buttons[i]);
                if (!leftHit && !rightHit) continue;
                var selected = leftHit && leftPressed || rightHit && rightPressed;
                if (hovered >= 0 && !selected) continue;
                hovered = i;
                handHovered = !(leftHit && !leftHand || rightHit && !rightHand);
                pressed = selected;
                if (pressed) break;
            }
            if (hovered != m_hover || handHovered != m_handHovered)
            {
                m_hover = hovered;
                m_handHovered = handHovered;
                m_hoverStarted = Time.unscaledTime;
                m_consumed = false;
            }
            if (hovered >= 0 && pressed)
            {
                m_confirmedHandButton = hovered;
                m_handConfirmationUntil = Time.unscaledTime + 0.25f;
            }
            for (var i = 0; i < m_buttons.Length; i++)
            {
                if (!m_buttons[i].enabled) continue;
                var progress = i == hovered ? handHovered || RequireSelection ? 0.5f : Mathf.Clamp01((Time.unscaledTime - m_hoverStarted) / 2f) : 0f;
                var confirmed = i == m_confirmedHandButton && Time.unscaledTime < m_handConfirmationUntil;
                m_colors.SetColor("_Color", confirmed ? new Color(0.12f, 0.7f, 0.35f) :
                    Color.Lerp(new Color(0.08f, 0.16f, 0.23f), new Color(0.1f, 0.55f, 0.5f), progress));
                m_renderers[i].SetPropertyBlock(m_colors);
                m_labels[i].text = confirmed && i < m_actionButtonCount ? m_titles[i] + "  OK" : progress > 0f && !m_consumed && !handHovered && !RequireSelection
                    ? m_titles[i] + $"  {progress:P0}" : m_titles[i];
            }
            if (hovered >= 0 && (pressed || !RequireSelection && !handHovered && !m_consumed && Time.unscaledTime - m_hoverStarted >= 2f))
            {
                m_consumed = true;
                if (hovered == m_actionButtonCount && m_cameraControls) ToggleCameraPreview();
                else Clicked?.Invoke(hovered);
            }
        }

        private void UpdateRay(LineRenderer line, Transform hand)
        {
            line.enabled = hand != null;
            if (hand == null) return;
            var ray = new Ray(hand.position, hand.forward);
            var distance = RayLength;
            foreach (var button in m_buttons)
                if (button.enabled && button.Raycast(ray, out var hit, distance)) distance = hit.distance;
            line.SetPosition(0, ray.origin);
            line.SetPosition(1, ray.GetPoint(Mathf.Min(distance, m_rayVisualMaxLength)));
        }

        private static bool Hits(Transform hand, Collider button) => hand != null &&
            button.Raycast(new Ray(hand.position, hand.forward), out _, RayLength);

        public void Dispose()
        {
            Artifacts?.Dispose();
            if (Application.isPlaying)
            {
                UnityEngine.Object.Destroy(m_root);
                UnityEngine.Object.Destroy(m_buttonMaterial);
                UnityEngine.Object.Destroy(m_axisMaterial);
                UnityEngine.Object.Destroy(m_statusMaterial);
            }
            else
            {
                UnityEngine.Object.DestroyImmediate(m_root);
                UnityEngine.Object.DestroyImmediate(m_buttonMaterial);
                UnityEngine.Object.DestroyImmediate(m_axisMaterial);
                UnityEngine.Object.DestroyImmediate(m_statusMaterial);
            }
        }
    }
}
