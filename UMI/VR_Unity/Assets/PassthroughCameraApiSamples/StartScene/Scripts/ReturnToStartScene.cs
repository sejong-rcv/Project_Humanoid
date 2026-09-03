// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using Meta.XR.Samples;
using UnityEngine;
using UnityEngine.SceneManagement;

namespace PassthroughCameraSamples.StartScene
{
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class ReturnToStartScene : MonoBehaviour
    {
        private const float ReturnHoverSeconds = 3f;
        private const float ReturnRayDistanceMeters = 5f;
        private const float ReturnRayWidthMeters = 0.001f;
        private static readonly Vector3 ReturnButtonLocalPosition =
            new(0.30f, 0.18f, 0.80f);

        [SerializeField] private TextMesh _tooltipText;
        [SerializeField, Multiline] private string _controllerTooltip;
        [SerializeField, Multiline] private string _handTooltip;
        [SerializeField] private Vector3 _controllerOffset = new Vector3(0f, 0f, -0.07f);
        [SerializeField] private Vector3 _controllerRotation = new Vector3(45f, 0f, 0f);
        [SerializeField] private Vector3 _handOffset = new Vector3(0f, 0f, 0.04f);
        [SerializeField] private Vector3 _handRotation = new Vector3(0f, 180f, 90f);
        private bool? _isHandTracking;
        private Transform _head;
        private Transform _leftController;
        private Transform _rightController;
        private Collider _returnButtonCollider;
        private Renderer _returnButtonRenderer;
        private TextMesh _returnButtonText;
        private LineRenderer _leftReturnRay;
        private LineRenderer _rightReturnRay;
        private float _returnHoverStartedAt = -1f;
        private bool _isLoadingStartScene;

        private void Update()
        {
            if (OVRInput.GetUp(OVRInput.Button.Start))
            {
                LoadStartScene();
            }

            EnsureReturnButton();
            UpdateReturnButtonHover();
            UpdateReturnRays();

            bool isHandTracking = (OVRInput.GetActiveController() & OVRInput.Controller.Hands) != 0;
            if (isHandTracking != _isHandTracking)
            {
                _isHandTracking = isHandTracking;
                _tooltipText.text = isHandTracking ? _handTooltip : _controllerTooltip;
                var pos = isHandTracking ? _handOffset : _controllerOffset;
                var rot = isHandTracking ? _handRotation : _controllerRotation;
                transform.SetLocalPositionAndRotation(pos, Quaternion.Euler(rot));
            }
        }

        private void EnsureReturnButton()
        {
            _head ??= GameObject.Find("CenterEyeAnchor")?.transform;
            _leftController ??= GameObject.Find("LeftControllerAnchor")?.transform;
            _rightController ??= GameObject.Find("RightControllerAnchor")?.transform;
            if (_returnButtonCollider != null || _head == null)
            {
                return;
            }

            var button = GameObject.CreatePrimitive(PrimitiveType.Cube);
            button.name = "HeadLockedStartSceneButton";
            button.transform.SetParent(_head, false);
            button.transform.localPosition = ReturnButtonLocalPosition;
            button.transform.localScale = new Vector3(0.16f, 0.055f, 0.01f);
            _returnButtonCollider = button.GetComponent<Collider>();
            _returnButtonRenderer = button.GetComponent<Renderer>();

            var textObject = new GameObject("HeadLockedStartSceneButtonText");
            textObject.transform.SetParent(_head, false);
            textObject.transform.localPosition =
                ReturnButtonLocalPosition + new Vector3(0f, 0f, -0.012f);
            textObject.transform.localRotation = Quaternion.identity;
            textObject.transform.localScale = Vector3.one * 0.004f;
            _returnButtonText = textObject.AddComponent<TextMesh>();
            _returnButtonText.anchor = TextAnchor.MiddleCenter;
            _returnButtonText.alignment = TextAlignment.Center;
            _returnButtonText.fontSize = 42;
            _returnButtonText.color = Color.white;
            SetReturnButtonVisual(false, 0f);
        }

        private void UpdateReturnButtonHover()
        {
            if (_returnButtonCollider == null || _isLoadingStartScene)
            {
                return;
            }

            var leftHovering = IsHoveringReturnButton(_leftController);
            var rightHovering = IsHoveringReturnButton(_rightController);
            var hovering = leftHovering || rightHovering;
            if (!hovering)
            {
                _returnHoverStartedAt = -1f;
                SetReturnButtonVisual(false, 0f);
                return;
            }

            var clicked = leftHovering && OVRInput.GetDown(OVRInput.RawButton.LIndexTrigger) ||
                          rightHovering && OVRInput.GetDown(OVRInput.RawButton.RIndexTrigger);
            if (clicked)
            {
                LoadStartScene();
                return;
            }

            if (_returnHoverStartedAt < 0f)
            {
                _returnHoverStartedAt = Time.unscaledTime;
            }

            var elapsed = Time.unscaledTime - _returnHoverStartedAt;
            SetReturnButtonVisual(true, elapsed);
            if (elapsed >= ReturnHoverSeconds)
            {
                LoadStartScene();
            }
        }

        private void UpdateReturnRays()
        {
            _leftReturnRay ??= CreateReturnRay("LeftStartSceneRay");
            _rightReturnRay ??= CreateReturnRay("RightStartSceneRay");
            UpdateReturnRay(_leftReturnRay, _leftController);
            UpdateReturnRay(_rightReturnRay, _rightController);
        }

        private static LineRenderer CreateReturnRay(string name)
        {
            var rayObject = new GameObject(name);
            var line = rayObject.AddComponent<LineRenderer>();
            var shader = Shader.Find("Standard") ??
                         Shader.Find("Universal Render Pipeline/Lit") ??
                         Shader.Find("Sprites/Default");
            line.material = new Material(shader);
            line.material.color = new Color(0.65f, 0.9f, 1f);
            line.widthMultiplier = ReturnRayWidthMeters;
            line.useWorldSpace = true;
            line.positionCount = 2;
            return line;
        }

        private static void UpdateReturnRay(
            LineRenderer line,
            Transform controller)
        {
            if (line == null)
            {
                return;
            }

            if (controller == null)
            {
                line.enabled = false;
                return;
            }

            var start = controller.position;
            var end = Physics.Raycast(
                start,
                controller.forward,
                out var hit,
                ReturnRayDistanceMeters)
                ? hit.point
                : start + controller.forward * ReturnRayDistanceMeters;
            line.enabled = true;
            line.SetPosition(0, start);
            line.SetPosition(1, end);
        }

        private bool IsHoveringReturnButton(Transform controller)
        {
            return controller != null &&
                   Physics.Raycast(
                       controller.position,
                       controller.forward,
                       out var hit,
                       ReturnRayDistanceMeters) &&
                   hit.collider == _returnButtonCollider;
        }

        private void SetReturnButtonVisual(bool hovering, float elapsed)
        {
            if (_returnButtonRenderer != null)
            {
                _returnButtonRenderer.material.color = hovering
                    ? Color.cyan
                    : new Color(0.10f, 0.18f, 0.26f);
            }

            if (_returnButtonText != null)
            {
                _returnButtonText.text = hovering
                    ? $"Start\n{Mathf.Min(elapsed, ReturnHoverSeconds):F1}/3.0"
                    : "Start";
            }
        }

        private void LoadStartScene()
        {
            if (_isLoadingStartScene)
            {
                return;
            }

            _isLoadingStartScene = true;
            SceneManager.LoadScene(0);
        }
    }
}
