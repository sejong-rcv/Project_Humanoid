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
        [SerializeField] private TextMesh _tooltipText;
        [SerializeField, Multiline] private string _controllerTooltip;
        [SerializeField, Multiline] private string _handTooltip;
        [SerializeField] private Vector3 _controllerOffset = new Vector3(0f, 0f, -0.07f);
        [SerializeField] private Vector3 _controllerRotation = new Vector3(45f, 0f, 0f);
        [SerializeField] private Vector3 _handOffset = new Vector3(0f, 0f, 0.04f);
        [SerializeField] private Vector3 _handRotation = new Vector3(0f, 180f, 90f);
        private bool? _isHandTracking;
        private bool _isLoadingStartScene;
        private bool _hideUi;

        public void SetUiVisible(bool visible)
        {
            _hideUi = !visible;
            if (_tooltipText != null) _tooltipText.gameObject.SetActive(visible);
        }

        private void Update()
        {
            if (OVRInput.GetUp(OVRInput.Button.Start))
            {
                LoadStartScene();
            }

            if (_hideUi) return;

            bool isHandTracking = (OVRInput.GetActiveController() & OVRInput.Controller.Hands) != 0;
            if (isHandTracking != _isHandTracking)
            {
                _isHandTracking = isHandTracking;
                if (_tooltipText != null) _tooltipText.text = isHandTracking ? _handTooltip : _controllerTooltip;
                var pos = isHandTracking ? _handOffset : _controllerOffset;
                var rot = isHandTracking ? _handRotation : _controllerRotation;
                transform.SetLocalPositionAndRotation(pos, Quaternion.Euler(rot));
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
