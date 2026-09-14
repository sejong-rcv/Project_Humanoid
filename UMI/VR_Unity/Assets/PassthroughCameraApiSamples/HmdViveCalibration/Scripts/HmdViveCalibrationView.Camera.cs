using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public sealed partial class HmdViveCalibrationView
    {
        private readonly bool m_cameraControls;
        private bool m_handHovered;
        private int m_confirmedHandButton = -1;
        private float m_handConfirmationUntil;
        private bool m_previewVisible;
        private RawImage m_cameraImage;
        private RawImage m_cameraOverlayImage;
        private TextMesh m_cameraWaiting;

        public bool CameraPreviewVisible => m_previewVisible;

        private void CreateCameraPreview()
        {
            var canvasObject = new GameObject("RawCameraPreview", typeof(RectTransform), typeof(Canvas));
            canvasObject.transform.SetParent(m_root.transform, false);
            canvasObject.transform.localPosition = new Vector3(m_largeCameraPreview ? 0.40f : 0.30f,
                m_largeCameraPreview ? 0.105f : 0.12f, 1.1f);
            canvasObject.transform.localScale = Vector3.one * 0.001f;
            canvasObject.GetComponent<Canvas>().renderMode = RenderMode.WorldSpace;
            var rect = canvasObject.GetComponent<RectTransform>();
            rect.sizeDelta = m_largeCameraPreview ? new Vector2(720f, 540f) : new Vector2(400f, 300f);
            m_cameraImage = canvasObject.AddComponent<RawImage>();
            m_cameraImage.raycastTarget = false;
            var overlayObject = new GameObject("RawCameraTrackerOverlay", typeof(RectTransform), typeof(RawImage));
            overlayObject.transform.SetParent(canvasObject.transform, false);
            m_cameraOverlayImage = overlayObject.GetComponent<RawImage>();
            m_cameraOverlayImage.raycastTarget = false;
            m_cameraOverlayImage.rectTransform.anchorMin = Vector2.one * 0.5f;
            m_cameraOverlayImage.rectTransform.anchorMax = Vector2.one * 0.5f;
            m_cameraOverlayImage.rectTransform.anchoredPosition = Vector2.zero;
            m_cameraOverlayImage.rectTransform.sizeDelta = rect.sizeDelta;
            m_cameraWaiting = Text("RawCameraWaiting",
                new Vector3(m_largeCameraPreview ? 0.40f : 0.30f,
                    m_largeCameraPreview ? 0.105f : 0.12f, 1.09f), 0.0036f, TextAnchor.MiddleCenter);
            m_cameraWaiting.text = "Waiting for camera";
            var hintY = m_actionButtonCount > 5 ? -0.62f : m_actionButtonCount == 5 ? -0.59f : -0.50f;
            Text("HandInputHint", new Vector3(0f, hintY, 1.1f),
                0.0036f, TextAnchor.MiddleCenter).text =
                "Hands: aim + index pinch";
            RefreshCameraPreview();
        }

        public void SetCameraPreview(Texture texture)
        {
            if (!m_cameraControls || m_cameraImage == null) return;
            m_cameraImage.texture = texture;
            if (texture != null && texture.width > 0 && texture.height > 0)
            {
                var maximumWidth = m_largeCameraPreview ? 720f : 400f;
                var maximumHeight = m_largeCameraPreview ? 540f : 300f;
                var width = Mathf.Min(maximumWidth, maximumHeight * texture.width / texture.height);
                m_cameraImage.rectTransform.sizeDelta = new Vector2(width, width * texture.height / texture.width);
                m_cameraOverlayImage.rectTransform.sizeDelta = m_cameraImage.rectTransform.sizeDelta;
            }
            RefreshCameraPreview();
        }

        public void SetCameraOverlay(Texture texture)
        {
            if (!m_cameraControls || m_cameraOverlayImage == null) return;
            m_cameraOverlayImage.texture = texture;
            RefreshCameraPreview();
        }

        private void ToggleCameraPreview()
        {
            m_previewVisible = !m_previewVisible;
            m_titles[m_actionButtonCount] = m_previewVisible ? "Raw camera: ON" : "Raw camera: OFF";
            m_labels[m_actionButtonCount].text = m_titles[m_actionButtonCount];
            RefreshCameraPreview();
        }

        private void RefreshCameraPreview()
        {
            m_cameraImage.enabled = m_previewVisible && m_cameraImage.texture != null;
            m_cameraOverlayImage.enabled = m_previewVisible && m_cameraOverlayImage.texture != null;
            m_cameraWaiting.gameObject.SetActive(m_previewVisible && m_cameraImage.texture == null);
        }
    }
}
