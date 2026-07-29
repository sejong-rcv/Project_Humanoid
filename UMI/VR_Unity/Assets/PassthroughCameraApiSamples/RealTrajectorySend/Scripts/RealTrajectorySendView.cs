// Copyright (c) Meta Platforms, Inc. and affiliates.

using System.Collections;
using Meta.XR;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    internal sealed class RealTrajectorySendView
    {
        private readonly Transform m_head;
        private readonly Vector3 m_statusLocalPosition;
        private readonly Vector3 m_rawPreviewLocalPosition;
        private readonly Vector2 m_rawPreviewSize;
        private readonly float m_rawPreviewScale;
        private readonly float m_axisLengthMeters;
        private readonly bool m_showControllerRawAxes;
        private readonly bool m_showControllerTcpAxes;

        private TextMesh m_statusText;
        private RectTransform m_rawPreviewCanvasRect;
        private RawImage m_rawPreviewImage;
        private LineRenderer[] m_tableMarkerAxes;
        private LineRenderer[] m_robotLeftEeAxes;
        private LineRenderer[] m_robotRightEeAxes;
        private LineRenderer[] m_robotBaseAxes;
        private LineRenderer[] m_leftControllerRawAxes;
        private LineRenderer[] m_rightControllerRawAxes;
        private LineRenderer[] m_leftControllerTcpAxes;
        private LineRenderer[] m_rightControllerTcpAxes;

        public RealTrajectorySendView(
            Transform head,
            Vector3 statusLocalPosition,
            Vector3 rawPreviewLocalPosition,
            Vector2 rawPreviewSize,
            float rawPreviewScale,
            float axisLengthMeters,
            bool showControllerRawAxes,
            bool showControllerTcpAxes)
        {
            m_head = head;
            m_statusLocalPosition = statusLocalPosition;
            m_rawPreviewLocalPosition = rawPreviewLocalPosition;
            m_rawPreviewSize = rawPreviewSize;
            m_rawPreviewScale = rawPreviewScale;
            m_axisLengthMeters = axisLengthMeters;
            m_showControllerRawAxes = showControllerRawAxes;
            m_showControllerTcpAxes = showControllerTcpAxes;

            CreateStatusText();
        }

        public void CreateRawCameraPreview()
        {
            var canvasGo = new GameObject("RealTrajectorySendLeftRawPreview");
            if (m_head != null)
            {
                canvasGo.transform.SetParent(m_head, false);
            }

            canvasGo.transform.localPosition = m_rawPreviewLocalPosition;
            canvasGo.transform.localRotation = Quaternion.identity;
            canvasGo.transform.localScale = Vector3.one * m_rawPreviewScale;
            var canvas = canvasGo.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.overrideSorting = true;
            canvas.sortingOrder = 10;
            canvasGo.AddComponent<CanvasScaler>();
            m_rawPreviewCanvasRect = canvasGo.GetComponent<RectTransform>();
            m_rawPreviewCanvasRect.sizeDelta = m_rawPreviewSize;

            var imageGo = new GameObject("LeftRawImage");
            imageGo.transform.SetParent(canvasGo.transform, false);
            var imageRect = imageGo.AddComponent<RectTransform>();
            imageRect.anchorMin = Vector2.zero;
            imageRect.anchorMax = Vector2.one;
            imageRect.offsetMin = Vector2.zero;
            imageRect.offsetMax = Vector2.zero;
            m_rawPreviewImage = imageGo.AddComponent<RawImage>();
            m_rawPreviewImage.raycastTarget = false;
            m_rawPreviewImage.enabled = false;
        }

        public IEnumerator InitializeRawCameraPreview(PassthroughCameraAccess cameraAccess)
        {
            while (m_rawPreviewImage != null)
            {
                if (cameraAccess != null && cameraAccess.enabled)
                {
                    var texture = cameraAccess.GetTexture();
                    var resolution = cameraAccess.CurrentResolution;
                    if (texture != null && resolution.x > 0 && resolution.y > 0)
                    {
                        m_rawPreviewImage.texture = texture;
                        m_rawPreviewCanvasRect.sizeDelta = new Vector2(
                            m_rawPreviewSize.y * resolution.x / resolution.y,
                            m_rawPreviewSize.y);
                        m_rawPreviewImage.enabled = true;
                        yield break;
                    }
                }

                yield return null;
            }
        }

        public void SetStatus(string message)
        {
            if (m_statusText != null)
            {
                m_statusText.text = message;
            }
        }

        public void UpdateRobotBaseAxes(Vector3 position, Quaternion rotation)
        {
            m_robotBaseAxes ??= CreatePoseAxes("RobotBase");
            SetPoseAxes(m_robotBaseAxes, position, rotation);
        }

        public void UpdateControllerTcpAxes(
            bool leftValid,
            Vector3 leftPosition,
            Quaternion leftRotation,
            bool rightValid,
            Vector3 rightPosition,
            Quaternion rightRotation)
        {
            if (!m_showControllerTcpAxes)
            {
                HideAxes(m_leftControllerTcpAxes);
                HideAxes(m_rightControllerTcpAxes);
                return;
            }

            if (leftValid)
            {
                m_leftControllerTcpAxes ??= CreatePoseAxes("LeftTCP");
                SetPoseAxes(m_leftControllerTcpAxes, leftPosition, leftRotation);
            }
            else
            {
                HideAxes(m_leftControllerTcpAxes);
            }

            if (rightValid)
            {
                m_rightControllerTcpAxes ??= CreatePoseAxes("RightTCP");
                SetPoseAxes(m_rightControllerTcpAxes, rightPosition, rightRotation);
            }
            else
            {
                HideAxes(m_rightControllerTcpAxes);
            }
        }

        public void UpdateControllerRawAxes(
            bool leftValid,
            Vector3 leftPosition,
            Quaternion leftRotation,
            bool rightValid,
            Vector3 rightPosition,
            Quaternion rightRotation)
        {
            if (!m_showControllerRawAxes)
            {
                HideAxes(m_leftControllerRawAxes);
                HideAxes(m_rightControllerRawAxes);
                return;
            }

            if (leftValid)
            {
                m_leftControllerRawAxes ??= CreatePoseAxes("LeftControllerRaw");
                SetPoseAxes(m_leftControllerRawAxes, leftPosition, leftRotation);
            }
            else
            {
                HideAxes(m_leftControllerRawAxes);
            }

            if (rightValid)
            {
                m_rightControllerRawAxes ??= CreatePoseAxes("RightControllerRaw");
                SetPoseAxes(m_rightControllerRawAxes, rightPosition, rightRotation);
            }
            else
            {
                HideAxes(m_rightControllerRawAxes);
            }
        }

        public void UpdateTableMarkerAxes(Vector3 position, Quaternion rotation)
        {
            m_tableMarkerAxes ??= CreatePoseAxes("TableMarker");
            SetPoseAxes(m_tableMarkerAxes, position, rotation);
        }

        public void UpdateRobotEeAxes(Transform leftEe, Transform rightEe)
        {
            if (leftEe == null)
            {
                HideAxes(m_robotLeftEeAxes);
            }
            else
            {
                // Keep the visual comparison in Unity space. The URDF/ZMQ axis conversion happens only after this point.
                m_robotLeftEeAxes ??= CreatePoseAxes("RobotLeftEE");
                SetPoseAxes(m_robotLeftEeAxes, leftEe.position, leftEe.rotation);
            }

            if (rightEe == null)
            {
                HideAxes(m_robotRightEeAxes);
                return;
            }

            // Keep the visual comparison in Unity space. The URDF/ZMQ axis conversion happens only after this point.
            m_robotRightEeAxes ??= CreatePoseAxes("RobotRightEE");
            SetPoseAxes(m_robotRightEeAxes, rightEe.position, rightEe.rotation);
        }

        public void Disable()
        {
            if (m_rawPreviewImage != null)
            {
                m_rawPreviewImage.enabled = false;
            }
        }

        public void Cleanup()
        {
            if (m_rawPreviewCanvasRect != null)
            {
                Object.Destroy(m_rawPreviewCanvasRect.gameObject);
            }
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
            m_statusText.anchor = TextAnchor.UpperLeft;
            m_statusText.alignment = TextAlignment.Left;
            m_statusText.fontSize = 42;
            m_statusText.characterSize = 0.006f;
            m_statusText.color = Color.green;
        }

        private void SetPoseAxes(LineRenderer[] axes, Vector3 position, Quaternion rotation)
        {
            if (axes == null || axes.Length < 3)
            {
                return;
            }

            SetAxis(axes[0], position, position + rotation * Vector3.right * m_axisLengthMeters);
            SetAxis(axes[1], position, position + rotation * Vector3.up * m_axisLengthMeters);
            SetAxis(axes[2], position, position + rotation * Vector3.forward * m_axisLengthMeters);
        }

        private static LineRenderer[] CreatePoseAxes(string name)
        {
            return new[]
            {
                CreateAxis($"{name} +X", Color.red),
                CreateAxis($"{name} +Y", Color.green),
                CreateAxis($"{name} +Z", Color.blue)
            };
        }

        private static LineRenderer CreateAxis(string name, Color color)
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

        private static void HideAxes(LineRenderer[] axes)
        {
            if (axes == null)
            {
                return;
            }

            foreach (var axis in axes)
            {
                if (axis != null)
                {
                    axis.positionCount = 0;
                }
            }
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
    }
}
