using System;
using UnityEngine;
using UnityEngine.UI;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingView : IDisposable
    {
        private readonly GameObject m_root;
        private readonly Text m_countdown;
        private readonly Text m_status;

        public UmiRecordingView(Transform head)
        {
            m_root = new GameObject("UmiRgbRecordingUI", typeof(RectTransform), typeof(Canvas));
            m_root.transform.SetParent(head, false);
            m_root.transform.localPosition = new Vector3(0f, 0.28f, 1f);
            m_root.transform.localScale = Vector3.one * 0.001f;
            m_root.GetComponent<RectTransform>().sizeDelta = new Vector2(720f, 240f);
            var canvas = m_root.GetComponent<Canvas>();
            canvas.renderMode = RenderMode.WorldSpace;
            canvas.sortingOrder = 100;
            var panel = new GameObject("Panel", typeof(RectTransform), typeof(Image));
            panel.transform.SetParent(m_root.transform, false);
            panel.GetComponent<RectTransform>().sizeDelta = new Vector2(720f, 240f);
            panel.GetComponent<Image>().color = new Color(0.015f, 0.02f, 0.025f, 0.88f);
            m_countdown = CreateText("Countdown", new Vector2(0f, 36f), 88f);
            m_status = CreateText("Status", new Vector2(0f, -25f), 26f);
            Show("UMI RGB RECORDING\nLeft X: start   Left Y: stop", Color.white);
        }

        private Text CreateText(string name, Vector2 position, float fontSize)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Text));
            go.transform.SetParent(m_root.transform, false);
            var rect = go.GetComponent<RectTransform>();
            rect.anchoredPosition = position;
            rect.sizeDelta = new Vector2(680f, 160f);
            var text = go.GetComponent<Text>();
            text.font = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");
            text.fontSize = (int)fontSize;
            text.alignment = TextAnchor.MiddleCenter;
            text.raycastTarget = false;
            text.horizontalOverflow = HorizontalWrapMode.Wrap;
            text.verticalOverflow = VerticalWrapMode.Overflow;
            return text;
        }

        public void Countdown(int number)
        {
            m_countdown.text = number.ToString();
            m_countdown.color = Color.white;
            m_status.text = "Left Y: cancel";
            m_status.color = Color.white;
            m_status.rectTransform.anchoredPosition = new Vector2(0f, -70f);
        }

        public void Show(string status, Color color)
        {
            m_countdown.text = "";
            m_status.text = status;
            m_status.color = color;
            m_status.rectTransform.anchoredPosition = Vector2.zero;
        }

        public void Dispose() => UnityEngine.Object.Destroy(m_root);
    }
}
