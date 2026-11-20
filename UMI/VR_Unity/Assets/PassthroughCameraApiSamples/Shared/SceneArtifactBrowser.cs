using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using UnityEngine;

namespace PassthroughCameraSamples
{
    public sealed class SceneArtifactInputGate
    {
        private int m_consumedFrame = -1;
        private bool m_waitForRelease;

        public bool Blocks(int frame) => m_waitForRelease || m_consumedFrame == frame;

        public void Consume(int frame, bool waitForRelease = false)
        {
            m_consumedFrame = frame;
            m_waitForRelease |= waitForRelease;
        }

        public bool PollRelease(bool buttonsHeld, int frame)
        {
            if (!m_waitForRelease) return Blocks(frame);
            m_consumedFrame = frame;
            if (!buttonsHeld) m_waitForRelease = false;
            return true;
        }
    }

    public sealed class SceneArtifactBrowser : IDisposable
    {
        private const int RowsPerPage = 4;
        private static readonly Color Surface = new Color(0.025f, 0.04f, 0.06f);
        private static readonly Color RowColor = new Color(0.07f, 0.11f, 0.16f);
        private static readonly Color Accent = new Color(0.08f, 0.29f, 0.40f);
        private static readonly Color Secondary = new Color(0.74f, 0.82f, 0.89f);
        private sealed class Button
        {
            public Collider Collider;
            public Renderer Renderer;
            public TextMesh Label;
            public Action Click;
            public bool Selected;
            public bool Primary;
            public bool Enabled = true;
        }

        private readonly GameObject m_root;
        private readonly GameObject m_panel;
        private readonly Material m_material;
        private readonly List<Button> m_buttons = new List<Button>();
        private readonly List<Button> m_tabs = new List<Button>();
        private readonly List<Button> m_rows = new List<Button>();
        private readonly List<SceneArtifactGroup> m_groups;
        private readonly MaterialPropertyBlock m_color = new MaterialPropertyBlock();
        private readonly Button m_open;
        private readonly Button m_load;
        private readonly Button m_previous;
        private readonly Button m_next;
        private readonly TextMesh m_details;
        private readonly TextMesh m_pageLabel;
        private readonly TextMesh m_hint;
        private readonly LineRenderer[] m_rays = new LineRenderer[2];
        private readonly SceneArtifactInputGate m_inputGate = new SceneArtifactInputGate();
        private List<SceneArtifactEntry> m_entries = new List<SceneArtifactEntry>();
        private int m_group;
        private int m_page;
        private int m_selected = -1;
        private string m_message;
        public bool IsOpen { get; private set; }
        public bool BlocksSceneInput => IsOpen || m_inputGate.Blocks(Time.frameCount);
        public event Action<bool> VisibilityChanged;

        public SceneArtifactBrowser(Transform head, string sceneTitle, params SceneArtifactGroup[] groups)
        {
            m_groups = groups.ToList();
            m_root = new GameObject("SavedArtifacts");
            m_root.transform.SetParent(head, false);
            m_root.transform.localPosition = new Vector3(0f, 0f, 0.6f);
            m_root.transform.localScale = Vector3.one * (2f / 3f);
            m_material = new Material(Shader.Find("Unlit/Color"));
            m_open = MakeButton(m_root.transform, "Saved results...", new Vector2(-0.28f, 0.44f),
                new Vector2(0.30f, 0.065f), () => Open());
            m_open.Collider.transform.localPosition += Vector3.forward * 0.2f;
            m_open.Label.transform.localPosition += Vector3.forward * 0.2f;
            m_open.Label.transform.localScale = Vector3.one * 0.005f;
            m_panel = new GameObject("SavedResultsPanel");
            m_panel.transform.SetParent(m_root.transform, false);
            var background = GameObject.CreatePrimitive(PrimitiveType.Cube);
            background.name = "Panel";
            background.transform.SetParent(m_panel.transform, false);
            background.transform.localScale = new Vector3(1.08f, 0.98f, 0.012f);
            background.transform.localPosition = Vector3.forward * 0.025f;
            if (Application.isPlaying) UnityEngine.Object.Destroy(background.GetComponent<Collider>());
            else UnityEngine.Object.DestroyImmediate(background.GetComponent<Collider>());
            background.GetComponent<Renderer>().sharedMaterial = m_material;
            Tint(background.GetComponent<Renderer>(), Surface);
            Text(m_panel.transform, "Saved results", new Vector2(-0.48f, 0.435f), 0.0056f, TextAnchor.MiddleLeft);
            Text(m_panel.transform, sceneTitle, new Vector2(-0.48f, 0.385f), 0.0035f, TextAnchor.MiddleLeft).color = Secondary;
            MakeButton(m_panel.transform, "Close  B", new Vector2(0.405f, 0.425f), new Vector2(0.19f, 0.065f), Close);
            for (var index = 0; index < groups.Length; index++)
            {
                var group = index;
                var width = 0.98f / groups.Length;
                m_tabs.Add(MakeButton(m_panel.transform, groups[index].Title,
                    new Vector2(-0.49f + width * (index + 0.5f), 0.305f), new Vector2(width - 0.016f, 0.066f),
                    () => SelectGroup(group)));
            }
            for (var index = 0; index < RowsPerPage; index++)
            {
                var row = index;
                var button = MakeButton(m_panel.transform, "", new Vector2(0f, 0.205f - 0.098f * index),
                    new Vector2(0.98f, 0.084f), () => SelectEntry(m_page * RowsPerPage + row));
                button.Label.anchor = TextAnchor.MiddleLeft;
                button.Label.alignment = TextAlignment.Left;
                button.Label.transform.localPosition += Vector3.left * 0.46f;
                button.Label.transform.localScale = Vector3.one * 0.0035f;
                m_rows.Add(button);
            }
            m_details = Text(m_panel.transform, "", new Vector2(-0.48f, -0.165f), 0.0034f, TextAnchor.UpperLeft);
            m_hint = Text(m_panel.transform, "Point + trigger / pinch   |   Stick: select   A: load   B: close",
                new Vector2(-0.48f, -0.455f), 0.0029f, TextAnchor.MiddleLeft);
            m_hint.color = Secondary;
            m_previous = MakeButton(m_panel.transform, "Prev  X", new Vector2(-0.39f, -0.385f), new Vector2(0.19f, 0.066f), () => Page(-1));
            m_next = MakeButton(m_panel.transform, "Next  Y", new Vector2(-0.17f, -0.385f), new Vector2(0.19f, 0.066f), () => Page(1));
            m_pageLabel = Text(m_panel.transform, "", new Vector2(0.025f, -0.385f), 0.0032f, TextAnchor.MiddleCenter);
            m_load = MakeButton(m_panel.transform, "Load selected  A", new Vector2(0.335f, -0.385f), new Vector2(0.31f, 0.066f), LoadSelected);
            m_load.Primary = true;
            m_load.Label.fontStyle = FontStyle.Bold;
            for (var index = 0; index < 2; index++)
            {
                var ray = new GameObject("SavedResultsRay").AddComponent<LineRenderer>();
                ray.transform.SetParent(m_root.transform, false);
                ray.sharedMaterial = m_material;
                ray.startColor = ray.endColor = Color.cyan;
                ray.widthMultiplier = 0.003f;
                ray.positionCount = 2;
                ray.enabled = false;
                m_rays[index] = ray;
            }
            m_panel.SetActive(false);
        }

        public void Open()
        {
            IsOpen = true;
            m_inputGate.Consume(Time.frameCount);
            m_open.Collider.gameObject.SetActive(false);
            m_open.Label.gameObject.SetActive(false);
            m_panel.SetActive(true);
            VisibilityChanged?.Invoke(true);
            SelectGroup(m_group);
        }

        public void SetVisible(bool visible)
        {
            if (!visible && IsOpen) Close();
            m_root.SetActive(visible);
        }

        public void Close()
        {
            IsOpen = false;
            m_inputGate.Consume(Time.frameCount, true);
            m_panel.SetActive(false);
            m_open.Collider.gameObject.SetActive(true);
            m_open.Label.gameObject.SetActive(true);
            foreach (var ray in m_rays) ray.enabled = false;
            VisibilityChanged?.Invoke(false);
        }

        public void SelectGroup(int index)
        {
            m_group = index;
            m_page = 0;
            m_selected = -1;
            m_message = null;
            try
            {
                m_entries = m_groups[index].Entries();
                m_selected = m_entries.FindIndex(entry => entry.Current);
                if (m_selected >= 0) m_page = m_selected / RowsPerPage;
            }
            catch (Exception error) when (SceneArtifactGroup.Expected(error))
            { m_entries.Clear(); m_message = "Cannot read saved results. Close this panel and check the scene folder."; }
            Refresh();
        }

        public void SelectEntry(int index)
        {
            if (index < 0 || index >= m_entries.Count) return;
            m_selected = index;
            m_page = index / RowsPerPage;
            m_message = null;
            Refresh();
        }

        public void LoadSelected()
        {
            if (m_selected < 0 || m_selected >= m_entries.Count) return;
            try
            {
                var error = m_groups[m_group].Apply(m_entries[m_selected]);
                if (error != null) { m_message = error; Refresh(); return; }
                SelectGroup(m_group);
                m_message = "Loaded. " + m_groups[m_group].Hint;
            }
            catch (Exception error) when (SceneArtifactGroup.Expected(error))
            { m_message = "Load failed. Check that the saved file is still available, then select again."; }
            Refresh();
        }

        private void Page(int delta)
        {
            m_page = Mathf.Clamp(m_page + delta, 0, Mathf.Max(0, (m_entries.Count - 1) / RowsPerPage));
            m_selected = -1;
            m_message = null;
            Refresh();
        }

        private void Refresh()
        {
            var group = m_groups[m_group];
            for (var index = 0; index < m_tabs.Count; index++)
            {
                m_tabs[index].Selected = index == m_group;
                m_tabs[index].Label.text = (index == m_group ? "> " : "") + m_groups[index].Title;
            }
            for (var row = 0; row < RowsPerPage; row++)
            {
                var index = m_page * RowsPerPage + row;
                var exists = index < m_entries.Count;
                var button = m_rows[row];
                button.Collider.gameObject.SetActive(exists);
                button.Label.gameObject.SetActive(exists);
                if (!exists) continue;
                var entry = m_entries[index];
                button.Selected = m_selected == index;
                button.Label.text = (button.Selected ? "> " : "   ") + entry.Title + (entry.Current ? "  [Current]" : "") +
                    "\n   " + (entry.Error == null ? entry.Detail : "Unavailable - select for details");
            }
            var selected = m_selected >= 0 && m_selected < m_entries.Count ? m_entries[m_selected] : null;
            m_load.Enabled = !group.ReadOnly && selected != null && selected.Error == null;
            m_load.Label.text = group.ReadOnly ? "Diagnostic only" : "Load selected  A";
            m_previous.Enabled = m_page > 0;
            m_next.Enabled = (m_page + 1) * RowsPerPage < m_entries.Count;
            m_pageLabel.text = $"{m_page + 1}/{Mathf.Max(1, (m_entries.Count + RowsPerPage - 1) / RowsPerPage)}";
            var message = m_message ?? selected?.Error ?? group.Notice?.Invoke() ?? group.Hint;
            if (m_entries.Count == 0 && m_message == null) message = group.MissingResultMessage;
            m_details.text = Wrap((selected?.Error == null && selected?.Description != null ? selected.Description + "  |  " : "") + message, 67, 6);
            foreach (var button in m_buttons) Paint(button, false);
        }

        public bool Poll(Transform left, Transform right, bool leftPressed, bool rightPressed)
        {
            if (!m_root.activeSelf) return false;
            const OVRInput.RawButton releaseButtons = OVRInput.RawButton.A | OVRInput.RawButton.B |
                OVRInput.RawButton.X | OVRInput.RawButton.Y | OVRInput.RawButton.LIndexTrigger | OVRInput.RawButton.RIndexTrigger;
            if (!IsOpen && m_inputGate.PollRelease(OVRInput.Get(releaseButtons), Time.frameCount)) return true;
            var wasOpen = IsOpen;
            if (IsOpen && OVRInput.GetDown(OVRInput.RawButton.B)) { Close(); return true; }
            if (IsOpen)
            {
                if (OVRInput.GetDown(OVRInput.RawButton.X)) Page(-1);
                if (OVRInput.GetDown(OVRInput.RawButton.Y)) Page(1);
                if (OVRInput.GetDown(OVRInput.RawButton.RThumbstickDown)) SelectEntry(m_selected < 0 ? m_page * RowsPerPage : Mathf.Min(m_entries.Count - 1, m_selected + 1));
                if (OVRInput.GetDown(OVRInput.RawButton.RThumbstickUp)) SelectEntry(m_selected < 0 ? m_page * RowsPerPage : Mathf.Max(0, m_selected - 1));
                if (!leftPressed && !rightPressed && m_load.Enabled && OVRInput.GetDown(OVRInput.RawButton.A)) LoadSelected();
            }
            Action clicked = null;
            foreach (var button in m_buttons)
            {
                if (!button.Collider.gameObject.activeInHierarchy) continue;
                var leftHit = Hits(left, button.Collider);
                var rightHit = Hits(right, button.Collider);
                Paint(button, leftHit || rightHit);
                if (button.Enabled && (leftHit && leftPressed || rightHit && rightPressed)) clicked = button.Click;
            }
            if (clicked != null) { m_inputGate.Consume(Time.frameCount); clicked(); }
            UpdateRay(m_rays[0], left);
            UpdateRay(m_rays[1], right);
            return wasOpen || BlocksSceneInput;
        }

        private void UpdateRay(LineRenderer line, Transform source)
        {
            line.enabled = IsOpen && source != null;
            if (!line.enabled) return;
            line.SetPosition(0, source.position);
            line.SetPosition(1, source.position + source.forward * 1.2f);
        }

        private static bool Hits(Transform source, Collider target) => source != null &&
            target.Raycast(new Ray(source.position, source.forward), out _, 4f);

        private Button MakeButton(Transform parent, string title, Vector2 position, Vector2 size, Action click)
        {
            var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
            cube.name = title.Length == 0 ? "SavedResultRow" : title;
            cube.transform.SetParent(parent, false);
            cube.transform.localPosition = new Vector3(position.x, position.y, 0f);
            cube.transform.localScale = new Vector3(size.x, size.y, 0.008f);
            var button = new Button { Collider = cube.GetComponent<Collider>(), Renderer = cube.GetComponent<Renderer>(),
                Label = Text(parent, title, position, 0.0035f, TextAnchor.MiddleCenter), Click = click };
            button.Renderer.sharedMaterial = m_material;
            m_buttons.Add(button);
            Paint(button, false);
            return button;
        }

        private static TextMesh Text(Transform parent, string value, Vector2 position, float scale, TextAnchor anchor)
        {
            var text = new GameObject("Label").AddComponent<TextMesh>();
            text.transform.SetParent(parent, false);
            text.transform.localPosition = new Vector3(position.x, position.y, -0.012f);
            text.transform.localScale = Vector3.one * scale;
            text.fontSize = 48;
            text.anchor = anchor;
            text.alignment = anchor == TextAnchor.UpperLeft || anchor == TextAnchor.MiddleLeft ? TextAlignment.Left : TextAlignment.Center;
            text.richText = false;
            text.text = value;
            text.color = Color.white;
            return text;
        }

        private void Paint(Button button, bool hovered)
        {
            Tint(button.Renderer, !button.Enabled ? Surface : button.Primary || button.Selected ? Accent : hovered ? new Color(0.13f, 0.22f, 0.31f) : RowColor);
            button.Label.color = button.Enabled ? Color.white : Secondary;
        }

        private void Tint(Renderer renderer, Color color)
        {
            m_color.SetColor("_Color", color);
            renderer.SetPropertyBlock(m_color);
        }

        private static string Wrap(string value, int columns, int lines)
        {
            var result = new StringBuilder();
            var width = 0;
            var count = 1;
            foreach (var word in value.Split(' '))
            {
                if (width > 0 && width + word.Length + 1 > columns)
                { if (++count > lines) { result.Append("..."); break; } result.Append('\n'); width = 0; }
                if (width > 0) { result.Append(' '); width++; }
                result.Append(word); width += word.Length;
            }
            return result.ToString();
        }

        public void Dispose()
        {
            if (Application.isPlaying) { UnityEngine.Object.Destroy(m_root); UnityEngine.Object.Destroy(m_material); }
            else { UnityEngine.Object.DestroyImmediate(m_root); UnityEngine.Object.DestroyImmediate(m_material); }
        }
    }
}
