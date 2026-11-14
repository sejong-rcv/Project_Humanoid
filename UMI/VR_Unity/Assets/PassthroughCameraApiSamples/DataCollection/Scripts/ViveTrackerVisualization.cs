using System;
using System.Collections.Generic;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    public sealed class ViveTrackerVisualization : IDisposable
    {
        private const float AxisLengthMeters = 0.14f;
        private readonly Transform m_head;
        private readonly Transform m_origin;
        private readonly GameObject m_model;
        private readonly Material m_meshMaterial;
        private readonly Material m_axisMaterial;
        private readonly Dictionary<string, Transform> m_trackers = new Dictionary<string, Transform>(StringComparer.Ordinal);
        private readonly Dictionary<string, TextMesh> m_labels = new Dictionary<string, TextMesh>(StringComparer.Ordinal);
        private string m_streamId;
        private string m_sourceOrigin;
        private bool m_placed;
        private bool m_wasAligned;

        public string Status { get; private set; } = "VIVE preview: waiting (unaligned)";

        public ViveTrackerVisualization(Transform owner, Transform head)
        {
            m_head = head;
            m_origin = new GameObject("ViveTrackingOrigin (unaligned preview)").transform;
            m_origin.SetParent(owner, false);
            m_model = Resources.Load<GameObject>("ViveTracker/vr_tracker_vive_3_0");
            var shader = Resources.Load<Shader>("ViveTracker/ViveTrackerPreview");
            var texture = Resources.Load<Texture2D>("ViveTracker/vr_tracker_vive_3_0_Diff");
            if (m_model == null || shader == null || texture == null)
            {
                Status = "VIVE preview ERROR: model, shader, or texture missing";
                Debug.LogError(Status);
                return;
            }
            m_meshMaterial = new Material(shader)
            {
                mainTexture = texture
            };
            m_meshMaterial.SetFloat("_Shading", 0f);
            m_axisMaterial = new Material(shader);
            m_axisMaterial.SetFloat("_Shading", 0f);
        }

        public void Update(ViveTrackerStatusFrame frame, Pose? worldFromSteamVr = null,
            bool requireAlignment = false, IReadOnlyCollection<string> includedRoles = null)
        {
            if (m_model == null || m_meshMaterial == null)
            {
                return;
            }
            if (requireAlignment && !worldFromSteamVr.HasValue)
            {
                Hide();
                Status = "VIVE mesh: hidden (alignment not applied)";
                return;
            }
            if (frame == null)
            {
                Hide();
                Status = "VIVE mesh: hidden (no fresh pose)";
                return;
            }
            if (frame.StreamId != m_streamId || frame.Origin != m_sourceOrigin)
            {
                ClearTrackers();
                m_streamId = frame.StreamId;
                m_sourceOrigin = frame.Origin;
                m_placed = false;
            }
            if (m_wasAligned != worldFromSteamVr.HasValue) m_placed = false;
            m_wasAligned = worldFromSteamVr.HasValue;
            if (worldFromSteamVr.HasValue)
            {
                var alignment = worldFromSteamVr.Value;
                m_origin.SetPositionAndRotation(alignment.position, alignment.rotation);
                m_origin.localScale = Vector3.one;
                m_origin.name = "ViveTrackingOrigin (calibrated)";
            }
            else if (!m_placed && frame.SteamVrPoses.Count > 0)
            {
                m_origin.name = "ViveTrackingOrigin (unaligned preview)";
                var center = Vector3.zero;
                foreach (var raw in frame.SteamVrPoses.Values)
                {
                    center += ViveTrackerStatusFrame.ToUnityPose(raw).position / frame.SteamVrPoses.Count;
                }
                var yaw = Quaternion.Euler(0f, m_head.eulerAngles.y, 0f);
                var target = m_head.position + yaw * new Vector3(0f, -0.2f, 1.2f);
                m_origin.SetPositionAndRotation(target - yaw * center, yaw);
                m_origin.localScale = Vector3.one;
                m_placed = true;
            }
            foreach (var tracker in m_trackers)
            {
                tracker.Value.gameObject.SetActive(frame.SteamVrPoses.ContainsKey(tracker.Key) &&
                    IncludesRole(frame, tracker.Key, includedRoles));
            }
            var visibleCount = 0;
            foreach (var entry in frame.SteamVrPoses)
            {
                if (!IncludesRole(frame, entry.Key, includedRoles)) continue;
                visibleCount++;
                if (!m_trackers.TryGetValue(entry.Key, out var tracker))
                {
                    tracker = CreateTracker(entry.Key);
                }
                var pose = ViveTrackerStatusFrame.ToUnityPose(entry.Value);
                tracker.SetLocalPositionAndRotation(pose.position, pose.rotation);
                tracker.gameObject.SetActive(true);
                var label = m_labels[entry.Key].transform;
                label.gameObject.SetActive(true);
                label.position = tracker.position + Vector3.up * 0.18f;
                label.rotation = m_head.rotation;
            }
            Status = $"VIVE: {visibleCount} axes + mesh " +
                (worldFromSteamVr.HasValue ? "(ALIGNED)" : "(UNALIGNED preview)");
        }

        private static bool IncludesRole(ViveTrackerStatusFrame frame, string serial,
            IReadOnlyCollection<string> includedRoles)
        {
            if (includedRoles == null) return true;
            if (!frame.Roles.TryGetValue(serial, out var role)) return false;
            foreach (var includedRole in includedRoles)
            {
                if (string.Equals(role, includedRole, StringComparison.Ordinal)) return true;
            }
            return false;
        }

        public void UpdateWorldPose(string label, Pose? worldPose)
        {
            Hide();
            if (m_model == null || m_meshMaterial == null) return;
            m_placed = false;
            m_wasAligned = false;
            if (!worldPose.HasValue)
            {
                Status = "VIVE marker-driven: waiting for marker / Quest tracking";
                return;
            }
            m_origin.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            m_origin.localScale = Vector3.one;
            m_origin.name = "ViveTrackingOrigin (marker-driven)";
            if (!m_trackers.TryGetValue(label, out var tracker)) tracker = CreateTracker(label);
            tracker.SetPositionAndRotation(worldPose.Value.position, worldPose.Value.rotation);
            tracker.gameObject.SetActive(true);
            m_labels[label].gameObject.SetActive(false);
            Status = "VIVE marker-driven: ACTIVE";
        }

        public void SetLabelsVisible(bool visible)
        {
            foreach (var label in m_labels.Values)
            {
                label.gameObject.SetActive(visible && label.transform.parent.gameObject.activeInHierarchy);
            }
        }

        public void UpdateWorldPoses(IReadOnlyDictionary<string, Pose> worldPoses, string source)
        {
            Hide();
            if (m_model == null || m_meshMaterial == null)
            {
                return;
            }

            m_placed = false;
            m_wasAligned = false;
            if (worldPoses == null || worldPoses.Count == 0)
            {
                Status = source + ": waiting for current calibrated tracker pose";
                return;
            }

            m_origin.SetPositionAndRotation(Vector3.zero, Quaternion.identity);
            m_origin.localScale = Vector3.one;
            m_origin.name = "ViveTrackingOrigin (UMI EE calibrated)";
            foreach (var entry in worldPoses)
            {
                if (!m_trackers.TryGetValue(entry.Key, out var tracker))
                {
                    tracker = CreateTracker(entry.Key);
                }

                tracker.SetPositionAndRotation(entry.Value.position, entry.Value.rotation);
                tracker.gameObject.SetActive(true);
                m_labels[entry.Key].gameObject.SetActive(false);
            }

            Status = source + ": " + worldPoses.Count + " EE axes + mesh (APPLIED)";
        }

        private Transform CreateTracker(string serial)
        {
            var tracker = new GameObject("ViveTracker " + serial).transform;
            tracker.SetParent(m_origin, false);
            var mesh = UnityEngine.Object.Instantiate(m_model, tracker);
            mesh.name = "VIVE Tracker 3.0 mesh";
            mesh.transform.localRotation = Quaternion.Euler(0f, 180f, 0f);
            foreach (var renderer in mesh.GetComponentsInChildren<Renderer>())
            {
                renderer.sharedMaterial = m_meshMaterial;
            }
            var colors = new[] { Color.red, Color.green, Color.blue };
            var directions = new[] { Vector3.right, Vector3.up, Vector3.forward };
            var names = new[] { "+X", "+Y", "+Z" };
            for (var i = 0; i < 3; i++)
            {
                var axis = new GameObject(names[i]);
                axis.transform.SetParent(tracker, false);
                var line = axis.AddComponent<LineRenderer>();
                line.sharedMaterial = m_axisMaterial;
                line.useWorldSpace = false;
                line.startColor = line.endColor = colors[i];
                line.widthMultiplier = 0.004f;
                line.positionCount = 2;
                line.SetPosition(0, Vector3.zero);
                line.SetPosition(1, directions[i] * AxisLengthMeters);
            }
            var label = new GameObject("SerialLabel").AddComponent<TextMesh>();
            label.transform.SetParent(tracker, false);
            label.transform.localScale = Vector3.one * 0.0045f;
            label.fontSize = 32;
            label.anchor = TextAnchor.MiddleCenter;
            label.alignment = TextAlignment.Center;
            label.text = serial;
            label.color = Color.white;
            m_trackers.Add(serial, tracker);
            m_labels.Add(serial, label);
            return tracker;
        }

        public void Hide()
        {
            foreach (var tracker in m_trackers.Values)
            {
                if (tracker != null) tracker.gameObject.SetActive(false);
            }
        }

        private void ClearTrackers()
        {
            Hide();
            foreach (var tracker in m_trackers.Values)
            {
                Release(tracker.gameObject);
            }
            m_trackers.Clear();
            m_labels.Clear();
        }

        public void Dispose()
        {
            Hide();
            if (m_origin != null) Release(m_origin.gameObject);
            Release(m_meshMaterial);
            Release(m_axisMaterial);
        }

        private static void Release(UnityEngine.Object value)
        {
            if (Application.isPlaying) UnityEngine.Object.Destroy(value);
            else UnityEngine.Object.DestroyImmediate(value);
        }
    }
}
