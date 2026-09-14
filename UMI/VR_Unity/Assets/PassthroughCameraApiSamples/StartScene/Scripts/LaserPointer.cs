// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using Meta.XR.Samples;
using UnityEngine;

namespace PassthroughCameraSamples.StartScene
{
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class LaserPointer : OVRCursor
    {
        public GameObject CursorVisual;
        private LineRenderer m_lineRenderer;
        private Transform m_pointerOverride;

        private void Awake() => m_lineRenderer = GetComponent<LineRenderer>();

        public override void SetCursorRay(Transform t)
        {
            UpdatePointer(t.position, t.position + t.forward * 5f);
        }

        public override void SetCursorStartDest(Vector3 start, Vector3 dest, Vector3 normal)
        {
            UpdatePointer(start, dest);
        }

        public void SetPointerOverride(Transform pointer)
        {
            m_pointerOverride = pointer;
        }

        private void UpdatePointer(Vector3 start, Vector3 end)
        {
            m_lineRenderer.SetPosition(0, start);
            m_lineRenderer.SetPosition(1, end);
            CursorVisual.transform.position = end;
        }

        private void LateUpdate()
        {
            if (m_pointerOverride != null)
            {
                UpdatePointer(m_pointerOverride.position, m_pointerOverride.position + m_pointerOverride.forward * 5f);
            }
            var visible = m_pointerOverride != null || OVRInput.GetActiveController() != OVRInput.Controller.None;
            m_lineRenderer.enabled = visible;
            CursorVisual.SetActive(visible);
        }
    }
}
