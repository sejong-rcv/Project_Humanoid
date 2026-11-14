using System;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public sealed class MarkerBoardCalibrationHandInput : IDisposable
    {
        private readonly Transform m_trackingSpace;
        private readonly Transform[] m_pointers = new Transform[2];
        private readonly OVRPlugin.HandState[] m_states = new OVRPlugin.HandState[2];
        private readonly bool[] m_ready = new bool[2];
        private readonly bool[] m_released = new bool[2];
        private readonly bool[] m_pressed = new bool[2];

        public Transform Left => m_ready[0] ? m_pointers[0] : null;
        public Transform Right => m_ready[1] ? m_pointers[1] : null;
        public bool LeftPressed => m_pressed[0];
        public bool RightPressed => m_pressed[1];

        public MarkerBoardCalibrationHandInput(Transform head)
        {
            m_trackingSpace = head.GetComponentInParent<OVRCameraRig>()?.trackingSpace;
            for (var i = 0; i < 2; i++)
            {
                m_pointers[i] = new GameObject(i == 0 ? "LeftHandPointer" : "RightHandPointer").transform;
                m_pointers[i].SetParent(head, false);
            }
        }

        public void Update(bool headTracked)
        {
            for (var i = 0; i < 2; i++)
            {
                var available = headTracked && m_trackingSpace != null &&
                    OVRPlugin.GetHandState(OVRPlugin.Step.Render, (OVRPlugin.Hand)i, ref m_states[i]);
                ApplyState(i, available, m_states[i]);
            }
        }

        private void ApplyState(int index, bool available, OVRPlugin.HandState state)
        {
            const OVRPlugin.HandStatus required = OVRPlugin.HandStatus.HandTracked | OVRPlugin.HandStatus.InputStateValid;
            var valid = available && (state.Status & required) == required &&
                (state.Status & OVRPlugin.HandStatus.SystemGestureInProgress) == 0 &&
                state.HandConfidence == OVRPlugin.TrackingConfidence.High;
            m_ready[index] = valid;
            m_pressed[index] = false;
            if (!valid)
            {
                m_released[index] = false;
                return;
            }

            var pointer = state.PointerPose;
            m_pointers[index].SetPositionAndRotation(
                m_trackingSpace.TransformPoint(pointer.Position.FromFlippedZVector3f()),
                m_trackingSpace.rotation * pointer.Orientation.FromFlippedZQuatf());
            var pinching = (state.Pinches & OVRPlugin.HandFingerPinch.Index) != 0;
            m_pressed[index] = pinching && m_released[index];
            m_released[index] = !pinching;
        }

        public void Dispose()
        {
            foreach (var pointer in m_pointers)
            {
                if (pointer == null) continue;
                if (Application.isPlaying) UnityEngine.Object.Destroy(pointer.gameObject);
                else UnityEngine.Object.DestroyImmediate(pointer.gameObject);
            }
        }
    }
}
