// Copyright (c) Meta Platforms, Inc. and affiliates.
// Original Source code from Oculus Starter Samples (https://github.com/oculus-samples/Unity-StarterSamples)

using Meta.XR.Samples;
using UnityEngine;
using UnityEngine.EventSystems;

namespace PassthroughCameraSamples.StartScene
{
    [MetaCodeSample("PassthroughCameraApiSamples-StartScene")]
    public class StartSceneInputService : MonoBehaviour
    {
        private OVRCameraRig m_cameraRig;
        private OVRInputModule m_inputModule;

        private void Start()
        {
            m_cameraRig = FindFirstObjectByType<OVRCameraRig>();
            m_inputModule = FindFirstObjectByType<OVRInputModule>();
            if (m_cameraRig != null && m_inputModule != null)
            {
                SetRayTransform(m_cameraRig.rightHandAnchor);
            }
        }

        private void Update()
        {
            if (m_cameraRig == null || m_inputModule == null)
            {
                return;
            }

            if (HasLeftControllerInput())
            {
                SetRayTransform(m_cameraRig.leftHandAnchor);
            }
            else if (HasRightControllerInput())
            {
                SetRayTransform(m_cameraRig.rightHandAnchor);
            }
        }

        private void SetRayTransform(Transform rayTransform)
        {
            if (rayTransform != null)
            {
                m_inputModule.rayTransform = rayTransform;
            }
        }

        private static bool HasLeftControllerInput()
        {
            return OVRInput.GetDown(OVRInput.RawButton.X)
                   || OVRInput.GetDown(OVRInput.RawButton.Y)
                   || OVRInput.Get(OVRInput.RawButton.LIndexTrigger)
                   || OVRInput.Get(OVRInput.RawButton.LHandTrigger)
                   || OVRInput.Get(OVRInput.RawButton.LThumbstick);
        }

        private static bool HasRightControllerInput()
        {
            return OVRInput.GetDown(OVRInput.RawButton.A)
                   || OVRInput.GetDown(OVRInput.RawButton.B)
                   || OVRInput.Get(OVRInput.RawButton.RIndexTrigger)
                   || OVRInput.Get(OVRInput.RawButton.RHandTrigger)
                   || OVRInput.Get(OVRInput.RawButton.RThumbstick);
        }
    }
}
