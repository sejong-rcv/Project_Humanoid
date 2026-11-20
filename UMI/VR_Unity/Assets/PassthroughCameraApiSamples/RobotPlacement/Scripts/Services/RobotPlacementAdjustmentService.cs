// Copyright (c) Meta Platforms, Inc. and affiliates.

using UnityEngine;

namespace PassthroughCameraSamples.RobotPlacement
{
    internal sealed class RobotPlacementAdjustmentService
    {
        private readonly bool m_enabled;
        private readonly float m_rotationAdjustDegreesPerSecond;
        private readonly float m_translationAdjustMetersPerSecond;
        private readonly bool m_groundPlaneOnly;
        private readonly bool m_discreteTranslation;

        private Quaternion m_rotationAdjustment = Quaternion.identity;
        private Vector3 m_translationAdjustment;
        private AdjustmentMode m_mode = AdjustmentMode.Rotation;
        private AdjustmentAxis m_axis = AdjustmentAxis.X;
        private float m_nextAutosaveTime;
        private bool m_resetChordActive;

        public string ModeName => m_mode.ToString();
        public string AxisName => m_axis.ToString();

        public string CurrentAdjustmentStatus(PoseValue original)
        {
            var axis = AxisVector(m_axis);
            if (m_mode == AdjustmentMode.Rotation)
                return $"Rotation {m_axis} {Mathf.DeltaAngle(0f, Vector3.Dot(m_rotationAdjustment.eulerAngles, axis)):F1} deg";
            var localOffset = Quaternion.Inverse(original.rotation * m_rotationAdjustment) * m_translationAdjustment;
            return $"Translation {m_axis} {Vector3.Dot(localOffset, axis) * 1000f:F1} mm";
        }

        public RobotPlacementAdjustmentService(
            bool enabled,
            float rotationAdjustDegreesPerSecond,
            float translationAdjustMetersPerSecond,
            bool groundPlaneOnly = false,
            bool discreteTranslation = false)
        {
            m_enabled = enabled;
            m_rotationAdjustDegreesPerSecond = rotationAdjustDegreesPerSecond;
            m_translationAdjustMetersPerSecond = translationAdjustMetersPerSecond;
            m_groundPlaneOnly = groundPlaneOnly;
            m_discreteTranslation = discreteTranslation;
            if (groundPlaneOnly) m_axis = AdjustmentAxis.Y;
        }

        public void Initialize(PoseValue original, PoseValue effective)
        {
            m_translationAdjustment = effective.position - original.position;
            m_rotationAdjustment = Quaternion.Inverse(original.rotation) * effective.rotation;
        }

        public RobotPlacementAdjustmentUpdate Poll(PoseValue initialVrRobotBase)
        {
            if (!m_enabled)
            {
                return NeutralUpdate(initialVrRobotBase);
            }

            var aHeld = OVRInput.Get(OVRInput.RawButton.A);
            var bHeld = OVRInput.Get(OVRInput.RawButton.B);
            if (aHeld && bHeld)
            {
                m_resetChordActive = true;
                m_rotationAdjustment = Quaternion.identity;
                m_translationAdjustment = Vector3.zero;
                return new RobotPlacementAdjustmentUpdate(
                    true,
                    false,
                    true,
                    true,
                    CurrentPose(initialVrRobotBase),
                    "controller reset");
            }

            if (m_resetChordActive)
            {
                if (!aHeld && !bHeld)
                {
                    m_resetChordActive = false;
                }

                return NeutralUpdate(initialVrRobotBase);
            }

            if (OVRInput.GetDown(OVRInput.RawButton.Y))
            {
                m_mode = m_mode == AdjustmentMode.Rotation
                    ? AdjustmentMode.Translation
                    : AdjustmentMode.Rotation;
                if (m_groundPlaneOnly) m_axis = m_mode == AdjustmentMode.Rotation ? AdjustmentAxis.Y : AdjustmentAxis.X;
                return new RobotPlacementAdjustmentUpdate(
                    true,
                    false,
                    false,
                    true,
                    CurrentPose(initialVrRobotBase),
                    "");
            }

            if (OVRInput.GetDown(OVRInput.RawButton.X))
            {
                m_axis = NextAxis(m_axis);
                return new RobotPlacementAdjustmentUpdate(
                    true,
                    false,
                    false,
                    true,
                    CurrentPose(initialVrRobotBase),
                    "");
            }

            var translationStep = m_discreteTranslation && m_mode == AdjustmentMode.Translation;
            var direction = 0f;
            if (translationStep ? OVRInput.GetDown(OVRInput.RawButton.A) : aHeld)
            {
                direction += 1f;
            }
            if (translationStep ? OVRInput.GetDown(OVRInput.RawButton.B) : bHeld)
            {
                direction -= 1f;
            }
            if (Mathf.Approximately(direction, 0f))
            {
                if (OVRInput.GetUp(OVRInput.RawButton.A) || OVRInput.GetUp(OVRInput.RawButton.B))
                {
                    return new RobotPlacementAdjustmentUpdate(
                        false,
                        true,
                        false,
                        true,
                        CurrentPose(initialVrRobotBase),
                        "controller release");
                }

                return NeutralUpdate(initialVrRobotBase);
            }

            ApplyButtonAdjustment(initialVrRobotBase, direction);
            var saveRequested = translationStep || Time.unscaledTime >= m_nextAutosaveTime;
            if (saveRequested)
            {
                m_nextAutosaveTime = Time.unscaledTime + 0.25f;
            }

            return new RobotPlacementAdjustmentUpdate(
                true,
                saveRequested,
                false,
                false,
                CurrentPose(initialVrRobotBase),
                saveRequested ? "controller adjust" : "");
        }

        public PoseValue CurrentPose(PoseValue initialVrRobotBase)
        {
            return ApplyAdjustment(
                initialVrRobotBase,
                m_translationAdjustment,
                m_rotationAdjustment);
        }

        internal static PoseValue ApplyAdjustment(
            PoseValue initialVrRobotBase,
            Vector3 translationAdjustment,
            Quaternion rotationAdjustment)
        {
            return new PoseValue(
                initialVrRobotBase.position + translationAdjustment,
                initialVrRobotBase.rotation * rotationAdjustment);
        }

        private void ApplyButtonAdjustment(PoseValue initialVrRobotBase, float direction)
        {
            if (m_mode == AdjustmentMode.Rotation)
            {
                var degrees = direction * m_rotationAdjustDegreesPerSecond * Time.unscaledDeltaTime;
                m_rotationAdjustment = NormalizeQuaternion(
                    m_rotationAdjustment * Quaternion.AngleAxis(degrees, AxisVector(m_axis)));
                return;
            }

            var meters = direction * m_translationAdjustMetersPerSecond * Time.unscaledDeltaTime;
            if (m_discreteTranslation)
            {
                var squeezeHeld = OVRInput.Get(OVRInput.RawButton.LHandTrigger | OVRInput.RawButton.RHandTrigger);
                meters = direction * (squeezeHeld ? 0.03f : 0.001f);
            }
            var adjustedRotation = initialVrRobotBase.rotation * m_rotationAdjustment;
            m_translationAdjustment += adjustedRotation * AxisVector(m_axis) * meters;
        }

        private static RobotPlacementAdjustmentUpdate NeutralUpdate(PoseValue initialVrRobotBase)
        {
            return new RobotPlacementAdjustmentUpdate(
                false,
                false,
                false,
                false,
                initialVrRobotBase,
                "");
        }

        private AdjustmentAxis NextAxis(AdjustmentAxis axis)
        {
            if (m_groundPlaneOnly)
                return m_mode == AdjustmentMode.Rotation ? AdjustmentAxis.Y :
                    axis == AdjustmentAxis.X ? AdjustmentAxis.Z : AdjustmentAxis.X;
            return axis switch
            {
                AdjustmentAxis.X => AdjustmentAxis.Y,
                AdjustmentAxis.Y => AdjustmentAxis.Z,
                _ => AdjustmentAxis.X
            };
        }

        private static Vector3 AxisVector(AdjustmentAxis axis)
        {
            return axis switch
            {
                AdjustmentAxis.X => Vector3.right,
                AdjustmentAxis.Y => Vector3.up,
                _ => Vector3.forward
            };
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(
                rotation.x * rotation.x +
                rotation.y * rotation.y +
                rotation.z * rotation.z +
                rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(
                rotation.x / length,
                rotation.y / length,
                rotation.z / length,
                rotation.w / length);
        }

        private enum AdjustmentMode
        {
            Rotation,
            Translation
        }

        private enum AdjustmentAxis
        {
            X,
            Y,
            Z
        }
    }

    internal readonly struct RobotPlacementAdjustmentUpdate
    {
        public readonly bool poseChanged;
        public readonly bool saveRequested;
        public readonly bool resetRequested;
        public readonly bool statusChanged;
        public readonly PoseValue pose;
        public readonly string saveReason;

        public RobotPlacementAdjustmentUpdate(
            bool poseChanged,
            bool saveRequested,
            bool resetRequested,
            bool statusChanged,
            PoseValue pose,
            string saveReason)
        {
            this.poseChanged = poseChanged;
            this.saveRequested = saveRequested;
            this.resetRequested = resetRequested;
            this.statusChanged = statusChanged;
            this.pose = pose;
            this.saveReason = saveReason;
        }
    }

    internal readonly struct PoseValue
    {
        public static readonly PoseValue Identity = new(Vector3.zero, Quaternion.identity);

        public readonly Vector3 position;
        public readonly Quaternion rotation;

        public PoseValue(Vector3 position, Quaternion rotation)
        {
            this.position = position;
            this.rotation = NormalizeQuaternion(rotation);
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(
                rotation.x * rotation.x +
                rotation.y * rotation.y +
                rotation.z * rotation.z +
                rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(
                rotation.x / length,
                rotation.y / length,
                rotation.z / length,
                rotation.w / length);
        }
    }
}
