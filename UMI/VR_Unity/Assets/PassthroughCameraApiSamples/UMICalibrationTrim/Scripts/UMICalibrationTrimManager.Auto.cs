using PassthroughCameraSamples.CoordinateCalibration;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibrationTrim
{
    public sealed partial class UMICalibrationTrimManager
    {
        // 265 mm box: palm contact at waist-neutral source 175/228 rotation; compliant fingers.
        private const float AutoEeDistanceMeters = 0.286208765f;
        private Pose? m_autoLeftTracker;
        private Pose? m_autoRightTracker;
        private CoordinateCalibrationRuntimeAlignment.Snapshot m_autoCaptureAlignment;

        private void CaptureAutoTracker(bool right)
        {
            CoordinateCalibrationRuntimeAlignment.ObserveStream(m_frame);
            InvalidateAutoCapturesIfNeeded();
            if (m_target != TrimTarget.Auto || !m_headTracked ||
                !CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment) ||
                !TryResolveLockedWorldFromSteamVr(m_frame, alignment, out var worldFromSteamVr))
            {
                m_actionStatus = "AUTO CAPTURE BLOCKED: select Auto and apply coordinate with tracking";
                return;
            }

            if (!TryGetAutoTracker(worldFromSteamVr, right ? m_rightBase : m_leftBase, out var tracker))
            {
                m_actionStatus = "AUTO CAPTURE BLOCKED: required UMI tracker unavailable";
                return;
            }

            m_autoCaptureAlignment = alignment;
            if (right) m_autoRightTracker = tracker;
            else m_autoLeftTracker = tracker;
            m_actionStatus = $"AUTO {(right ? "RIGHT" : "LEFT")} CAPTURED (temporary pose)";
        }

        private void InvalidateAutoCapturesIfNeeded()
        {
            if (m_autoCaptureAlignment == null ||
                CoordinateCalibrationRuntimeAlignment.TryGet(out var alignment) &&
                ReferenceEquals(alignment, m_autoCaptureAlignment)) return;
            m_autoLeftTracker = null;
            m_autoRightTracker = null;
            m_autoCaptureAlignment = null;
            m_actionStatus = "AUTO CAPTURES CLEARED: coordinate changed; capture both again";
            RefreshButtonTitles();
        }

        private bool AutoCalibrate()
        {
            CoordinateCalibrationRuntimeAlignment.ObserveStream(m_frame);
            InvalidateAutoCapturesIfNeeded();
            if (m_target != TrimTarget.Auto || !m_autoLeftTracker.HasValue || !m_autoRightTracker.HasValue)
            {
                m_actionStatus = "AUTO BLOCKED: select Auto and capture both Left and Right";
                return false;
            }

            var robotBase = m_robotRoot == null ? null :
                DataCollectionManager.FindChild(m_robotRoot, "base_link");
            if (robotBase == null || m_rightAdjusted == null || m_leftAdjusted == null)
            {
                m_actionStatus = "AUTO BLOCKED: robot / UMI Calibration Trim unavailable";
                return false;
            }

            var rightTracker = m_autoRightTracker.Value;
            var leftTracker = m_autoLeftTracker.Value;
            var rightEe = HmdViveHandEyeSolver.Compose(rightTracker, m_rightAdjusted.TrackerFromMarker);
            var leftEe = HmdViveHandEyeSolver.Compose(leftTracker, m_leftAdjusted.TrackerFromMarker);
            if (!TrySolveAutoPositionTargets(rightTracker.position, leftTracker.position,
                    rightEe.position, leftEe.position, out var rightTarget, out var leftTarget))
            {
                m_actionStatus = "AUTO BLOCKED: coincident points / EE line parallel to midpoint plane";
                return false;
            }

            var candidate = new UmiCalibrationTrimSet
            {
                Right = new UmiCalibrationTrimTransform
                {
                    RotationDegrees = SolveAutoRotation(rightTracker, robotBase.rotation, m_rightBase, true),
                    TranslationMeters = SolveAutoPosition(rightTracker, m_rightBase, rightTarget)
                },
                Left = new UmiCalibrationTrimTransform
                {
                    RotationDegrees = SolveAutoRotation(leftTracker, robotBase.rotation, m_leftBase, false),
                    TranslationMeters = SolveAutoPosition(leftTracker, m_leftBase, leftTarget)
                }
            };

            m_trims = candidate;
            m_dirty = true;
            ApplyTrims();
            m_actionStatus = "AUTO CALIBRATION APPLIED / NOT SAVED";
            return true;
        }

        private bool TryGetAutoTracker(Pose worldFromSteamVr,
            UmiMarkerCalibrationRecord calibration, out Pose tracker)
        {
            tracker = default;
            if (!UmiMarkerCalibrationPoseResolver.TryResolveWorldEeWithWorldFromSteamVr(
                    m_frame, worldFromSteamVr, calibration, out var ee)) return false;
            tracker = HmdViveHandEyeSolver.Compose(ee,
                HmdViveHandEyeSolver.Inverse(calibration.TrackerFromMarker));
            return MarkerBoardCalibrationPoseUtility.Finite(tracker);
        }

        private static Vector3 SolveAutoRotation(Pose tracker, Quaternion worldBaseRotation,
            UmiMarkerCalibrationRecord calibration, bool right)
        {
            // Source 175/228 arm FK with waist yaw/roll/pitch zero: robot-base URDF (x,y,z,w).
            var targetUrdf = right
                ? new Quaternion(0.110943785f, -0.697421761f, 0.128339698f, 0.696292529f).normalized
                : new Quaternion(-0.125686529f, -0.698244641f, -0.126085939f, 0.693368339f).normalized;
            // Inverse of the publisher's URDF <-> Unity basis change, on both rotation axes.
            var targetUnity = Quaternion.LookRotation(
                UrdfToUnity(targetUrdf * Vector3.right),
                UrdfToUnity(targetUrdf * Vector3.forward));
            var correction = Quaternion.Inverse(tracker.rotation) * worldBaseRotation * targetUnity *
                             Quaternion.Inverse(calibration.TrackerFromMarker.rotation);
            var euler = correction.eulerAngles;
            return new Vector3(Mathf.DeltaAngle(0f, euler.x), Mathf.DeltaAngle(0f, euler.y),
                Mathf.DeltaAngle(0f, euler.z));
        }

        private static bool TrySolveAutoPositionTargets(Vector3 rightTracker, Vector3 leftTracker,
            Vector3 rightEe, Vector3 leftEe, out Vector3 rightTarget, out Vector3 leftTarget)
        {
            rightTarget = leftTarget = default;
            var trackerSpan = rightTracker - leftTracker;
            var eeSpan = rightEe - leftEe;
            if (trackerSpan.sqrMagnitude < 0.000001f || eeSpan.sqrMagnitude < 0.000001f) return false;
            var normal = trackerSpan.normalized;
            var direction = eeSpan.normalized;
            var denominator = Vector3.Dot(normal, direction);
            if (Mathf.Abs(denominator) < 0.0001f) return false;
            var midpoint = (rightTracker + leftTracker) * 0.5f;
            var center = leftEe + direction * (Vector3.Dot(normal, midpoint - leftEe) / denominator);
            var halfSpan = normal * (AutoEeDistanceMeters * 0.5f);
            rightTarget = center + halfSpan;
            leftTarget = center - halfSpan;
            return MarkerBoardCalibrationPoseUtility.Finite(new Pose(rightTarget, Quaternion.identity)) &&
                   MarkerBoardCalibrationPoseUtility.Finite(new Pose(leftTarget, Quaternion.identity));
        }

        private static Vector3 SolveAutoPosition(Pose tracker,
            UmiMarkerCalibrationRecord calibration, Vector3 worldTarget) =>
            Quaternion.Inverse(tracker.rotation) * (worldTarget - tracker.position) -
            calibration.TrackerFromMarker.position;

        private static Vector3 UrdfToUnity(Vector3 value) => new Vector3(-value.y, value.z, value.x);

    }
}
