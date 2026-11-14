using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.DataCollection;
using UnityEngine;

namespace PassthroughCameraSamples.CoordinateCalibration
{
    public sealed class CoordinateCalibrationRuntimeAlignment : MonoBehaviour
    {
        public sealed class Snapshot
        {
            public Pose WorldFromSteamVr { get; }
            public Pose WorldMarker { get; }
            public string StreamId { get; }
            public string Origin { get; }
            public Vector3 RotationTrimDegrees { get; }
            public bool HasRotationTrim { get; }

            internal Snapshot(Pose worldFromSteamVr, Pose worldMarker, string streamId, string origin,
                Vector3 rotationTrimDegrees, bool hasRotationTrim)
            {
                WorldFromSteamVr = worldFromSteamVr;
                WorldMarker = worldMarker;
                StreamId = streamId;
                Origin = origin;
                RotationTrimDegrees = rotationTrimDegrees;
                HasRotationTrim = hasRotationTrim;
            }
        }

        private static Snapshot s_snapshot;
        private static CoordinateCalibrationRuntimeAlignment s_monitor;
        private OVRDisplay m_display;

        public static string Status { get; private set; } = "NOT APPLIED (Coordinate Calibration required)";

        public static bool TryGet(out Snapshot snapshot)
        {
            snapshot = s_snapshot;
            return snapshot != null;
        }

        public static bool Publish(Pose worldFromSteamVr, Pose worldMarker, string streamId, string origin)
        {
            return Publish(worldFromSteamVr, worldMarker, streamId, origin, Vector3.zero, false);
        }

        public static bool Publish(Pose worldFromSteamVr, Pose worldMarker, string streamId, string origin,
            Vector3 rotationTrimDegrees)
        {
            return Publish(worldFromSteamVr, worldMarker, streamId, origin, rotationTrimDegrees, true);
        }

        public static bool Publish(Pose worldFromSteamVr, Pose worldMarker, string streamId, string origin,
            Vector3 rotationTrimDegrees, bool hasRotationTrim)
        {
            if (!MarkerBoardCalibrationPoseUtility.Finite(worldFromSteamVr) || !MarkerBoardCalibrationPoseUtility.Finite(worldMarker) ||
                !Finite(rotationTrimDegrees) || string.IsNullOrWhiteSpace(streamId) || string.IsNullOrWhiteSpace(origin))
            {
                Invalidate("invalid Coordinate Calibration alignment");
                return false;
            }
            if (Application.isPlaying && s_monitor == null)
            {
                var owner = new GameObject("Coordinate Calibration Runtime Alignment");
                DontDestroyOnLoad(owner);
                s_monitor = owner.AddComponent<CoordinateCalibrationRuntimeAlignment>();
            }
            s_snapshot = new Snapshot(worldFromSteamVr, worldMarker, streamId, origin, rotationTrimDegrees,
                hasRotationTrim);
            Status = "APPLIED (Coordinate Calibration session)";
            return true;
        }

        private static bool Finite(Vector3 value) =>
            !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) &&
            !float.IsNaN(value.z) && !float.IsInfinity(value.z);

        public static void Invalidate(string reason)
        {
            s_snapshot = null;
            Status = "NOT APPLIED (" + reason + ")";
        }

        public static void ObserveStream(ViveTrackerStatusFrame frame)
        {
            if (frame != null && s_snapshot != null &&
                (frame.StreamId != s_snapshot.StreamId || frame.Origin != s_snapshot.Origin))
                Invalidate("VIVE stream/origin changed; Coordinate Calibration reapply required");
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.SubsystemRegistration)]
        private static void ResetSession()
        {
            s_monitor = null;
            Invalidate("Coordinate Calibration required");
        }

        private void OnEnable()
        {
            OVRManager.TrackingLost += OnTrackingLost;
            OVRManager.VrFocusLost += OnTrackingLost;
            OVRManager.TrackingOriginChangePending += OnTrackingOriginChange;
            Update();
        }

        private void Update()
        {
            if (m_display == OVRManager.display) return;
            if (m_display != null) m_display.RecenteredPose -= OnRecentered;
            m_display = OVRManager.display;
            if (m_display != null) m_display.RecenteredPose += OnRecentered;
        }

        private void OnApplicationPause(bool paused)
        {
            if (paused) Invalidate("application paused; Coordinate Calibration reapply required");
        }

        private void OnRecentered() => Invalidate("Quest recentered; Coordinate Calibration reapply required");
        private void OnTrackingLost() => Invalidate("Quest tracking lost; Coordinate Calibration reapply required");
        private void OnTrackingOriginChange(OVRManager.TrackingOrigin origin, OVRPose? previousPose) =>
            Invalidate("Quest origin changed; Coordinate Calibration reapply required");

        private void OnDisable()
        {
            OVRManager.TrackingLost -= OnTrackingLost;
            OVRManager.VrFocusLost -= OnTrackingLost;
            OVRManager.TrackingOriginChangePending -= OnTrackingOriginChange;
            if (m_display != null) m_display.RecenteredPose -= OnRecentered;
            m_display = null;
        }
    }
}
