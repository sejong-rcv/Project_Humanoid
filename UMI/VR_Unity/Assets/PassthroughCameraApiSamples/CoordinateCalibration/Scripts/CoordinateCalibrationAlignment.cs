using PassthroughCameraSamples.MarkerBoardCalibration;
using System;
using System.Collections.Generic;
using System.IO;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.CoordinateCalibration
{
    public sealed class CoordinateCalibrationAlignment
    {
        private enum Operation { None, Register, Reapply }
        private readonly List<Pose> m_markers = new List<Pose>();
        private readonly List<Pose> m_cameras = new List<Pose>();
        private readonly List<Pose> m_trackers = new List<Pose>();
        private readonly List<Pose> m_registrationMarkers = new List<Pose>();
        private readonly List<Pose> m_registrationTrackers = new List<Pose>();
        private readonly MarkerBoardCalibrationTrackerHistory m_trackerHistory = new MarkerBoardCalibrationTrackerHistory();
        private MarkerBoardCalibrationRecord m_mount;
        private CoordinateCalibrationRegistrationRecord m_fixed;
        private Pose m_worldFromSteamVr;
        private Pose m_levelWorldFromSteamVr;
        private Pose m_lastWorldMarker;
        private Pose m_fixedWorldAnkerWorld;
        private Pose m_lastWorldAnkerSteamVr;
        private Vector3 m_steamVrAnchor;
        private Vector3 m_questAnchor;
        private Vector3 m_rotationAdjustmentDegrees;
        private string m_root;
        private string m_streamId;
        private string m_origin;
        private bool m_sourceIsRelative;
        private Operation m_operation;
        private double m_started;
        private double m_windowStarted;
        private double m_lastAt;
        private long m_lastCameraSequence = -1;
        private long m_lastTrackerSequence = -1;
        private long m_lastRegistrationCameraSequence = -1;
        private long m_lastRegistrationTrackerSequence = -1;
        private bool m_fixedOriginConfirmed;
        private bool m_hasAppliedAnchor;
        private bool m_hasRotationTrim;
        private bool m_hasWorldAnkerLock;
        private bool m_worldAnkerLive;

        public bool HasMount => m_mount != null;
        public MarkerBoardCalibrationRecord Mount => m_mount;
        public bool HasFixedMarker => m_fixed != null;
        public bool IsApplied { get; private set; }
        public bool IsBusy => m_operation != Operation.None;
        public int RegistrationSampleCount => m_registrationMarkers.Count;
        public bool HasRotationTrim => m_hasRotationTrim;
        public Vector3 RotationAdjustmentDegrees => m_rotationAdjustmentDegrees;
        public string Status { get; private set; } = "NOT APPLIED (no mount file)";
        public Pose? WorldFromSteamVr => IsApplied ? m_worldFromSteamVr : (Pose?)null;
        public string TrackerSerial => m_mount?.TrackerSerial;
        public Pose? MarkerFromWorldAnker => m_mount?.MarkerFromWorldAnker;
        public bool HasWorldAnkerLock => m_hasWorldAnkerLock;
        public bool WorldAnkerLive => m_worldAnkerLive;
        public string WorldAnkerLockStatus => !m_hasWorldAnkerLock ? "NOT FIXED" :
            m_worldAnkerLive ? "FIXED (live)" : "FIXED (last received)";

        public void LoadLatest(string boardRoot, string coordinateRoot)
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("alignment loaded; marker reapply required");
            m_root = coordinateRoot;
            IsApplied = false;
            CancelOperation();
            ResetRegistrationSamples();
            m_fixed = null;
            m_rotationAdjustmentDegrees = Vector3.zero;
            m_hasRotationTrim = false;
            m_hasAppliedAnchor = false;
            ResetWorldAnkerLock();
            m_fixedOriginConfirmed = false;
            if (!MarkerBoardCalibrationStore.LoadLatestMount(boardRoot, out m_mount, out var status))
            { Status = status; return; }
            m_hasRotationTrim = MarkerBoardCalibrationStore.TryLoadRotationTrim(coordinateRoot, m_mount,
                out m_rotationAdjustmentDegrees);
            Status = MarkerBoardCalibrationStore.TryLoadFixedMarker(coordinateRoot, m_mount, out m_fixed, out var fixedStatus)
                ? fixedStatus : status + "; " + fixedStatus;
        }

        public void ObserveFrame(ViveTrackerStatusFrame frame)
        {
            CoordinateCalibrationRuntimeAlignment.ObserveStream(frame);
            if (IsApplied && !CoordinateCalibrationRuntimeAlignment.TryGet(out _)) InvalidateQuestOrigin();
            if (frame == null)
            {
                m_worldAnkerLive = false;
                return;
            }
            m_sourceIsRelative = frame.IsRelative;
            if (m_streamId == frame.StreamId && m_origin == frame.Origin)
            {
                UpdateWorldAnkerLock(frame);
                return;
            }
            var hadMetadata = m_streamId != null;
            m_streamId = frame.StreamId;
            m_origin = frame.Origin;
            IsApplied = false;
            m_hasAppliedAnchor = false;
            ResetWorldAnkerLock();
            CancelOperation();
            if (hadMetadata) ResetRegistrationSamples();
            m_fixedOriginConfirmed = m_fixed != null && !hadMetadata &&
                m_fixed.StreamId == m_streamId && m_fixed.Origin == m_origin;
            Status = m_fixed != null && !m_fixedOriginConfirmed
                ? "NOT APPLIED (stream/origin changed; confirm fixed origin or register again)"
                : HasMount ? "LOADED / NOT APPLIED" : "NOT APPLIED (no mount file)";
        }

        public bool RegisterAndApply(MarkerBoardCalibrationObservation observation, ViveTrackerStatusFrame frame, double now)
        {
            if (!HasMount) { Status = "NOT APPLIED (no mount calibration)"; return false; }
            ObserveFrame(frame);
            if (m_operation != Operation.Register) Start(Operation.Register, now);
            Update(observation, frame, now);
            return IsApplied;
        }

        public bool CaptureRegistrationSample(MarkerBoardCalibrationObservation observation,
            ViveTrackerStatusFrame frame, double now)
        {
            if (!HasMount) { Status = "CAPTURE BLOCKED (no mount calibration)"; return false; }
            ObserveFrame(frame);
            if (frame == null || !frame.Roles.TryGetValue(m_mount.TrackerSerial, out var role) ||
                role != MarkerBoardCalibrationStore.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(m_mount.TrackerSerial, out var raw))
            { Status = "CAPTURE BLOCKED (need valid serial-pinned WorldAnker)"; return false; }
            if (observation.Sequence < 0 || string.IsNullOrWhiteSpace(observation.CameraTimestamp) ||
                double.IsNaN(observation.ReceivedAt) || double.IsInfinity(observation.ReceivedAt) ||
                observation.ReceivedAt > now || now - observation.ReceivedAt > 0.5d ||
                !MarkerBoardCalibrationPoseUtility.Finite(observation.WorldMarker))
            { Status = "CAPTURE BLOCKED (need fresh marker detection)"; return false; }
            if (observation.Sequence <= m_lastRegistrationCameraSequence ||
                frame.Sequence <= m_lastRegistrationTrackerSequence)
            { Status = "CAPTURE BLOCKED (need new marker and WorldAnker frames)"; return false; }
            var tracker = ViveTrackerStatusFrame.ToUnityPose(raw);
            if (!MarkerBoardCalibrationPoseUtility.Finite(tracker))
            { Status = "CAPTURE BLOCKED (invalid WorldAnker pose)"; return false; }
            CancelOperation();
            CoordinateCalibrationRuntimeAlignment.Invalidate("manual registration sample captured");
            IsApplied = false;
            ResetWorldAnkerLock();
            m_registrationMarkers.Add(observation.WorldMarker);
            m_registrationTrackers.Add(tracker);
            m_lastRegistrationCameraSequence = observation.Sequence;
            m_lastRegistrationTrackerSequence = frame.Sequence;
            Status = $"CAPTURED {RegistrationSampleCount} manual samples";
            return true;
        }

        public bool RegisterAndApply()
        {
            if (!HasMount) { Status = "NOT APPLIED (no mount calibration)"; return false; }
            if (RegistrationSampleCount == 0)
            { Status = "NOT APPLIED (capture a sample first)"; return false; }
            var count = RegistrationSampleCount;
            SelectRegistrationInliers(out var markers, out var trackers);
            var rejected = count - markers.Count;
            CompleteRegistration(HmdViveHandEyeSolver.MeanPose(markers),
                HmdViveHandEyeSolver.MeanPose(trackers));
            if (!IsApplied) return false;
            ResetRegistrationSamples();
            Status = $"APPLIED ({markers.Count}/{count} samples; {rejected} outlier excluded)";
            return true;
        }

        public bool LockCurrentWorldAnker(ViveTrackerStatusFrame frame)
        {
            if (!IsApplied || !TryGetWorldAnker(frame, out var steamVrWorldAnker))
            {
                m_worldAnkerLive = false;
                Status = IsApplied
                    ? "APPLIED / WORLD ANKER LOCK FAILED (need current valid WorldAnker)"
                    : "WORLD ANKER LOCK FAILED (alignment not applied)";
                return false;
            }
            m_lastWorldAnkerSteamVr = steamVrWorldAnker;
            m_fixedWorldAnkerWorld = HmdViveHandEyeSolver.Compose(m_worldFromSteamVr, steamVrWorldAnker);
            m_hasWorldAnkerLock = true;
            m_worldAnkerLive = true;
            PublishAppliedAlignment();
            return true;
        }

        public bool AdjustRotation(Vector3 axis, float degrees)
        {
            if (!HasMount || string.IsNullOrWhiteSpace(m_root))
            { Status = "ROTATION TRIM BLOCKED (no mount calibration)"; return false; }
            if (!Finite(axis) || axis.sqrMagnitude < 0.5f || float.IsNaN(degrees) || float.IsInfinity(degrees))
            { Status = "ROTATION TRIM BLOCKED (invalid adjustment)"; return false; }
            var previous = m_rotationAdjustmentDegrees;
            var component = axis.normalized * degrees;
            m_rotationAdjustmentDegrees = new Vector3(
                Mathf.Clamp(previous.x + component.x, -10f, 10f),
                Mathf.Clamp(previous.y + component.y, -10f, 10f),
                Mathf.Clamp(previous.z + component.z, -10f, 10f));
            if (!SaveRotationAdjustment(previous)) return false;
            ApplyRotationAdjustmentIfReady();
            Status = RotationAdjustmentStatus();
            return true;
        }

        public bool ResetRotationAdjustment()
        {
            if (!HasMount || string.IsNullOrWhiteSpace(m_root))
            { Status = "ROTATION TRIM RESET BLOCKED (no mount calibration)"; return false; }
            var previous = m_rotationAdjustmentDegrees;
            m_rotationAdjustmentDegrees = Vector3.zero;
            if (!SaveRotationAdjustment(previous)) return false;
            ApplyRotationAdjustmentIfReady();
            Status = RotationAdjustmentStatus();
            return true;
        }

        public bool ReapplyFromMarker(MarkerBoardCalibrationObservation observation, double now)
        {
            if (!HasFixedMarker) { Status = "NOT APPLIED (no fixed marker registration)"; return false; }
            if (!m_fixedOriginConfirmed) { Status = "NOT APPLIED (confirm current fixed origin first)"; return false; }
            if (m_operation != Operation.Reapply) Start(Operation.Reapply, now);
            Update(observation, null, now);
            return IsApplied;
        }

        public void Update(MarkerBoardCalibrationObservation? observation, ViveTrackerStatusFrame frame, double now)
        {
            ObserveFrame(frame);
            if (m_operation == Operation.None) return;
            if (m_operation == Operation.Register) m_trackerHistory.Observe(frame, m_mount.TrackerSerial, now);
            if (now - m_started > 8d) { CancelOperation(); Status = "NOT APPLIED (stationary capture timed out)"; return; }
            if (!TryObserve(observation, frame, now, out var marker, out var camera, out var tracker)) return;
            var moved = m_markers.Count > 0 && (!Stable(m_markers[0], marker) || !Stable(m_cameras[0], camera) ||
                (m_operation == Operation.Register && !Stable(m_trackers[0], tracker)) || now - m_lastAt > 0.2d);
            if (moved) { ClearWindow(now); Status = "NOT APPLIED (movement detected; hold still)"; }
            m_markers.Add(marker);
            m_cameras.Add(camera);
            if (m_operation == Operation.Register) m_trackers.Add(tracker);
            m_lastCameraSequence = observation.Value.Sequence;
            if (frame != null) m_lastTrackerSequence = frame.Sequence;
            m_lastAt = now;
            Status = $"NOT APPLIED (hold still {Mathf.Clamp01((float)((now - m_windowStarted) / 0.8d)):P0})";
            if (now - m_windowStarted < 0.8d || m_markers.Count < 12) return;
            var markerMean = HmdViveHandEyeSolver.MeanPose(m_markers);
            if (m_operation == Operation.Register)
            {
                CompleteRegistration(markerMean, HmdViveHandEyeSolver.MeanPose(m_trackers));
                if (IsApplied) LockCurrentWorldAnker(frame);
            }
            else
            {
                var unconstrained = HmdViveHandEyeSolver.Compose(markerMean,
                    HmdViveHandEyeSolver.Inverse(m_fixed.SteamVrFromMarker));
                SetAppliedAlignment(LevelToQuestGravity(unconstrained,
                        m_fixed.SteamVrFromMarker.position, markerMean.position),
                    m_fixed.SteamVrFromMarker.position, markerMean.position, markerMean);
                IsApplied = true;
                CoordinateCalibrationRuntimeAlignment.Publish(m_worldFromSteamVr, markerMean, m_streamId, m_origin,
                    m_rotationAdjustmentDegrees, m_hasRotationTrim);
                CancelOperation();
                Status = "APPLIED (fixed marker; WorldAnker not required)";
            }
        }

        public bool ConfirmFixedOrigin(string streamId, string origin)
        {
            if (!HasFixedMarker || string.IsNullOrWhiteSpace(m_streamId) || streamId != m_streamId || origin != m_origin)
            { Status = "NOT APPLIED (confirmation does not match current stream/origin)"; return false; }
            m_fixedOriginConfirmed = true;
            CoordinateCalibrationRuntimeAlignment.Invalidate("fixed origin confirmed; marker reapply required");
            IsApplied = false;
            Status = "FIXED ORIGIN CONFIRMED / NOT APPLIED (marker reapply required)";
            return true;
        }

        public void InvalidateQuestOrigin()
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("Quest recentered; marker reapply required");
            IsApplied = false;
            m_hasAppliedAnchor = false;
            ResetWorldAnkerLock();
            CancelOperation();
            ResetRegistrationSamples();
            Status = HasFixedMarker ? "NOT APPLIED (Quest recentered; marker reapply required)" : "NOT APPLIED (Quest recentered)";
        }

        public void ClearAlignment()
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("alignment cleared");
            IsApplied = false;
            m_hasAppliedAnchor = false;
            ResetWorldAnkerLock();
            CancelOperation();
            ResetRegistrationSamples();
            Status = HasMount ? "LOADED / NOT APPLIED (alignment cleared)" : "NOT APPLIED (no mount file)";
        }

        public void CancelOperation()
        {
            m_operation = Operation.None;
            m_markers.Clear();
            m_cameras.Clear();
            m_trackers.Clear();
        }

        private void Start(Operation operation, double now)
        {
            CoordinateCalibrationRuntimeAlignment.Invalidate("alignment capture in progress");
            CancelOperation();
            m_operation = operation;
            m_started = now;
            m_windowStarted = now;
            m_lastCameraSequence = -1;
            m_lastTrackerSequence = -1;
            m_trackerHistory.Clear();
            IsApplied = false;
            ResetWorldAnkerLock();
        }

        private bool TryObserve(MarkerBoardCalibrationObservation? observation, ViveTrackerStatusFrame frame, double now,
            out Pose marker, out Pose camera, out Pose tracker)
        {
            marker = default; camera = default; tracker = default;
            if (!observation.HasValue) { Status = "NOT APPLIED (waiting for a fresh marker result)"; return false; }
            if (observation.Value.Sequence >= 0 && observation.Value.Sequence <= m_lastCameraSequence) return false;
            if (observation.Value.Sequence < 0 ||
                string.IsNullOrWhiteSpace(observation.Value.CameraTimestamp) ||
                double.IsNaN(observation.Value.ReceivedAt) || double.IsInfinity(observation.Value.ReceivedAt) ||
                observation.Value.ReceivedAt > now ||
                now - observation.Value.ReceivedAt > 0.5d ||
                !MarkerBoardCalibrationPoseUtility.Finite(observation.Value.WorldMarker) ||
                !MarkerBoardCalibrationPoseUtility.Finite(observation.Value.WorldCamera))
            { ClearWindow(now); Status = "NOT APPLIED (need fresh marker capture from this stationary window)"; return false; }
            if (observation.Value.ReceivedAt < m_windowStarted)
            { Status = "NOT APPLIED (waiting for post-start marker capture)"; return false; }
            marker = observation.Value.WorldMarker;
            camera = observation.Value.WorldCamera;
            if (m_operation != Operation.Register) return true;
            if (frame == null ||
                !frame.Roles.TryGetValue(m_mount.TrackerSerial, out var role) ||
                role != MarkerBoardCalibrationStore.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(m_mount.TrackerSerial, out var raw))
            { ClearWindow(now); Status = "NOT APPLIED (need fresh serial-pinned WorldAnker)"; return false; }
            if (frame.Sequence <= m_lastTrackerSequence) return false;
            if (!m_trackerHistory.TryPoseAt(observation.Value.ReceivedAt, now, out tracker))
            { ClearWindow(now); Status = "NOT APPLIED (WorldAnker moved or lacked capture-to-completion history)"; return false; }
            return true;
        }

        private void CompleteRegistration(Pose marker, Pose worldAnker)
        {
            var x = m_mount.MarkerFromWorldAnker;
            var fixedMarker = HmdViveHandEyeSolver.Compose(worldAnker, HmdViveHandEyeSolver.Inverse(x));
            try
            {
                var path = MarkerBoardCalibrationStore.SaveFixedMarker(m_root, m_mount, fixedMarker, m_streamId, m_origin);
                m_fixed = new CoordinateCalibrationRegistrationRecord
                {
                    FilePath = path, MountId = m_mount.MountId, TrackerSerial = m_mount.TrackerSerial,
                    StreamId = m_streamId, Origin = m_origin, SteamVrFromMarker = fixedMarker
                };
                m_fixedOriginConfirmed = true;
                var questWorldAnker = HmdViveHandEyeSolver.Compose(marker, x);
                var unconstrained = HmdViveHandEyeSolver.Compose(questWorldAnker,
                    HmdViveHandEyeSolver.Inverse(worldAnker));
                SetAppliedAlignment(LevelToQuestGravity(unconstrained,
                        worldAnker.position, questWorldAnker.position),
                    worldAnker.position, questWorldAnker.position, marker);
                IsApplied = true;
                CoordinateCalibrationRuntimeAlignment.Publish(m_worldFromSteamVr, marker, m_streamId, m_origin,
                    m_rotationAdjustmentDegrees, m_hasRotationTrim);
                CancelOperation();
                Status = "APPLIED (fixed marker registration saved)";
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException || error is ArgumentException)
            { IsApplied = false; CancelOperation(); Status = "NOT APPLIED (fixed marker save failed: " + error.GetType().Name + ")"; }
        }

        private void ClearWindow(double now)
        {
            m_markers.Clear();
            m_cameras.Clear();
            m_trackers.Clear();
            m_windowStarted = now;
        }

        private void ResetRegistrationSamples()
        {
            m_registrationMarkers.Clear();
            m_registrationTrackers.Clear();
            m_lastRegistrationCameraSequence = -1;
            m_lastRegistrationTrackerSequence = -1;
        }

        private void SelectRegistrationInliers(out List<Pose> markers, out List<Pose> trackers)
        {
            markers = new List<Pose>(m_registrationMarkers);
            trackers = new List<Pose>(m_registrationTrackers);
            if (RegistrationSampleCount < 3) return;

            var candidates = new List<Pose>(RegistrationSampleCount);
            var x = m_mount.MarkerFromWorldAnker;
            for (var index = 0; index < RegistrationSampleCount; index++)
            {
                var questWorldAnker = HmdViveHandEyeSolver.Compose(m_registrationMarkers[index], x);
                var unconstrained = HmdViveHandEyeSolver.Compose(questWorldAnker,
                    HmdViveHandEyeSolver.Inverse(m_registrationTrackers[index]));
                candidates.Add(LevelToQuestGravity(unconstrained,
                    m_registrationTrackers[index].position, questWorldAnker.position));
            }

            var positionCenter = MedianPosition(candidates);
            var rotationCenter = RotationMedoid(candidates);
            var positionResiduals = new float[candidates.Count];
            var rotationResiduals = new float[candidates.Count];
            for (var index = 0; index < candidates.Count; index++)
            {
                positionResiduals[index] = Vector3.Distance(candidates[index].position, positionCenter);
                rotationResiduals[index] = Quaternion.Angle(candidates[index].rotation, rotationCenter);
            }
            var positionLimit = RobustLimit(positionResiduals, 0.010f);
            var rotationLimit = RobustLimit(rotationResiduals, 3f);

            markers.Clear();
            trackers.Clear();
            for (var index = 0; index < candidates.Count; index++)
            {
                if (positionResiduals[index] > positionLimit || rotationResiduals[index] > rotationLimit) continue;
                markers.Add(m_registrationMarkers[index]);
                trackers.Add(m_registrationTrackers[index]);
            }
        }

        private static Vector3 MedianPosition(IReadOnlyList<Pose> poses)
        {
            var x = new float[poses.Count];
            var y = new float[poses.Count];
            var z = new float[poses.Count];
            for (var index = 0; index < poses.Count; index++)
            {
                x[index] = poses[index].position.x;
                y[index] = poses[index].position.y;
                z[index] = poses[index].position.z;
            }
            return new Vector3(Median(x), Median(y), Median(z));
        }

        private static Quaternion RotationMedoid(IReadOnlyList<Pose> poses)
        {
            var best = poses[0].rotation;
            var bestDistance = float.PositiveInfinity;
            for (var candidate = 0; candidate < poses.Count; candidate++)
            {
                var distance = 0f;
                for (var other = 0; other < poses.Count; other++)
                    distance += Quaternion.Angle(poses[candidate].rotation, poses[other].rotation);
                if (distance >= bestDistance) continue;
                bestDistance = distance;
                best = poses[candidate].rotation;
            }
            return best;
        }

        private static float RobustLimit(float[] residuals, float minimum)
        {
            var center = Median(residuals);
            var deviations = new float[residuals.Length];
            for (var index = 0; index < residuals.Length; index++)
                deviations[index] = Mathf.Abs(residuals[index] - center);
            return Mathf.Max(minimum, center + 4.4478f * Median(deviations));
        }

        private static float Median(float[] values)
        {
            var sorted = (float[])values.Clone();
            Array.Sort(sorted);
            var middle = sorted.Length / 2;
            return sorted.Length % 2 == 0 ? (sorted[middle - 1] + sorted[middle]) * 0.5f : sorted[middle];
        }

        private bool SaveRotationAdjustment(Vector3 previous)
        {
            try
            {
                MarkerBoardCalibrationStore.SaveRotationTrim(m_root, m_mount, m_rotationAdjustmentDegrees);
                m_hasRotationTrim = true;
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is ArgumentException || error is InvalidOperationException)
            {
                m_rotationAdjustmentDegrees = previous;
                Status = "ROTATION TRIM SAVE FAILED (" + error.GetType().Name + ")";
                return false;
            }
        }

        private void SetAppliedAlignment(Pose levelAlignment, Vector3 steamVrAnchor, Vector3 questAnchor, Pose marker)
        {
            m_levelWorldFromSteamVr = levelAlignment;
            m_steamVrAnchor = steamVrAnchor;
            m_questAnchor = questAnchor;
            m_lastWorldMarker = marker;
            m_hasAppliedAnchor = true;
            m_worldFromSteamVr = WithRotationAdjustment(levelAlignment, steamVrAnchor, questAnchor);
        }

        private void ApplyRotationAdjustmentIfReady()
        {
            if (!IsApplied || !m_hasAppliedAnchor) return;
            m_worldFromSteamVr = WithRotationAdjustment(m_levelWorldFromSteamVr, m_steamVrAnchor, m_questAnchor);
            if (m_hasWorldAnkerLock)
                UpdateWorldAnkerLock(null);
            else
                PublishAppliedAlignment();
        }

        private void UpdateWorldAnkerLock(ViveTrackerStatusFrame frame)
        {
            if (!IsApplied || !m_hasWorldAnkerLock) return;
            if (TryGetWorldAnker(frame, out var currentWorldAnker))
            {
                m_lastWorldAnkerSteamVr = currentWorldAnker;
                m_worldAnkerLive = true;
            }
            else if (frame != null)
            {
                m_worldAnkerLive = false;
            }
            m_worldFromSteamVr = WithRotationAdjustment(m_levelWorldFromSteamVr,
                m_lastWorldAnkerSteamVr.position, m_fixedWorldAnkerWorld.position);
            PublishAppliedAlignment();
        }

        private bool TryGetWorldAnker(ViveTrackerStatusFrame frame, out Pose pose)
        {
            pose = default;
            if (frame == null || m_mount == null ||
                !frame.Roles.TryGetValue(m_mount.TrackerSerial, out var role) ||
                role != MarkerBoardCalibrationStore.TrackerRole ||
                !frame.SteamVrPoses.TryGetValue(m_mount.TrackerSerial, out var raw)) return false;
            pose = ViveTrackerStatusFrame.ToUnityPose(raw);
            return MarkerBoardCalibrationPoseUtility.Finite(pose);
        }

        private void PublishAppliedAlignment()
        {
            CoordinateCalibrationRuntimeAlignment.Publish(m_worldFromSteamVr, m_lastWorldMarker, m_streamId, m_origin,
                m_rotationAdjustmentDegrees, m_hasRotationTrim);
        }

        private void ResetWorldAnkerLock()
        {
            m_hasWorldAnkerLock = false;
            m_worldAnkerLive = false;
            m_fixedWorldAnkerWorld = default;
            m_lastWorldAnkerSteamVr = default;
        }

        private Pose WithRotationAdjustment(Pose alignment, Vector3 steamVrAnchor, Vector3 questAnchor)
        {
            var rotation = Quaternion.Euler(m_rotationAdjustmentDegrees) * alignment.rotation;
            return new Pose(questAnchor - rotation * steamVrAnchor, rotation);
        }

        private string RotationAdjustmentStatus() =>
            $"ROTATION TRIM X {m_rotationAdjustmentDegrees.x:+0.0;-0.0;0.0} / " +
            $"Y {m_rotationAdjustmentDegrees.y:+0.0;-0.0;0.0} / " +
            $"Z {m_rotationAdjustmentDegrees.z:+0.0;-0.0;0.0} deg";

        private static bool Finite(Vector3 value) => !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) && !float.IsNaN(value.z) && !float.IsInfinity(value.z);

        private Pose LevelToQuestGravity(Pose alignment, Vector3 steamVrAnchor, Vector3 questAnchor)
        {
            // A tracker-relative frame has no gravity-aligned Y axis.
            if (m_sourceIsRelative) return alignment;
            var forward = Vector3.ProjectOnPlane(alignment.rotation * Vector3.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.000001f)
            {
                var right = Vector3.ProjectOnPlane(alignment.rotation * Vector3.right, Vector3.up).normalized;
                forward = Vector3.Cross(right, Vector3.up);
            }
            var rotation = Quaternion.LookRotation(forward.normalized, Vector3.up);
            return new Pose(questAnchor - rotation * steamVrAnchor, rotation);
        }

        private static bool Stable(Pose a, Pose b) => Vector3.Distance(a.position, b.position) <= 0.010f &&
            Quaternion.Angle(a.rotation, b.rotation) <= 3f;
    }
}
