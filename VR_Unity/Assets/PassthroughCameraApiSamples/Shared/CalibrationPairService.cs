using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

namespace PassthroughCameraSamples
{
    internal sealed class CalibrationPairService
    {
        private const string DefaultTableCaptureDirectoryName =
            "TableCalibrationCaptures";
        private const string DefaultTablePoseFileName =
            "T_VR_TableMarker.json";
        private const string DefaultRobotMarkerPoseFileName =
            "T_TableMarker_RobotMarker.json";
        private const string PairDirectoryName = "pairs";
        private const string OriginalFileName = "T_VR_RobotBase.json";
        private const string AdjustedFileName =
            "T_VR_RobotBase_adjusted.json";

        private readonly string m_persistentDataPath;
        private readonly RobotProfile m_profile;
        private readonly string m_tableCaptureDirectoryName;
        private readonly string m_tablePoseFileName;
        private readonly string m_robotMarkerPoseFileName;
        private readonly string m_robotMarkerCaptureDirectoryName;
        private readonly string m_robotBaseToRightEeRelativePath;
        private readonly string m_pairRoot;

        public CalibrationPairService(
            string persistentDataPath,
            RobotProfile profile,
            string tableCaptureDirectoryName =
                DefaultTableCaptureDirectoryName,
            string tablePoseFileName = DefaultTablePoseFileName,
            string robotMarkerPoseFileName =
                DefaultRobotMarkerPoseFileName)
        {
            m_persistentDataPath = persistentDataPath ?? string.Empty;
            m_profile = profile ?? RobotProfile.Default();
            var fallbackProfile = RobotProfile.Default();
            m_tableCaptureDirectoryName = ValueOrFallback(
                tableCaptureDirectoryName,
                DefaultTableCaptureDirectoryName);
            m_tablePoseFileName = ValueOrFallback(
                tablePoseFileName,
                DefaultTablePoseFileName);
            m_robotMarkerPoseFileName = ValueOrFallback(
                robotMarkerPoseFileName,
                DefaultRobotMarkerPoseFileName);
            m_robotMarkerCaptureDirectoryName = ValueOrFallback(
                m_profile.robot_marker_capture_directory_name,
                fallbackProfile.robot_marker_capture_directory_name);
            m_robotBaseToRightEeRelativePath = ValueOrFallback(
                m_profile.robot_base_to_right_ee_relative_path,
                fallbackProfile.robot_base_to_right_ee_relative_path);
            var placementDirectoryName = ValueOrFallback(
                m_profile.robot_placement_log_directory_name,
                fallbackProfile.robot_placement_log_directory_name);
            m_pairRoot = Path.Combine(
                m_persistentDataPath,
                placementDirectoryName,
                PairDirectoryName);
        }

        public CalibrationPairUpdateResult RefreshFromTableSession(
            string tableSessionDirectory)
        {
            if (!TryValidateSessionInput(
                    tableSessionDirectory,
                    m_tablePoseFileName,
                    "TableCalibration",
                    out var error))
            {
                return FailedUpdate(error);
            }

            if (!TryFindLatestSession(
                    RobotMarkerCaptureRoot,
                    m_robotMarkerPoseFileName,
                    out var robotMarkerSessionDirectory,
                    out error))
            {
                return string.IsNullOrEmpty(error)
                    ? MissingCounterpart(
                        "No usable RobotMarkerCalibration session exists.")
                    : FailedUpdate(error);
            }

            return WritePair(
                tableSessionDirectory,
                robotMarkerSessionDirectory);
        }

        public CalibrationPairUpdateResult RefreshFromRobotMarkerSession(
            string robotMarkerSessionDirectory)
        {
            if (!TryValidateSessionInput(
                    robotMarkerSessionDirectory,
                    m_robotMarkerPoseFileName,
                    "RobotMarkerCalibration",
                    out var error))
            {
                return FailedUpdate(error);
            }

            if (!TryFindLatestSession(
                    TableCaptureRoot,
                    m_tablePoseFileName,
                    out var tableSessionDirectory,
                    out error))
            {
                return string.IsNullOrEmpty(error)
                    ? MissingCounterpart(
                        "No usable TableCalibration session exists.")
                    : FailedUpdate(error);
            }

            return WritePair(
                tableSessionDirectory,
                robotMarkerSessionDirectory);
        }

        public CalibrationPairUpdateResult InvalidateTableSession(
            string tableSessionDirectory)
        {
            if (!TryGetSessionId(
                    tableSessionDirectory,
                    "TableCalibration",
                    out var tableSessionId,
                    out var error))
            {
                return FailedUpdate(error);
            }

            var target = Path.Combine(m_pairRoot, tableSessionId);
            if (!IsDescendant(m_pairRoot, target))
            {
                return FailedUpdate(
                    $"Unsafe TableCalibration pair delete target: {target}");
            }

            try
            {
                if (Directory.Exists(target))
                {
                    Directory.Delete(target, true);
                }

                return SuccessfulUpdate(
                    false,
                    false,
                    target,
                    $"Invalidated calibration pairs for Table session '{tableSessionId}'.");
            }
            catch (Exception exception)
            {
                return FailedUpdate(
                    $"Failed to invalidate Table session '{tableSessionId}': " +
                    $"{exception.GetType().Name}: {exception.Message}",
                    target);
            }
        }

        public CalibrationPairUpdateResult InvalidateRobotMarkerSession(
            string robotMarkerSessionDirectory)
        {
            if (!TryGetSessionId(
                    robotMarkerSessionDirectory,
                    "RobotMarkerCalibration",
                    out var robotMarkerSessionId,
                    out var error))
            {
                return FailedUpdate(error);
            }

            if (!Directory.Exists(m_pairRoot))
            {
                return SuccessfulUpdate(
                    false,
                    false,
                    m_pairRoot,
                    $"No calibration pairs use RobotMarker session " +
                    $"'{robotMarkerSessionId}'.");
            }

            try
            {
                var targets = new List<string>();
                foreach (var tableDirectory in Directory.GetDirectories(m_pairRoot))
                {
                    var target = Path.Combine(
                        tableDirectory,
                        robotMarkerSessionId);
                    if (!IsDescendant(m_pairRoot, target))
                    {
                        return FailedUpdate(
                            $"Unsafe RobotMarkerCalibration pair delete target: {target}");
                    }

                    if (Directory.Exists(target))
                    {
                        targets.Add(target);
                    }
                }

                foreach (var target in targets)
                {
                    Directory.Delete(target, true);
                }

                return SuccessfulUpdate(
                    false,
                    false,
                    m_pairRoot,
                    $"Invalidated {targets.Count} calibration pair(s) for " +
                    $"RobotMarker session '{robotMarkerSessionId}'.");
            }
            catch (Exception exception)
            {
                return FailedUpdate(
                    $"Failed to invalidate RobotMarker session " +
                    $"'{robotMarkerSessionId}': {exception.GetType().Name}: " +
                    exception.Message,
                    m_pairRoot);
            }
        }

        public bool TryResolveCurrentPair(
            out CalibrationPairSelection selection,
            out string error)
        {
            selection = default;
            error = string.Empty;
            if (!TryFindLatestSession(
                    TableCaptureRoot,
                    m_tablePoseFileName,
                    out var tableSessionDirectory,
                    out error))
            {
                error = string.IsNullOrEmpty(error)
                    ? "No usable TableCalibration session exists."
                    : error;
                return false;
            }

            if (!TryFindLatestSession(
                    RobotMarkerCaptureRoot,
                    m_robotMarkerPoseFileName,
                    out var robotMarkerSessionDirectory,
                    out error))
            {
                error = string.IsNullOrEmpty(error)
                    ? "No usable RobotMarkerCalibration session exists."
                    : error;
                return false;
            }

            if (!TryGetSessionId(
                    tableSessionDirectory,
                    "TableCalibration",
                    out var tableSessionId,
                    out error) ||
                !TryGetSessionId(
                    robotMarkerSessionDirectory,
                    "RobotMarkerCalibration",
                    out var robotMarkerSessionId,
                    out error))
            {
                return false;
            }

            if (!TryReadPose(
                    Path.Combine(
                        tableSessionDirectory,
                        m_tablePoseFileName),
                    "T_VR_TableMarker",
                    out var vrTableMarker,
                    out error) ||
                !TryReadPose(
                    Path.Combine(
                        robotMarkerSessionDirectory,
                        m_robotMarkerPoseFileName),
                    "T_TableMarker_RobotMarker",
                    out var tableMarkerToRobotMarker,
                    out error))
            {
                return false;
            }

            var pairDirectory = PairDirectory(
                tableSessionId,
                robotMarkerSessionId);
            var originalPath = Path.Combine(
                pairDirectory,
                OriginalFileName);
            var adjustedPath = Path.Combine(
                pairDirectory,
                AdjustedFileName);
            if (!TryReadPose(
                    originalPath,
                    "T_VR_RobotBase",
                    out var originalVrRobotBase,
                    out error))
            {
                return false;
            }

            var effectiveVrRobotBase = originalVrRobotBase;
            var hasAdjusted = File.Exists(adjustedPath);
            if (hasAdjusted &&
                !TryReadPose(
                    adjustedPath,
                    "T_VR_RobotBase_adjusted",
                    out effectiveVrRobotBase,
                    out error))
            {
                return false;
            }

            selection = new CalibrationPairSelection(
                tableSessionId,
                robotMarkerSessionId,
                pairDirectory,
                originalPath,
                adjustedPath,
                vrTableMarker,
                tableMarkerToRobotMarker,
                Compose(vrTableMarker, tableMarkerToRobotMarker),
                originalVrRobotBase,
                effectiveVrRobotBase,
                hasAdjusted);
            return true;
        }

        public bool SaveAdjusted(
            CalibrationPairSelection selection,
            Pose pose,
            out string status)
        {
            if (!TryValidateSelectionPaths(selection, out status))
            {
                return false;
            }

            if (!File.Exists(selection.originalPath))
            {
                status =
                    $"Calibration pair original is missing: {selection.originalPath}";
                return false;
            }

            if (!TryNormalizePose(
                    pose,
                    "T_VR_RobotBase_adjusted",
                    out var normalized,
                    out status))
            {
                return false;
            }

            if (!TryReplacePose(
                    selection.adjustedPath,
                    normalized,
                    null,
                    out status))
            {
                return false;
            }

            status =
                $"Saved adjusted calibration pair: {selection.adjustedPath}";
            return true;
        }

        public bool DeleteAdjusted(
            CalibrationPairSelection selection,
            out string status)
        {
            if (!TryValidateSelectionPaths(selection, out status))
            {
                return false;
            }

            try
            {
                if (File.Exists(selection.adjustedPath))
                {
                    File.Delete(selection.adjustedPath);
                }

                status =
                    $"Deleted adjusted calibration pair: {selection.adjustedPath}";
                return true;
            }
            catch (Exception exception)
            {
                status =
                    $"Failed to delete adjusted calibration pair: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                return false;
            }
        }

        private string TableCaptureRoot => Path.Combine(
            m_persistentDataPath,
            m_tableCaptureDirectoryName);

        private string RobotMarkerCaptureRoot => Path.Combine(
            m_persistentDataPath,
            m_robotMarkerCaptureDirectoryName);

        private CalibrationPairUpdateResult WritePair(
            string tableSessionDirectory,
            string robotMarkerSessionDirectory)
        {
            if (!TryGetSessionId(
                    tableSessionDirectory,
                    "TableCalibration",
                    out var tableSessionId,
                    out var error) ||
                !TryGetSessionId(
                    robotMarkerSessionDirectory,
                    "RobotMarkerCalibration",
                    out var robotMarkerSessionId,
                    out error))
            {
                return FailedUpdate(error);
            }

            var pairDirectory = PairDirectory(
                tableSessionId,
                robotMarkerSessionId);
            var originalPath = Path.Combine(
                pairDirectory,
                OriginalFileName);
            var adjustedPath = Path.Combine(
                pairDirectory,
                AdjustedFileName);
            if (!TryReadPose(
                    Path.Combine(
                        tableSessionDirectory,
                        m_tablePoseFileName),
                    "T_VR_TableMarker",
                    out var vrTableMarker,
                    out error) ||
                !TryReadPose(
                    Path.Combine(
                        robotMarkerSessionDirectory,
                        m_robotMarkerPoseFileName),
                    "T_TableMarker_RobotMarker",
                    out var tableMarkerToRobotMarker,
                    out error) ||
                !TryReadPose(
                    Path.Combine(
                        m_persistentDataPath,
                        m_robotBaseToRightEeRelativePath),
                    "T_RobotBase_RightEE",
                    out var robotBaseToRightEe,
                    out error))
            {
                return FailedPairGeneration(
                    error,
                    pairDirectory,
                    originalPath,
                    adjustedPath);
            }

            if (!TryNormalizePose(
                    new Pose(
                        m_profile.right_tcp_to_detected_marker_position_meters,
                        m_profile.RightTcpToDetectedMarkerRotation()),
                    "T_RightEE_RobotMarker",
                    out _,
                    out error))
            {
                return FailedPairGeneration(
                    error,
                    pairDirectory,
                    originalPath,
                    adjustedPath);
            }

            var robotBaseToRobotMarker = Compose(
                robotBaseToRightEe,
                new Pose(
                    m_profile.right_tcp_to_detected_marker_position_meters,
                    m_profile.RightTcpToDetectedMarkerRotation()));
            var tableMarkerToRobotBase = Compose(
                tableMarkerToRobotMarker,
                Inverse(robotBaseToRobotMarker));
            var vrRobotBase = Compose(
                vrTableMarker,
                tableMarkerToRobotBase);

            if (!TryReplacePose(
                    originalPath,
                    vrRobotBase,
                    adjustedPath,
                    out error))
            {
                return FailedPairGeneration(
                    error,
                    pairDirectory,
                    originalPath,
                    adjustedPath);
            }

            return SuccessfulUpdate(
                true,
                false,
                pairDirectory,
                $"Wrote calibration pair original: {originalPath}");
        }

        private static CalibrationPairUpdateResult FailedPairGeneration(
            string error,
            string pairDirectory,
            string originalPath,
            string adjustedPath)
        {
            InvalidatePairFiles(adjustedPath, originalPath);
            return FailedUpdate(error, pairDirectory);
        }

        private bool TryFindLatestSession(
            string root,
            string requiredFileName,
            out string sessionDirectory,
            out string error)
        {
            sessionDirectory = null;
            error = string.Empty;
            if (!Directory.Exists(root))
            {
                return false;
            }

            try
            {
                var candidates = Directory.GetDirectories(root)
                    .OrderByDescending(File.GetLastWriteTimeUtc);
                var candidate = candidates.FirstOrDefault(
                    directory => File.Exists(
                        Path.Combine(directory, requiredFileName)));
                if (string.IsNullOrEmpty(candidate))
                {
                    return false;
                }

                sessionDirectory = candidate;
                return true;
            }
            catch (Exception exception)
            {
                error =
                    $"Failed to inspect calibration sessions under {root}: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                return false;
            }
        }

        private static bool TryValidateSessionInput(
            string sessionDirectory,
            string requiredFileName,
            string label,
            out string error)
        {
            error = string.Empty;
            if (string.IsNullOrWhiteSpace(sessionDirectory) ||
                !Directory.Exists(sessionDirectory))
            {
                error = $"{label} session directory is missing: {sessionDirectory}";
                return false;
            }

            var path = Path.Combine(
                sessionDirectory,
                requiredFileName);
            if (!File.Exists(path))
            {
                error = $"{label} session pose is missing: {path}";
                return false;
            }

            return true;
        }

        private static bool TryGetSessionId(
            string sessionDirectory,
            string label,
            out string sessionId,
            out string error)
        {
            sessionId = string.Empty;
            error = string.Empty;
            if (string.IsNullOrWhiteSpace(sessionDirectory))
            {
                error = $"{label} session directory is empty.";
                return false;
            }

            var trimmed = sessionDirectory.TrimEnd(
                Path.DirectorySeparatorChar,
                Path.AltDirectorySeparatorChar);
            sessionId = Path.GetFileName(trimmed);
            if (string.IsNullOrWhiteSpace(sessionId) ||
                sessionId == "." ||
                sessionId == "..")
            {
                error =
                    $"{label} session ID is invalid: {sessionDirectory}";
                return false;
            }

            return true;
        }

        private static bool TryReadPose(
            string path,
            string label,
            out Pose pose,
            out string error)
        {
            pose = default;
            error = string.Empty;
            if (string.IsNullOrEmpty(path) || !File.Exists(path))
            {
                error = $"Missing {label}: {path}";
                return false;
            }

            try
            {
                var metadata = JsonUtility.FromJson<PoseMetadata>(
                    File.ReadAllText(path));
                return TryNormalizePose(
                    metadata.ToPose(),
                    label,
                    out pose,
                    out error);
            }
            catch (Exception exception)
            {
                error =
                    $"Failed to read {label} from {path}: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                return false;
            }
        }

        private static bool TryNormalizePose(
            Pose pose,
            string label,
            out Pose normalized,
            out string error)
        {
            normalized = default;
            error = string.Empty;
            if (!IsFinite(pose.position) ||
                !IsFinite(pose.rotation))
            {
                error = $"{label} contains a non-finite pose value.";
                return false;
            }

            var magnitudeSquared =
                pose.rotation.x * pose.rotation.x +
                pose.rotation.y * pose.rotation.y +
                pose.rotation.z * pose.rotation.z +
                pose.rotation.w * pose.rotation.w;
            if (magnitudeSquared <= 1e-8f)
            {
                error = $"{label} has an invalid zero rotation.";
                return false;
            }

            normalized = new Pose(
                pose.position,
                NormalizeQuaternion(pose.rotation));
            return true;
        }

        private static bool TryReplacePose(
            string destinationPath,
            Pose pose,
            string adjustedPathToInvalidate,
            out string error)
        {
            error = string.Empty;
            var directory = Path.GetDirectoryName(destinationPath);
            var temporaryPath = string.Empty;
            try
            {
                Directory.CreateDirectory(directory);
                temporaryPath = Path.Combine(
                    directory,
                    $".{Path.GetFileName(destinationPath)}." +
                    $"{Guid.NewGuid():N}.tmp");
                File.WriteAllText(
                    temporaryPath,
                    JsonUtility.ToJson(PoseMetadata.From(pose), true));
                if (!TryReadPose(
                        temporaryPath,
                        Path.GetFileName(destinationPath),
                        out _,
                        out var validationError))
                {
                    throw new InvalidDataException(validationError);
                }

                if (!string.IsNullOrEmpty(adjustedPathToInvalidate) &&
                    File.Exists(adjustedPathToInvalidate))
                {
                    File.Delete(adjustedPathToInvalidate);
                }

                if (File.Exists(destinationPath))
                {
                    File.Delete(destinationPath);
                }

                File.Move(temporaryPath, destinationPath);
                temporaryPath = string.Empty;
                return true;
            }
            catch (Exception exception)
            {
                if (!string.IsNullOrEmpty(adjustedPathToInvalidate))
                {
                    InvalidatePairFiles(
                        adjustedPathToInvalidate,
                        destinationPath);
                }

                error =
                    $"Failed to replace {destinationPath}: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                return false;
            }
            finally
            {
                TryDeleteFile(temporaryPath);
            }
        }

        private static void InvalidatePairFiles(
            string adjustedPath,
            string originalPath)
        {
            TryDeleteFile(adjustedPath);
            TryDeleteFile(originalPath);
        }

        private static void TryDeleteFile(string path)
        {
            if (string.IsNullOrEmpty(path))
            {
                return;
            }

            try
            {
                if (File.Exists(path))
                {
                    File.Delete(path);
                }
            }
            catch
            {
                // The caller reports the primary filesystem failure.
            }
        }

        private bool TryValidateSelectionPaths(
            CalibrationPairSelection selection,
            out string error)
        {
            error = string.Empty;
            if (!IsDescendant(
                    m_pairRoot,
                    selection.pairDirectory))
            {
                error =
                    $"Calibration pair directory is outside the profile root: " +
                    selection.pairDirectory;
                return false;
            }

            var expectedOriginal = Path.Combine(
                selection.pairDirectory,
                OriginalFileName);
            var expectedAdjusted = Path.Combine(
                selection.pairDirectory,
                AdjustedFileName);
            if (!PathsEqual(
                    expectedOriginal,
                    selection.originalPath) ||
                !PathsEqual(
                    expectedAdjusted,
                    selection.adjustedPath))
            {
                error =
                    "Calibration pair selection paths do not match the pair directory.";
                return false;
            }

            return true;
        }

        private string PairDirectory(
            string tableSessionId,
            string robotMarkerSessionId)
        {
            return Path.Combine(
                m_pairRoot,
                tableSessionId,
                robotMarkerSessionId);
        }

        private static bool IsDescendant(
            string root,
            string target)
        {
            if (string.IsNullOrEmpty(root) ||
                string.IsNullOrEmpty(target))
            {
                return false;
            }

            var rootPath = Path.GetFullPath(root).TrimEnd(
                Path.DirectorySeparatorChar,
                Path.AltDirectorySeparatorChar) +
                Path.DirectorySeparatorChar;
            var targetPath = Path.GetFullPath(target);
            return targetPath.StartsWith(
                rootPath,
                StringComparison.Ordinal);
        }

        private static bool PathsEqual(
            string left,
            string right)
        {
            if (string.IsNullOrEmpty(left) ||
                string.IsNullOrEmpty(right))
            {
                return false;
            }

            return string.Equals(
                Path.GetFullPath(left),
                Path.GetFullPath(right),
                StringComparison.Ordinal);
        }

        private static Pose Compose(Pose a, Pose b)
        {
            return new Pose(
                a.position + a.rotation * b.position,
                NormalizeQuaternion(a.rotation * b.rotation));
        }

        private static Pose Inverse(Pose pose)
        {
            var rotation = Quaternion.Inverse(pose.rotation);
            return new Pose(
                rotation * -pose.position,
                NormalizeQuaternion(rotation));
        }

        private static Quaternion NormalizeQuaternion(
            Quaternion value)
        {
            var magnitude = Math.Sqrt(
                value.x * value.x +
                value.y * value.y +
                value.z * value.z +
                value.w * value.w);
            return magnitude > 1e-8
                ? new Quaternion(
                    (float)(value.x / magnitude),
                    (float)(value.y / magnitude),
                    (float)(value.z / magnitude),
                    (float)(value.w / magnitude))
                : Quaternion.identity;
        }

        private static bool IsFinite(Vector3 value)
        {
            return IsFinite(value.x) &&
                   IsFinite(value.y) &&
                   IsFinite(value.z);
        }

        private static bool IsFinite(Quaternion value)
        {
            return IsFinite(value.x) &&
                   IsFinite(value.y) &&
                   IsFinite(value.z) &&
                   IsFinite(value.w);
        }

        private static bool IsFinite(float value)
        {
            return !float.IsNaN(value) &&
                   !float.IsInfinity(value);
        }

        private static string ValueOrFallback(
            string value,
            string fallback)
        {
            return string.IsNullOrWhiteSpace(value)
                ? fallback
                : value;
        }

        private static CalibrationPairUpdateResult SuccessfulUpdate(
            bool pairWritten,
            bool counterpartMissing,
            string pairDirectory,
            string status)
        {
            return new CalibrationPairUpdateResult(
                true,
                pairWritten,
                counterpartMissing,
                pairDirectory,
                status);
        }

        private static CalibrationPairUpdateResult MissingCounterpart(
            string status)
        {
            return SuccessfulUpdate(
                false,
                true,
                string.Empty,
                status);
        }

        private static CalibrationPairUpdateResult FailedUpdate(
            string status,
            string pairDirectory = "")
        {
            return new CalibrationPairUpdateResult(
                false,
                false,
                false,
                pairDirectory,
                status);
        }

        [Serializable]
        private struct PoseMetadata
        {
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseMetadata From(Pose pose)
            {
                return new PoseMetadata
                {
                    position =
                        SerializableVector3.From(pose.position),
                    rotation_xyzw =
                        SerializableQuaternion.From(pose.rotation)
                };
            }

            public Pose ToPose()
            {
                return new Pose(
                    position.ToVector3(),
                    rotation_xyzw.ToQuaternion());
            }
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value)
            {
                return new SerializableVector3
                {
                    x = value.x,
                    y = value.y,
                    z = value.z
                };
            }

            public Vector3 ToVector3()
            {
                return new Vector3(x, y, z);
            }
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(
                Quaternion value)
            {
                return new SerializableQuaternion
                {
                    x = value.x,
                    y = value.y,
                    z = value.z,
                    w = value.w
                };
            }

            public Quaternion ToQuaternion()
            {
                return new Quaternion(x, y, z, w);
            }
        }
    }

    internal readonly struct CalibrationPairSelection
    {
        public readonly string tableSessionId;
        public readonly string robotMarkerSessionId;
        public readonly string pairDirectory;
        public readonly string originalPath;
        public readonly string adjustedPath;
        public readonly Pose vrTableMarker;
        public readonly Pose tableMarkerToRobotMarker;
        public readonly Pose vrRobotMarker;
        public readonly Pose originalVrRobotBase;
        public readonly Pose effectiveVrRobotBase;
        public readonly bool hasAdjusted;

        public CalibrationPairSelection(
            string tableSessionId,
            string robotMarkerSessionId,
            string pairDirectory,
            string originalPath,
            string adjustedPath,
            Pose vrTableMarker,
            Pose tableMarkerToRobotMarker,
            Pose vrRobotMarker,
            Pose originalVrRobotBase,
            Pose effectiveVrRobotBase,
            bool hasAdjusted)
        {
            this.tableSessionId = tableSessionId;
            this.robotMarkerSessionId = robotMarkerSessionId;
            this.pairDirectory = pairDirectory;
            this.originalPath = originalPath;
            this.adjustedPath = adjustedPath;
            this.vrTableMarker = vrTableMarker;
            this.tableMarkerToRobotMarker =
                tableMarkerToRobotMarker;
            this.vrRobotMarker = vrRobotMarker;
            this.originalVrRobotBase = originalVrRobotBase;
            this.effectiveVrRobotBase = effectiveVrRobotBase;
            this.hasAdjusted = hasAdjusted;
        }
    }

    internal readonly struct CalibrationPairUpdateResult
    {
        public readonly bool succeeded;
        public readonly bool pairWritten;
        public readonly bool counterpartMissing;
        public readonly string pairDirectory;
        public readonly string status;

        public CalibrationPairUpdateResult(
            bool succeeded,
            bool pairWritten,
            bool counterpartMissing,
            string pairDirectory,
            string status)
        {
            this.succeeded = succeeded;
            this.pairWritten = pairWritten;
            this.counterpartMissing = counterpartMissing;
            this.pairDirectory = pairDirectory;
            this.status = status;
        }
    }
}
