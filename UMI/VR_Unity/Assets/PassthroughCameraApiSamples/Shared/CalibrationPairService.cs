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
        private const string AdjustmentDirectoryName =
            "robot-marker-adjustments";
        private const string AdjustmentFileName =
            "T_RobotBaseOriginal_RobotBaseAdjusted.json";
        private const string InvalidMarkerFileName = ".pair-invalid";
        private const string RefreshPendingMarkerFileName =
            ".pair-refresh-pending";

        private readonly string m_persistentDataPath;
        private readonly RobotProfile m_profile;
        private readonly string m_tableCaptureDirectoryName;
        private readonly string m_tablePoseFileName;
        private readonly string m_robotMarkerPoseFileName;
        private readonly string m_robotMarkerCaptureDirectoryName;
        private readonly string m_robotBaseToRightEeRelativePath;
        private readonly string m_pairRoot;
        private readonly string m_adjustmentRoot;
        private readonly string m_refreshPendingMarkerFileName;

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
            var profileId = ValueOrFallback(
                m_profile.robot_id,
                fallbackProfile.robot_id);
            m_refreshPendingMarkerFileName =
                $"{RefreshPendingMarkerFileName}." +
                Uri.EscapeDataString(profileId);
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
            var placementRoot = Path.Combine(
                m_persistentDataPath,
                placementDirectoryName);
            m_pairRoot = Path.Combine(placementRoot, PairDirectoryName);
            m_adjustmentRoot = Path.Combine(
                placementRoot,
                AdjustmentDirectoryName);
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

            if (!TryEnsureRefreshPendingMarker(
                    tableSessionDirectory,
                    out error))
            {
                var invalidation =
                    InvalidateTableSession(tableSessionDirectory);
                var status =
                    $"Failed to mark TableCalibration pair refresh pending: " +
                    error;
                if (!invalidation.succeeded)
                {
                    status +=
                        $" Existing pair invalidation also failed: " +
                        invalidation.status;
                }

                return FailedUpdate(
                    status,
                    invalidation.pairDirectory);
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

        public bool TryResolveLatestTableMarker(
            out Pose vrTableMarker,
            out string error)
        {
            vrTableMarker = default;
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

            return TryReadPose(
                Path.Combine(tableSessionDirectory, m_tablePoseFileName),
                "T_VR_TableMarker",
                out vrTableMarker,
                out error);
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

            if (!TryEnsureRefreshPendingMarker(
                    robotMarkerSessionDirectory,
                    out error))
            {
                var invalidation =
                    InvalidateRobotMarkerSession(
                        robotMarkerSessionDirectory);
                var status =
                    $"Failed to mark RobotMarkerCalibration pair refresh " +
                    $"pending: {error}";
                if (!invalidation.succeeded)
                {
                    status +=
                        $" Existing pair invalidation also failed: " +
                        invalidation.status;
                }

                return FailedUpdate(
                    status,
                    invalidation.pairDirectory);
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

            var update = WritePair(
                tableSessionDirectory,
                robotMarkerSessionDirectory);
            if (update.succeeded &&
                !DeleteAdjustment(robotMarkerSessionDirectory, out var deleteError))
            {
                return FailedUpdate(
                    $"Robot Marker calibration was refreshed but its placement " +
                    $"adjustment could not be reset: {deleteError}",
                    update.pairDirectory);
            }

            return update;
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

            if (!DeleteAdjustment(robotMarkerSessionDirectory, out error))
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

            if (TryGetRefreshPendingMarker(
                    tableSessionDirectory,
                    out var refreshPendingMarkerPath) ||
                TryGetRefreshPendingMarker(
                    robotMarkerSessionDirectory,
                    out refreshPendingMarkerPath))
            {
                error =
                    $"Calibration pair refresh is pending: " +
                    refreshPendingMarkerPath;
                return false;
            }

            var pairDirectory = PairDirectory(
                tableSessionId,
                robotMarkerSessionId);
            var originalPath = Path.Combine(
                pairDirectory,
                OriginalFileName);
            var legacyAdjustedPath = Path.Combine(
                pairDirectory,
                AdjustedFileName);
            var adjustedPath = AdjustmentPath(robotMarkerSessionId);
            var invalidMarkerPath = Path.Combine(
                pairDirectory,
                InvalidMarkerFileName);
            if (InvalidMarkerExists(invalidMarkerPath))
            {
                error =
                    $"Calibration pair is marked invalid: " +
                    invalidMarkerPath;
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
            var adjustment = default(Pose);
            if (hasAdjusted &&
                !TryReadPose(
                    adjustedPath,
                    "T_RobotBaseOriginal_RobotBaseAdjusted",
                    out adjustment,
                    out error))
            {
                return false;
            }
            if (hasAdjusted)
            {
                effectiveVrRobotBase = Compose(originalVrRobotBase, adjustment);
            }
            else if (File.Exists(legacyAdjustedPath))
            {
                if (!TryReadPose(
                        legacyAdjustedPath,
                        "T_VR_RobotBase_adjusted",
                        out var legacyEffectiveVrRobotBase,
                        out error))
                {
                    return false;
                }

                var legacyAdjustment = Compose(
                    Inverse(originalVrRobotBase),
                    legacyEffectiveVrRobotBase);
                if (!TryReplacePose(
                        adjustedPath,
                        legacyAdjustment,
                        null,
                        out error))
                {
                    return false;
                }

                effectiveVrRobotBase = legacyEffectiveVrRobotBase;
                hasAdjusted = true;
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

            var tableSessionDirectory = Path.Combine(
                TableCaptureRoot,
                selection.tableSessionId);
            var robotMarkerSessionDirectory = Path.Combine(
                RobotMarkerCaptureRoot,
                selection.robotMarkerSessionId);
            if (TryGetRefreshPendingMarker(
                    tableSessionDirectory,
                    out var refreshPendingMarkerPath) ||
                TryGetRefreshPendingMarker(
                    robotMarkerSessionDirectory,
                    out refreshPendingMarkerPath))
            {
                status =
                    $"Calibration pair refresh is pending: " +
                    refreshPendingMarkerPath;
                return false;
            }

            var invalidMarkerPath = Path.Combine(
                selection.pairDirectory,
                InvalidMarkerFileName);
            if (InvalidMarkerExists(invalidMarkerPath))
            {
                status =
                    $"Calibration pair is marked invalid: " +
                    invalidMarkerPath;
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

            var adjustment = Compose(
                Inverse(selection.originalVrRobotBase),
                normalized);

            if (!TryReplacePose(
                    selection.adjustedPath,
                    adjustment,
                    null,
                    out status))
            {
                return false;
            }

            status =
                $"Saved Robot Marker adjustment: {selection.adjustedPath}";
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

                var legacyAdjustedPath = Path.Combine(
                    selection.pairDirectory,
                    AdjustedFileName);
                if (File.Exists(legacyAdjustedPath))
                {
                    File.Delete(legacyAdjustedPath);
                }

                status =
                    $"Deleted Robot Marker adjustment: {selection.adjustedPath}";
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
            var invalidMarkerPath = Path.Combine(
                pairDirectory,
                InvalidMarkerFileName);
            if (!TryEnsureInvalidMarker(
                    pairDirectory,
                    invalidMarkerPath,
                    out error))
            {
                return FailedPairGeneration(
                    $"Failed to create calibration pair invalid marker " +
                    $"{invalidMarkerPath}: {error}",
                    pairDirectory,
                    originalPath,
                    adjustedPath);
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
                    out var rightEeToRobotMarker,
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
                rightEeToRobotMarker);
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

            if (!TryClearRefreshPendingMarkers(
                    tableSessionDirectory,
                    robotMarkerSessionDirectory,
                    out error))
            {
                return FailedPairGeneration(
                    $"Failed to clear calibration session refresh marker: " +
                    error,
                    pairDirectory,
                    originalPath,
                    adjustedPath);
            }

            if (!TryClearInvalidMarker(
                    invalidMarkerPath,
                    out error))
            {
                return FailedPairGeneration(
                    $"Failed to clear calibration pair invalid marker " +
                    $"{invalidMarkerPath}: {error}",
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
            if (!TryInvalidatePairFiles(
                    adjustedPath,
                    originalPath,
                    out var invalidationError))
            {
                error +=
                    $" Exact pair invalidation also failed: " +
                    invalidationError;
            }

            return FailedUpdate(error, pairDirectory);
        }

        private static bool InvalidMarkerExists(string path)
        {
            return File.Exists(path) ||
                   Directory.Exists(path);
        }

        private bool TryEnsureRefreshPendingMarker(
            string sessionDirectory,
            out string error)
        {
            return TryEnsureInvalidMarker(
                sessionDirectory,
                Path.Combine(
                    sessionDirectory,
                    m_refreshPendingMarkerFileName),
                out error);
        }

        private bool TryGetRefreshPendingMarker(
            string sessionDirectory,
            out string markerPath)
        {
            markerPath = Path.Combine(
                sessionDirectory,
                m_refreshPendingMarkerFileName);
            return InvalidMarkerExists(markerPath);
        }

        private bool TryClearRefreshPendingMarkers(
            string tableSessionDirectory,
            string robotMarkerSessionDirectory,
            out string error)
        {
            var errors = new List<string>();
            var tableMarkerPath = Path.Combine(
                tableSessionDirectory,
                m_refreshPendingMarkerFileName);
            if (!TryClearInvalidMarker(
                    tableMarkerPath,
                    out var tableError))
            {
                errors.Add(
                    $"TableCalibration marker {tableMarkerPath}: " +
                    tableError);
            }

            var robotMarkerPath = Path.Combine(
                robotMarkerSessionDirectory,
                m_refreshPendingMarkerFileName);
            if (!TryClearInvalidMarker(
                    robotMarkerPath,
                    out var robotError))
            {
                errors.Add(
                    $"RobotMarkerCalibration marker {robotMarkerPath}: " +
                    robotError);
            }

            error = string.Join(" ", errors);
            return errors.Count == 0;
        }

        private static bool TryEnsureInvalidMarker(
            string pairDirectory,
            string markerPath,
            out string error)
        {
            error = string.Empty;
            if (InvalidMarkerExists(markerPath))
            {
                return true;
            }

            try
            {
                Directory.CreateDirectory(pairDirectory);
                File.WriteAllText(
                    markerPath,
                    "Calibration pair regeneration is incomplete.");
                if (!InvalidMarkerExists(markerPath))
                {
                    error =
                        $"Marker was not created: {markerPath}";
                    return false;
                }

                return true;
            }
            catch (Exception exception)
            {
                error =
                    $"{exception.GetType().Name}: " +
                    exception.Message;
                return false;
            }
        }

        private static bool TryClearInvalidMarker(
            string markerPath,
            out string error)
        {
            error = string.Empty;
            try
            {
                if (File.Exists(markerPath))
                {
                    File.Delete(markerPath);
                }
                else if (Directory.Exists(markerPath))
                {
                    Directory.Delete(markerPath, true);
                }

                if (InvalidMarkerExists(markerPath))
                {
                    error =
                        $"Marker still exists: {markerPath}";
                    return false;
                }

                return true;
            }
            catch (Exception exception)
            {
                error =
                    $"{exception.GetType().Name}: " +
                    exception.Message;
                return false;
            }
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
                var metadata = PoseMetadata.MissingSentinel();
                JsonUtility.FromJsonOverwrite(
                    File.ReadAllText(path),
                    metadata);
                if (!metadata.TryToPose(
                        out var rawPose,
                        out var missingField))
                {
                    error =
                        $"{label} is missing required field " +
                        $"{missingField}.";
                    return false;
                }

                return TryNormalizePose(
                    rawPose,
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

            if (!TryNormalizeQuaternion(
                    pose.rotation,
                    out var normalizedRotation))
            {
                error = $"{label} has an invalid zero rotation.";
                return false;
            }

            normalized = new Pose(
                pose.position,
                normalizedRotation);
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
                var replacementError =
                    $"Failed to replace {destinationPath}: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                if (!string.IsNullOrEmpty(adjustedPathToInvalidate))
                {
                    if (!TryInvalidatePairFiles(
                            adjustedPathToInvalidate,
                            destinationPath,
                            out var invalidationError))
                    {
                        replacementError +=
                            $" Exact pair invalidation also failed: " +
                            invalidationError;
                    }
                }

                error = replacementError;
                return false;
            }
            finally
            {
                TryDeleteFile(temporaryPath);
            }
        }

        private static bool TryInvalidatePairFiles(
            string adjustedPath,
            string originalPath,
            out string error)
        {
            var errors = new List<string>();
            if (!TryDeleteRequiredPairFile(
                    adjustedPath,
                    out var adjustedError))
            {
                errors.Add(adjustedError);
            }
            if (!TryDeleteRequiredPairFile(
                    originalPath,
                    out var originalError))
            {
                errors.Add(originalError);
            }

            error = string.Join(" ", errors);
            return errors.Count == 0;
        }

        private static bool TryDeleteRequiredPairFile(
            string path,
            out string error)
        {
            error = string.Empty;
            if (string.IsNullOrEmpty(path))
            {
                return true;
            }

            if (Directory.Exists(path))
            {
                error =
                    $"Required calibration pair file path is an unexpected " +
                    $"directory: {path}.";
                return false;
            }

            try
            {
                if (File.Exists(path))
                {
                    File.Delete(path);
                }

                if (File.Exists(path) ||
                    Directory.Exists(path))
                {
                    error =
                        $"Required calibration pair file still exists: " +
                        path;
                    return false;
                }

                return true;
            }
            catch (Exception exception)
            {
                error =
                    $"Failed to delete required calibration pair file " +
                    $"{path}: {exception.GetType().Name}: " +
                    exception.Message;
                return false;
            }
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
            var expectedAdjusted = AdjustmentPath(selection.robotMarkerSessionId);
            if (!PathsEqual(
                    expectedOriginal,
                    selection.originalPath) ||
                !PathsEqual(
                    expectedAdjusted,
                    selection.adjustedPath) ||
                !IsDescendant(m_adjustmentRoot, selection.adjustedPath))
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

        private string AdjustmentPath(string robotMarkerSessionId)
        {
            return Path.Combine(
                m_adjustmentRoot,
                robotMarkerSessionId,
                AdjustmentFileName);
        }

        private bool DeleteAdjustment(
            string robotMarkerSessionDirectory,
            out string error)
        {
            error = string.Empty;
            if (!TryGetSessionId(
                    robotMarkerSessionDirectory,
                    "RobotMarkerCalibration",
                    out var robotMarkerSessionId,
                    out error))
            {
                return false;
            }

            var adjustmentPath = AdjustmentPath(robotMarkerSessionId);
            if (!IsDescendant(m_adjustmentRoot, adjustmentPath))
            {
                error = $"Unsafe Robot Marker adjustment delete target: {adjustmentPath}";
                return false;
            }

            try
            {
                if (File.Exists(adjustmentPath))
                {
                    File.Delete(adjustmentPath);
                }

                return true;
            }
            catch (Exception exception)
            {
                error =
                    $"Failed to delete Robot Marker adjustment: " +
                    $"{exception.GetType().Name}: {exception.Message}";
                return false;
            }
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
            return TryNormalizeQuaternion(
                value,
                out var normalized)
                ? normalized
                : Quaternion.identity;
        }

        private static bool TryNormalizeQuaternion(
            Quaternion value,
            out Quaternion normalized)
        {
            normalized = default;
            var x = (double)value.x;
            var y = (double)value.y;
            var z = (double)value.z;
            var w = (double)value.w;
            var magnitudeSquared =
                x * x +
                y * y +
                z * z +
                w * w;
            if (double.IsNaN(magnitudeSquared) ||
                double.IsInfinity(magnitudeSquared) ||
                magnitudeSquared <= 1e-8d)
            {
                return false;
            }

            var magnitude = Math.Sqrt(magnitudeSquared);
            if (double.IsNaN(magnitude) ||
                double.IsInfinity(magnitude) ||
                magnitude <= 0d)
            {
                return false;
            }

            normalized = new Quaternion(
                (float)(x / magnitude),
                (float)(y / magnitude),
                (float)(z / magnitude),
                (float)(w / magnitude));
            if (!IsFinite(normalized))
            {
                normalized = default;
                return false;
            }

            var normalizedMagnitudeSquared =
                (double)normalized.x * normalized.x +
                (double)normalized.y * normalized.y +
                (double)normalized.z * normalized.z +
                (double)normalized.w * normalized.w;
            if (double.IsNaN(normalizedMagnitudeSquared) ||
                double.IsInfinity(normalizedMagnitudeSquared) ||
                normalizedMagnitudeSquared <= 1e-8d)
            {
                normalized = default;
                return false;
            }

            return true;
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
        private sealed class PoseMetadata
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

            public static PoseMetadata MissingSentinel()
            {
                return new PoseMetadata
                {
                    position =
                        SerializableVector3.MissingSentinel(),
                    rotation_xyzw =
                        SerializableQuaternion.MissingSentinel()
                };
            }

            public bool TryToPose(
                out Pose pose,
                out string missingField)
            {
                pose = default;
                missingField = string.Empty;
                if (position == null ||
                    position.AllMissing)
                {
                    missingField = "position";
                    return false;
                }
                if (float.IsNaN(position.x))
                {
                    missingField = "position.x";
                    return false;
                }
                if (float.IsNaN(position.y))
                {
                    missingField = "position.y";
                    return false;
                }
                if (float.IsNaN(position.z))
                {
                    missingField = "position.z";
                    return false;
                }
                if (rotation_xyzw == null ||
                    rotation_xyzw.AllMissing)
                {
                    missingField = "rotation_xyzw";
                    return false;
                }
                if (float.IsNaN(rotation_xyzw.x))
                {
                    missingField = "rotation_xyzw.x";
                    return false;
                }
                if (float.IsNaN(rotation_xyzw.y))
                {
                    missingField = "rotation_xyzw.y";
                    return false;
                }
                if (float.IsNaN(rotation_xyzw.z))
                {
                    missingField = "rotation_xyzw.z";
                    return false;
                }
                if (float.IsNaN(rotation_xyzw.w))
                {
                    missingField = "rotation_xyzw.w";
                    return false;
                }

                pose = new Pose(
                    position.ToVector3(),
                    rotation_xyzw.ToQuaternion());
                return true;
            }
        }

        [Serializable]
        private sealed class SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public bool AllMissing =>
                float.IsNaN(x) &&
                float.IsNaN(y) &&
                float.IsNaN(z);

            public static SerializableVector3 From(Vector3 value)
            {
                return new SerializableVector3
                {
                    x = value.x,
                    y = value.y,
                    z = value.z
                };
            }

            public static SerializableVector3 MissingSentinel()
            {
                return new SerializableVector3
                {
                    x = float.NaN,
                    y = float.NaN,
                    z = float.NaN
                };
            }

            public Vector3 ToVector3()
            {
                return new Vector3(x, y, z);
            }
        }

        [Serializable]
        private sealed class SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public bool AllMissing =>
                float.IsNaN(x) &&
                float.IsNaN(y) &&
                float.IsNaN(z) &&
                float.IsNaN(w);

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

            public static SerializableQuaternion MissingSentinel()
            {
                return new SerializableQuaternion
                {
                    x = float.NaN,
                    y = float.NaN,
                    z = float.NaN,
                    w = float.NaN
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
