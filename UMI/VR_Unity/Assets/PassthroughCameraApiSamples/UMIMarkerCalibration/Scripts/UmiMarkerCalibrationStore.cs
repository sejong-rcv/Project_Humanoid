using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMIMarkerCalibration
{
    public sealed class UmiMarkerCalibrationRecord
    {
        public string FilePath;
        public string TrackerRole;
        public string TrackerSerial;
        public string StreamId;
        public string Origin;
        public Pose MarkerFromTracker;
        public Pose TrackerFromMarker;
        public MarkerBoardCalibrationResult Result;
        public int SampleCount;
    }

    public static class UmiMarkerCalibrationStore
    {
        public const int SchemaVersion = 1;
        public const string DirectoryName = "UMIMarkerCalibration";
        public const string RightRole = "RightUMI";
        public const string LeftRole = "LeftUMI";

        public static bool IsSupportedRole(string role) => role == RightRole || role == LeftRole;

        public static string FileName(string role)
        {
            if (role == RightRole) return "umi_marker_calibration_right.json";
            if (role == LeftRole) return "umi_marker_calibration_left.json";
            throw new ArgumentException("Unsupported UMI tracker role", nameof(role));
        }

        public static string Save(string root, string role, string serial, string streamId, string origin,
            MarkerBoardCalibrationResult result, IReadOnlyList<MarkerBoardCalibrationPosePair> samples)
        {
            if (!IsSupportedRole(role) || string.IsNullOrWhiteSpace(serial) || string.IsNullOrWhiteSpace(streamId) ||
                string.IsNullOrWhiteSpace(origin) || result == null || samples == null || samples.Count == 0 ||
                !MarkerBoardCalibrationPoseUtility.Finite(result.MarkerFromWorldAnker) ||
                !MarkerBoardCalibrationPoseUtility.Finite(result.QuestFromSteamVr) || samples.Any(sample =>
                    sample.CameraSequence < 0 || sample.TrackerSequence < 0 ||
                    string.IsNullOrWhiteSpace(sample.CameraTimestamp) ||
                    !MarkerBoardCalibrationPoseUtility.Finite(sample.Marker) ||
                    !MarkerBoardCalibrationPoseUtility.Finite(sample.WorldAnker)))
                throw new InvalidOperationException("Cannot save an incomplete UMI tracker-marker calibration.");

            Directory.CreateDirectory(root);
            var markerFromTracker = result.MarkerFromWorldAnker;
            var document = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "umi_marker_calibration",
                ["coordinate_convention"] = MarkerBoardCalibrationPoseUtility.CoordinateConvention,
                ["transform_convention"] = MarkerBoardCalibrationPoseUtility.TransformConvention,
                ["marker_dictionary"] = MarkerBoardCalibrationStore.MarkerDictionary,
                ["marker_id"] = MarkerBoardCalibrationStore.MarkerId,
                ["marker_size_m"] = MarkerBoardCalibrationStore.MarkerSizeMeters,
                ["tracker_role"] = role,
                ["tracker_serial"] = serial,
                ["stream_id"] = streamId,
                ["origin"] = origin,
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["sample_count"] = samples.Count,
                ["T_Marker_Tracker"] = MarkerBoardCalibrationPoseUtility.Write(markerFromTracker),
                ["T_Tracker_Marker"] = MarkerBoardCalibrationPoseUtility.Write(HmdViveHandEyeSolver.Inverse(markerFromTracker)),
                ["T_Quest_SteamVrUnity_diagnostic"] = MarkerBoardCalibrationPoseUtility.Write(result.QuestFromSteamVr),
                ["position_rms_m"] = result.PositionRmsMeters,
                ["rotation_rms_deg"] = result.RotationRmsDegrees,
                ["max_position_error_m"] = result.MaxPositionErrorMeters,
                ["max_rotation_error_deg"] = result.MaxRotationErrorDegrees,
                ["excitation_ratio"] = result.ExcitationRatio,
                ["samples"] = new JArray(samples.Select(sample => new JObject
                {
                    ["camera_sequence"] = sample.CameraSequence,
                    ["tracker_sequence"] = sample.TrackerSequence,
                    ["camera_timestamp"] = sample.CameraTimestamp,
                    ["T_Quest_Marker"] = MarkerBoardCalibrationPoseUtility.Write(sample.Marker),
                    ["T_SteamVrUnity_Tracker"] = MarkerBoardCalibrationPoseUtility.Write(sample.WorldAnker)
                }))
            };
            return SceneArtifactSelection.SaveLatest(root, FileName(role), document.ToString());
        }

        public static bool TryLoad(string root, string role, out UmiMarkerCalibrationRecord record,
            out string status, string filePath = null)
        {
            record = null;
            status = role + ": NOT SAVED";
            if (!IsSupportedRole(role)) return false;
            try
            {
                var path = SceneArtifactSelection.Candidates(root, FileName(role), false, filePath).FirstOrDefault();
                if (path == null) return false;
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    ((string)data["record_kind"] != "umi_marker_calibration" &&
                     (string)data["record_kind"] != "umi_tracker_marker_mount") ||
                    (string)data["coordinate_convention"] != MarkerBoardCalibrationPoseUtility.CoordinateConvention ||
                    (string)data["transform_convention"] != MarkerBoardCalibrationPoseUtility.TransformConvention ||
                    (string)data["marker_dictionary"] != MarkerBoardCalibrationStore.MarkerDictionary ||
                    (int?)data["marker_id"] != MarkerBoardCalibrationStore.MarkerId ||
                    Math.Abs(((double?)data["marker_size_m"] ?? double.NaN) -
                             MarkerBoardCalibrationStore.MarkerSizeMeters) > 0.000001 ||
                    (string)data["tracker_role"] != role)
                    throw new FormatException("Unsupported UMI tracker-marker record contract");
                var markerFromTracker = MarkerBoardCalibrationPoseUtility.Read(data["T_Marker_Tracker"]);
                var trackerFromMarker = MarkerBoardCalibrationPoseUtility.Read(data["T_Tracker_Marker"]);
                if (!MarkerBoardCalibrationPoseUtility.SamePose(trackerFromMarker,
                        HmdViveHandEyeSolver.Inverse(markerFromTracker)))
                    throw new FormatException("Stored inverse transform does not match");
                var result = new MarkerBoardCalibrationResult
                {
                    MarkerFromWorldAnker = markerFromTracker,
                    QuestFromSteamVr = MarkerBoardCalibrationPoseUtility.Read(data["T_Quest_SteamVrUnity_diagnostic"]),
                    PositionRmsMeters = FiniteFloat(data, "position_rms_m"),
                    RotationRmsDegrees = FiniteFloat(data, "rotation_rms_deg"),
                    MaxPositionErrorMeters = FiniteFloat(data, "max_position_error_m"),
                    MaxRotationErrorDegrees = FiniteFloat(data, "max_rotation_error_deg"),
                    ExcitationRatio = FiniteDouble(data, "excitation_ratio")
                };
                var sampleCount = (int?)data["sample_count"] ?? -1;
                if (sampleCount <= 0 || string.IsNullOrWhiteSpace((string)data["tracker_serial"]) ||
                    string.IsNullOrWhiteSpace((string)data["stream_id"]) ||
                    string.IsNullOrWhiteSpace((string)data["origin"])) throw new FormatException("Incomplete record");
                record = new UmiMarkerCalibrationRecord
                {
                    FilePath = path,
                    TrackerRole = role,
                    TrackerSerial = (string)data["tracker_serial"],
                    StreamId = (string)data["stream_id"],
                    Origin = (string)data["origin"],
                    MarkerFromTracker = markerFromTracker,
                    TrackerFromMarker = trackerFromMarker,
                    Result = result,
                    SampleCount = sampleCount
                };
                status = role + ": LOADED";
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                status = role + ": INVALID JSON";
                return false;
            }
        }

        private static float FiniteFloat(JObject data, string key)
        {
            var value = (float?)data[key];
            if (!value.HasValue || float.IsNaN(value.Value) || float.IsInfinity(value.Value))
                throw new FormatException("Invalid " + key);
            return value.Value;
        }

        private static double FiniteDouble(JObject data, string key)
        {
            var value = (double?)data[key];
            if (!value.HasValue || double.IsNaN(value.Value) || double.IsInfinity(value.Value))
                throw new FormatException("Invalid " + key);
            return value.Value;
        }
    }
}
