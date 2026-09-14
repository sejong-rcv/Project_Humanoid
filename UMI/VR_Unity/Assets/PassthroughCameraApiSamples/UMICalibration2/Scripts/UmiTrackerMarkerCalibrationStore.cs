using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration2
{
    public sealed class UmiTrackerMarkerCalibrationRecord
    {
        public string FilePath;
        public string TrackerRole;
        public string TrackerSerial;
        public string StreamId;
        public string Origin;
        public Pose MarkerFromTracker;
        public Pose TrackerFromMarker;
        public TrackerMarkerCalibrationResult Result;
        public int SampleCount;
    }

    public static class UmiTrackerMarkerCalibrationStore
    {
        public const int SchemaVersion = 1;
        public const string DirectoryName = "UMITrackerMarkerCalibration";
        public const string RightRole = "RightUMI";
        public const string LeftRole = "LeftUMI";

        public static bool IsSupportedRole(string role) => role == RightRole || role == LeftRole;

        public static string FileName(string role)
        {
            if (role == RightRole) return "right_umi_marker_calibration.json";
            if (role == LeftRole) return "left_umi_marker_calibration.json";
            throw new ArgumentException("Unsupported UMI tracker role", nameof(role));
        }

        public static string Save(string root, string role, string serial, string streamId, string origin,
            TrackerMarkerCalibrationResult result, IReadOnlyList<TrackerMarkerPosePair> samples)
        {
            if (!IsSupportedRole(role) || string.IsNullOrWhiteSpace(serial) || string.IsNullOrWhiteSpace(streamId) ||
                string.IsNullOrWhiteSpace(origin) || result == null || samples == null || samples.Count == 0 ||
                !TrackerMarkerPoseUtility.Finite(result.MarkerFromWorldAnker) ||
                !TrackerMarkerPoseUtility.Finite(result.QuestFromSteamVr) || samples.Any(sample =>
                    sample.CameraSequence < 0 || sample.TrackerSequence < 0 ||
                    string.IsNullOrWhiteSpace(sample.CameraTimestamp) ||
                    !TrackerMarkerPoseUtility.Finite(sample.Marker) ||
                    !TrackerMarkerPoseUtility.Finite(sample.WorldAnker)))
                throw new InvalidOperationException("Cannot save an incomplete UMI tracker-marker calibration.");

            Directory.CreateDirectory(root);
            var markerFromTracker = result.MarkerFromWorldAnker;
            var document = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "umi_tracker_marker_mount",
                ["coordinate_convention"] = TrackerMarkerPoseUtility.CoordinateConvention,
                ["transform_convention"] = TrackerMarkerPoseUtility.TransformConvention,
                ["marker_dictionary"] = TrackerMarkerCalibrationStore.MarkerDictionary,
                ["marker_id"] = TrackerMarkerCalibrationStore.MarkerId,
                ["marker_size_m"] = TrackerMarkerCalibrationStore.MarkerSizeMeters,
                ["tracker_role"] = role,
                ["tracker_serial"] = serial,
                ["stream_id"] = streamId,
                ["origin"] = origin,
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["sample_count"] = samples.Count,
                ["T_Marker_Tracker"] = TrackerMarkerPoseUtility.Write(markerFromTracker),
                ["T_Tracker_Marker"] = TrackerMarkerPoseUtility.Write(HmdViveHandEyeSolver.Inverse(markerFromTracker)),
                ["T_Quest_SteamVrUnity_diagnostic"] = TrackerMarkerPoseUtility.Write(result.QuestFromSteamVr),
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
                    ["T_Quest_Marker"] = TrackerMarkerPoseUtility.Write(sample.Marker),
                    ["T_SteamVrUnity_Tracker"] = TrackerMarkerPoseUtility.Write(sample.WorldAnker)
                }))
            };
            var path = Path.Combine(root, FileName(role));
            File.WriteAllText(path, document.ToString());
            return path;
        }

        public static bool TryLoad(string root, string role, out UmiTrackerMarkerCalibrationRecord record,
            out string status)
        {
            record = null;
            status = role + ": NOT SAVED";
            if (!IsSupportedRole(role)) return false;
            var path = Path.Combine(root, FileName(role));
            if (!File.Exists(path)) return false;
            try
            {
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    (string)data["record_kind"] != "umi_tracker_marker_mount" ||
                    (string)data["coordinate_convention"] != TrackerMarkerPoseUtility.CoordinateConvention ||
                    (string)data["transform_convention"] != TrackerMarkerPoseUtility.TransformConvention ||
                    (string)data["marker_dictionary"] != TrackerMarkerCalibrationStore.MarkerDictionary ||
                    (int?)data["marker_id"] != TrackerMarkerCalibrationStore.MarkerId ||
                    Math.Abs(((double?)data["marker_size_m"] ?? double.NaN) -
                             TrackerMarkerCalibrationStore.MarkerSizeMeters) > 0.000001 ||
                    (string)data["tracker_role"] != role)
                    throw new FormatException("Unsupported UMI tracker-marker record contract");
                var markerFromTracker = TrackerMarkerPoseUtility.Read(data["T_Marker_Tracker"]);
                var trackerFromMarker = TrackerMarkerPoseUtility.Read(data["T_Tracker_Marker"]);
                if (!TrackerMarkerPoseUtility.SamePose(trackerFromMarker,
                        HmdViveHandEyeSolver.Inverse(markerFromTracker)))
                    throw new FormatException("Stored inverse transform does not match");
                var result = new TrackerMarkerCalibrationResult
                {
                    MarkerFromWorldAnker = markerFromTracker,
                    QuestFromSteamVr = TrackerMarkerPoseUtility.Read(data["T_Quest_SteamVrUnity_diagnostic"]),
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
                record = new UmiTrackerMarkerCalibrationRecord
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
