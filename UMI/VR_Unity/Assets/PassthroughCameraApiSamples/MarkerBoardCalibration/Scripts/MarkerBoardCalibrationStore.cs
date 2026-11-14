using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    public static class MarkerBoardCalibrationStore
    {
        public const int SchemaVersion = 1;
        public const string MarkerDictionary = "DICT_6X6_100";
        public const int MarkerId = 0;
        public const float MarkerSizeMeters = 0.08f;
        private const float LegacyMountMarkerSizeMeters = 0.10f;
        public const string TrackerRole = "WorldAnker";
        public const string RotationTrimFileName = "coordinate_calibration_rotation_trim.json";

        public static string SaveCapture(string root, string serial, string streamId, string origin,
            IReadOnlyList<MarkerBoardCalibrationPosePair> samples, string message)
        {
            var document = new JObject
            {
                ["schema_version"] = SchemaVersion, ["record_kind"] = "markerboard_calibration_capture",
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["coordinate_convention"] = MarkerBoardCalibrationPoseUtility.CoordinateConvention,
                ["transform_convention"] = MarkerBoardCalibrationPoseUtility.TransformConvention,
                ["tracker_serial"] = serial, ["stream_id"] = streamId, ["origin"] = origin,
                ["marker_dictionary"] = MarkerDictionary, ["marker_id"] = MarkerId,
                ["marker_size_m"] = MarkerSizeMeters, ["sample_count"] = samples.Count,
                ["message"] = message,
                ["samples"] = new JArray(samples.Select(s => new JObject
                {
                    ["camera_sequence"] = s.CameraSequence, ["tracker_sequence"] = s.TrackerSequence,
                    ["camera_timestamp"] = s.CameraTimestamp,
                    ["T_Quest_Marker"] = MarkerBoardCalibrationPoseUtility.Write(s.Marker),
                    ["T_SteamVrUnity_WorldAnker"] = MarkerBoardCalibrationPoseUtility.Write(s.WorldAnker)
                }))
            };
            var path = Path.Combine(NewDirectory(root, "capture"), "markerboard_calibration_capture.json");
            AtomicWrite(path, document.ToString());
            return path;
        }

        public static string SaveMount(string root, MarkerBoardCalibrationResult result, string serial,
            string streamId, string origin, IReadOnlyList<MarkerBoardCalibrationPosePair> samples)
        {
            if (result == null || string.IsNullOrWhiteSpace(serial) || string.IsNullOrWhiteSpace(streamId) ||
                string.IsNullOrWhiteSpace(origin) || !MarkerBoardCalibrationPoseUtility.Finite(result.MarkerFromWorldAnker) ||
                !MarkerBoardCalibrationPoseUtility.Finite(result.QuestFromSteamVr) || samples == null || samples.Count == 0 ||
                samples.Any(s => s.CameraSequence < 0 || s.TrackerSequence < 0 ||
                    string.IsNullOrWhiteSpace(s.CameraTimestamp) || !MarkerBoardCalibrationPoseUtility.Finite(s.Marker) ||
                    !MarkerBoardCalibrationPoseUtility.Finite(s.WorldAnker)))
                throw new InvalidOperationException("Cannot save an incomplete calibration.");
            var mountId = Guid.NewGuid().ToString("N");
            var directory = NewDirectory(root, "calibration");
            var sampleArray = new JArray(samples.Select(s => new JObject
            {
                ["camera_sequence"] = s.CameraSequence, ["tracker_sequence"] = s.TrackerSequence,
                ["camera_timestamp"] = s.CameraTimestamp,
                ["T_Quest_Marker"] = MarkerBoardCalibrationPoseUtility.Write(s.Marker),
                ["T_SteamVrUnity_WorldAnker"] = MarkerBoardCalibrationPoseUtility.Write(s.WorldAnker)
            }));
            var document = Common("markerboard_calibration", serial, mountId, streamId, origin);
            document["created_utc"] = DateTime.UtcNow.ToString("O");
            document["sample_count"] = samples.Count;
            document["T_Marker_WorldAnker"] = MarkerBoardCalibrationPoseUtility.Write(result.MarkerFromWorldAnker);
            document["T_Quest_SteamVrUnity"] = MarkerBoardCalibrationPoseUtility.Write(result.QuestFromSteamVr);
            document["position_rms_m"] = result.PositionRmsMeters;
            document["rotation_rms_deg"] = result.RotationRmsDegrees;
            document["max_position_error_m"] = result.MaxPositionErrorMeters;
            document["max_rotation_error_deg"] = result.MaxRotationErrorDegrees;
            document["excitation_ratio"] = result.ExcitationRatio;
            AtomicWrite(Path.Combine(directory, "markerboard_calibration_samples.json"), sampleArray.ToString());
            var path = Path.Combine(directory, "markerboard_calibration.json");
            AtomicWrite(path, document.ToString());
            SceneArtifactSelection.Select(root, "markerboard_calibration.json", path);
            return path;
        }

        public static string SaveFixedMarker(string root, MarkerBoardCalibrationRecord mount, Pose steamVrFromMarker,
            string streamId, string origin)
        {
            if (!ValidMount(mount) || !MarkerBoardCalibrationPoseUtility.Finite(steamVrFromMarker) ||
                string.IsNullOrWhiteSpace(streamId) || string.IsNullOrWhiteSpace(origin))
                throw new InvalidOperationException("Cannot save an incomplete fixed-marker registration.");
            var directory = NewDirectory(root, "registration");
            var document = Common("coordinate_calibration_registration", mount.TrackerSerial, mount.MountId, streamId, origin);
            document["registration_id"] = Guid.NewGuid().ToString("N");
            document["created_utc"] = DateTime.UtcNow.ToString("O");
            document["T_Marker_WorldAnker"] = MarkerBoardCalibrationPoseUtility.Write(mount.MarkerFromWorldAnker);
            document["T_SteamVrUnity_Marker"] = MarkerBoardCalibrationPoseUtility.Write(steamVrFromMarker);
            var path = Path.Combine(directory, "coordinate_calibration_registration.json");
            AtomicWrite(path, document.ToString());
            SceneArtifactSelection.Select(root, "coordinate_calibration_registration.json", path);
            return path;
        }

        public static bool LoadLatestMount(string root, out MarkerBoardCalibrationRecord record, out string status,
            string filePath = null)
        {
            record = null;
            status = "NOT APPLIED (no mount file)";
            try
            {
                var path = SceneArtifactSelection.Candidates(root, "markerboard_calibration.json", true, filePath).FirstOrDefault();
                if (path == null) return false;
                var data = ReadCommon(path, "markerboard_calibration", true);
                var result = new MarkerBoardCalibrationResult
                {
                    MarkerFromWorldAnker = MarkerBoardCalibrationPoseUtility.Read(data["T_Marker_WorldAnker"]),
                    QuestFromSteamVr = MarkerBoardCalibrationPoseUtility.Read(data["T_Quest_SteamVrUnity"]),
                    PositionRmsMeters = RequiredFiniteFloat(data, "position_rms_m"),
                    RotationRmsDegrees = RequiredFiniteFloat(data, "rotation_rms_deg"),
                    MaxPositionErrorMeters = RequiredFiniteFloat(data, "max_position_error_m"),
                    MaxRotationErrorDegrees = RequiredFiniteFloat(data, "max_rotation_error_deg"),
                    ExcitationRatio = RequiredFiniteDouble(data, "excitation_ratio")
                };
                if (result.PositionRmsMeters < 0f || result.PositionRmsMeters > 0.02f ||
                    result.RotationRmsDegrees < 0f || result.RotationRmsDegrees > 2f ||
                    result.MaxPositionErrorMeters < 0f || result.MaxPositionErrorMeters > 0.04f ||
                    result.MaxRotationErrorDegrees < 0f || result.MaxRotationErrorDegrees > 4f ||
                    result.ExcitationRatio < 0.02d) throw new FormatException("Calibration quality gates failed");
                record = new MarkerBoardCalibrationRecord
                {
                    FilePath = path, MountId = RequiredString(data, "mount_id"),
                    TrackerSerial = RequiredString(data, "tracker_serial"), StreamId = RequiredString(data, "stream_id"),
                    Origin = RequiredString(data, "origin"), MarkerFromWorldAnker = result.MarkerFromWorldAnker, Result = result
                };
                status = "LOADED / NOT APPLIED";
                return true;
            }
            catch (Exception error) when (Expected(error))
            {
                status = "NOT APPLIED (invalid/unreadable newest mount file)";
                return false;
            }
        }

        public static bool TryLoadFixedMarker(string root, MarkerBoardCalibrationRecord mount,
            out CoordinateCalibrationRegistrationRecord record, out string status, string filePath = null)
        {
            record = null;
            status = "NOT APPLIED (no matching fixed marker)";
            if (!ValidMount(mount)) return false;
            try
            {
                foreach (var path in SceneArtifactSelection.Candidates(root, "coordinate_calibration_registration.json", true, filePath))
                {
                    var identity = JObject.Parse(File.ReadAllText(path));
                    if ((string)identity["mount_id"] != mount.MountId ||
                        (string)identity["tracker_serial"] != mount.TrackerSerial) continue;
                    var data = ReadCommon(path, "coordinate_calibration_registration");
                    if (!MarkerBoardCalibrationPoseUtility.SamePose(MarkerBoardCalibrationPoseUtility.Read(data["T_Marker_WorldAnker"]),
                            mount.MarkerFromWorldAnker)) continue;
                    record = new CoordinateCalibrationRegistrationRecord
                    {
                        FilePath = path, RegistrationId = RequiredString(data, "registration_id"), MountId = mount.MountId,
                        TrackerSerial = mount.TrackerSerial, StreamId = RequiredString(data, "stream_id"),
                        Origin = RequiredString(data, "origin"),
                        SteamVrFromMarker = MarkerBoardCalibrationPoseUtility.Read(data["T_SteamVrUnity_Marker"])
                    };
                    status = "FIXED MARKER LOADED / NOT APPLIED";
                    return true;
                }
                return false;
            }
            catch (Exception error) when (Expected(error))
            {
                status = "NOT APPLIED (invalid/unreadable newest fixed marker file)";
                return false;
            }
        }

        public static void SaveRotationTrim(string root, MarkerBoardCalibrationRecord mount, Vector3 degrees)
        {
            if (!ValidMount(mount) || string.IsNullOrWhiteSpace(root) || !Finite(degrees))
                throw new InvalidOperationException("Cannot save an incomplete rotation trim.");
            Directory.CreateDirectory(root);
            var document = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "coordinate_calibration_rotation_trim",
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["mount_id"] = mount.MountId,
                ["tracker_serial"] = mount.TrackerSerial,
                ["rotation_trim_deg_xyz"] = new JArray(degrees.x, degrees.y, degrees.z)
            };
            SceneArtifactSelection.SaveLatest(root, RotationTrimFileName, document.ToString());
        }

        public static bool TryLoadRotationTrim(string root, MarkerBoardCalibrationRecord mount, out Vector3 degrees,
            string filePath = null)
        {
            degrees = Vector3.zero;
            if (!ValidMount(mount) || string.IsNullOrWhiteSpace(root)) return false;
            try
            {
                var path = SceneArtifactSelection.Candidates(root, RotationTrimFileName, false, filePath).FirstOrDefault();
                if (path == null) return false;
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    !MatchesKind((string)data["record_kind"], "coordinate_calibration_rotation_trim") ||
                    (string)data["mount_id"] != mount.MountId ||
                    (string)data["tracker_serial"] != mount.TrackerSerial ||
                    !(data["rotation_trim_deg_xyz"] is JArray values) || values.Count != 3)
                    return false;
                degrees = new Vector3((float)values[0], (float)values[1], (float)values[2]);
                return Finite(degrees);
            }
            catch (Exception error) when (Expected(error))
            {
                degrees = Vector3.zero;
                return false;
            }
        }

        private static JObject Common(string kind, string serial, string mountId, string streamId, string origin) => new JObject
        {
            ["schema_version"] = SchemaVersion, ["record_kind"] = kind,
            ["coordinate_convention"] = MarkerBoardCalibrationPoseUtility.CoordinateConvention,
            ["transform_convention"] = MarkerBoardCalibrationPoseUtility.TransformConvention,
            ["marker_dictionary"] = MarkerDictionary, ["marker_id"] = MarkerId,
            ["marker_size_m"] = MarkerSizeMeters, ["tracker_role"] = TrackerRole,
            ["tracker_serial"] = serial, ["mount_id"] = mountId, ["stream_id"] = streamId, ["origin"] = origin
        };

        private static JObject ReadCommon(string path, string kind, bool allowLegacyMountMarkerSize = false)
        {
            var data = JObject.Parse(File.ReadAllText(path));
            var markerSize = (double?)data["marker_size_m"] ?? double.NaN;
            if ((int?)data["schema_version"] != SchemaVersion || !MatchesKind((string)data["record_kind"], kind) ||
                (string)data["coordinate_convention"] != MarkerBoardCalibrationPoseUtility.CoordinateConvention ||
                (string)data["transform_convention"] != MarkerBoardCalibrationPoseUtility.TransformConvention ||
                (string)data["marker_dictionary"] != MarkerDictionary || (int?)data["marker_id"] != MarkerId ||
                (Math.Abs(markerSize - MarkerSizeMeters) > 0.000001 &&
                 (!allowLegacyMountMarkerSize ||
                  Math.Abs(markerSize - LegacyMountMarkerSizeMeters) > 0.000001)) ||
                (string)data["tracker_role"] != TrackerRole) throw new FormatException("Unsupported record contract");
            RequiredString(data, "tracker_serial"); RequiredString(data, "mount_id");
            RequiredString(data, "stream_id"); RequiredString(data, "origin");
            return data;
        }

        private static bool MatchesKind(string actual, string canonical) => actual == canonical || actual == (canonical switch
        {
            "markerboard_calibration" => "tracker_marker_mount",
            "coordinate_calibration_registration" => "tracker_marker_fixed",
            "coordinate_calibration_rotation_trim" => "coordinate_rotation_trim",
            _ => canonical
        });

        private static string NewDirectory(string root, string kind) { Directory.CreateDirectory(root); var path = Path.Combine(root,
            DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") + "_" + kind + "_" + Guid.NewGuid().ToString("N").Substring(0, 8)); Directory.CreateDirectory(path); return path; }
        private static void AtomicWrite(string path, string text) { var temp = path + ".tmp"; File.WriteAllText(temp, text); File.Move(temp, path); }
        private static bool ValidMount(MarkerBoardCalibrationRecord value) => value != null && !string.IsNullOrWhiteSpace(value.MountId) &&
            !string.IsNullOrWhiteSpace(value.TrackerSerial) && MarkerBoardCalibrationPoseUtility.Finite(value.MarkerFromWorldAnker);
        private static bool Finite(Vector3 value) => !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) && !float.IsNaN(value.z) && !float.IsInfinity(value.z);
        private static string RequiredString(JObject data, string name) { var value = (string)data[name]; if (string.IsNullOrWhiteSpace(value)) throw new FormatException("Missing " + name); return value; }
        private static float RequiredFiniteFloat(JObject data, string name) { var value = (float?)data[name]; if (!value.HasValue || float.IsNaN(value.Value) || float.IsInfinity(value.Value)) throw new FormatException("Invalid " + name); return value.Value; }
        private static double RequiredFiniteDouble(JObject data, string name) { var value = (double?)data[name]; if (!value.HasValue || double.IsNaN(value.Value) || double.IsInfinity(value.Value)) throw new FormatException("Invalid " + name); return value.Value; }
        private static bool Expected(Exception error) => error is IOException || error is UnauthorizedAccessException || error is JsonException || error is FormatException || error is InvalidCastException || error is ArgumentException || error is OverflowException;
    }
}
