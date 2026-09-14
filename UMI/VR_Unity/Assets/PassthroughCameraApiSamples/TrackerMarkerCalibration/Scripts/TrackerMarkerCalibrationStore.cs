using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.TrackerMarkerCalibration
{
    public static class TrackerMarkerCalibrationStore
    {
        public const int SchemaVersion = 1;
        public const string MarkerDictionary = "DICT_6X6_100";
        public const int MarkerId = 0;
        public const float MarkerSizeMeters = 0.08f;
        private const float LegacyMountMarkerSizeMeters = 0.10f;
        public const string TrackerRole = "WorldAnker";
        public const string RotationTrimFileName = "coordinate_rotation_trim.json";

        public static string SaveMount(string root, TrackerMarkerCalibrationResult result, string serial,
            string streamId, string origin, IReadOnlyList<TrackerMarkerPosePair> samples)
        {
            if (result == null || string.IsNullOrWhiteSpace(serial) || string.IsNullOrWhiteSpace(streamId) ||
                string.IsNullOrWhiteSpace(origin) || !TrackerMarkerPoseUtility.Finite(result.MarkerFromWorldAnker) ||
                !TrackerMarkerPoseUtility.Finite(result.QuestFromSteamVr) || samples == null || samples.Count == 0 ||
                samples.Any(s => s.CameraSequence < 0 || s.TrackerSequence < 0 ||
                    string.IsNullOrWhiteSpace(s.CameraTimestamp) || !TrackerMarkerPoseUtility.Finite(s.Marker) ||
                    !TrackerMarkerPoseUtility.Finite(s.WorldAnker)))
                throw new InvalidOperationException("Cannot save an incomplete calibration.");
            var mountId = Guid.NewGuid().ToString("N");
            var directory = NewDirectory(root, "mount");
            var sampleArray = new JArray(samples.Select(s => new JObject
            {
                ["camera_sequence"] = s.CameraSequence, ["tracker_sequence"] = s.TrackerSequence,
                ["camera_timestamp"] = s.CameraTimestamp,
                ["T_Quest_Marker"] = TrackerMarkerPoseUtility.Write(s.Marker),
                ["T_SteamVrUnity_WorldAnker"] = TrackerMarkerPoseUtility.Write(s.WorldAnker)
            }));
            var document = Common("tracker_marker_mount", serial, mountId, streamId, origin);
            document["created_utc"] = DateTime.UtcNow.ToString("O");
            document["sample_count"] = samples.Count;
            document["T_Marker_WorldAnker"] = TrackerMarkerPoseUtility.Write(result.MarkerFromWorldAnker);
            document["T_Quest_SteamVrUnity"] = TrackerMarkerPoseUtility.Write(result.QuestFromSteamVr);
            document["position_rms_m"] = result.PositionRmsMeters;
            document["rotation_rms_deg"] = result.RotationRmsDegrees;
            document["max_position_error_m"] = result.MaxPositionErrorMeters;
            document["max_rotation_error_deg"] = result.MaxRotationErrorDegrees;
            document["excitation_ratio"] = result.ExcitationRatio;
            AtomicWrite(Path.Combine(directory, "samples.json"), sampleArray.ToString());
            var path = Path.Combine(directory, "calibration.json");
            AtomicWrite(path, document.ToString());
            return path;
        }

        public static string SaveFixedMarker(string root, TrackerMarkerMountRecord mount, Pose steamVrFromMarker,
            string streamId, string origin)
        {
            if (!ValidMount(mount) || !TrackerMarkerPoseUtility.Finite(steamVrFromMarker) ||
                string.IsNullOrWhiteSpace(streamId) || string.IsNullOrWhiteSpace(origin))
                throw new InvalidOperationException("Cannot save an incomplete fixed-marker registration.");
            var directory = NewDirectory(root, "fixed");
            var document = Common("tracker_marker_fixed", mount.TrackerSerial, mount.MountId, streamId, origin);
            document["registration_id"] = Guid.NewGuid().ToString("N");
            document["created_utc"] = DateTime.UtcNow.ToString("O");
            document["T_Marker_WorldAnker"] = TrackerMarkerPoseUtility.Write(mount.MarkerFromWorldAnker);
            document["T_SteamVrUnity_Marker"] = TrackerMarkerPoseUtility.Write(steamVrFromMarker);
            var path = Path.Combine(directory, "fixed_marker.json");
            AtomicWrite(path, document.ToString());
            return path;
        }

        public static bool LoadLatestMount(string root, out TrackerMarkerMountRecord record, out string status)
        {
            record = null;
            status = "NOT APPLIED (no mount file)";
            foreach (var path in Latest(root, "calibration.json"))
            try
            {
                var data = ReadCommon(path, "tracker_marker_mount", true);
                var result = new TrackerMarkerCalibrationResult
                {
                    MarkerFromWorldAnker = TrackerMarkerPoseUtility.Read(data["T_Marker_WorldAnker"]),
                    QuestFromSteamVr = TrackerMarkerPoseUtility.Read(data["T_Quest_SteamVrUnity"]),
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
                record = new TrackerMarkerMountRecord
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
            return false;
        }

        public static bool TryLoadFixedMarker(string root, TrackerMarkerMountRecord mount,
            out TrackerMarkerFixedMarkerRecord record, out string status)
        {
            record = null;
            status = "NOT APPLIED (no matching fixed marker)";
            if (!ValidMount(mount)) return false;
            foreach (var path in Latest(root, "fixed_marker.json"))
            try
            {
                var identity = JObject.Parse(File.ReadAllText(path));
                if ((string)identity["mount_id"] != mount.MountId ||
                    (string)identity["tracker_serial"] != mount.TrackerSerial) continue;
                var data = ReadCommon(path, "tracker_marker_fixed");
                if (!TrackerMarkerPoseUtility.SamePose(TrackerMarkerPoseUtility.Read(data["T_Marker_WorldAnker"]),
                        mount.MarkerFromWorldAnker)) continue;
                record = new TrackerMarkerFixedMarkerRecord
                {
                    FilePath = path, RegistrationId = RequiredString(data, "registration_id"), MountId = mount.MountId,
                    TrackerSerial = mount.TrackerSerial, StreamId = RequiredString(data, "stream_id"),
                    Origin = RequiredString(data, "origin"),
                    SteamVrFromMarker = TrackerMarkerPoseUtility.Read(data["T_SteamVrUnity_Marker"])
                };
                status = "FIXED MARKER LOADED / NOT APPLIED";
                return true;
            }
            catch (Exception error) when (Expected(error))
            {
                status = "NOT APPLIED (invalid/unreadable newest fixed marker file)";
                return false;
            }
            return false;
        }

        public static void SaveRotationTrim(string root, TrackerMarkerMountRecord mount, Vector3 degrees)
        {
            if (!ValidMount(mount) || string.IsNullOrWhiteSpace(root) || !Finite(degrees))
                throw new InvalidOperationException("Cannot save an incomplete rotation trim.");
            Directory.CreateDirectory(root);
            var document = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "coordinate_rotation_trim",
                ["mount_id"] = mount.MountId,
                ["tracker_serial"] = mount.TrackerSerial,
                ["rotation_trim_deg_xyz"] = new JArray(degrees.x, degrees.y, degrees.z)
            };
            File.WriteAllText(Path.Combine(root, RotationTrimFileName), document.ToString());
        }

        public static bool TryLoadRotationTrim(string root, TrackerMarkerMountRecord mount, out Vector3 degrees)
        {
            degrees = Vector3.zero;
            if (!ValidMount(mount) || string.IsNullOrWhiteSpace(root)) return false;
            var path = Path.Combine(root, RotationTrimFileName);
            if (!File.Exists(path)) return false;
            try
            {
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    (string)data["record_kind"] != "coordinate_rotation_trim" ||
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
            ["coordinate_convention"] = TrackerMarkerPoseUtility.CoordinateConvention,
            ["transform_convention"] = TrackerMarkerPoseUtility.TransformConvention,
            ["marker_dictionary"] = MarkerDictionary, ["marker_id"] = MarkerId,
            ["marker_size_m"] = MarkerSizeMeters, ["tracker_role"] = TrackerRole,
            ["tracker_serial"] = serial, ["mount_id"] = mountId, ["stream_id"] = streamId, ["origin"] = origin
        };

        private static JObject ReadCommon(string path, string kind, bool allowLegacyMountMarkerSize = false)
        {
            var data = JObject.Parse(File.ReadAllText(path));
            var markerSize = (double?)data["marker_size_m"] ?? double.NaN;
            if ((int?)data["schema_version"] != SchemaVersion || (string)data["record_kind"] != kind ||
                (string)data["coordinate_convention"] != TrackerMarkerPoseUtility.CoordinateConvention ||
                (string)data["transform_convention"] != TrackerMarkerPoseUtility.TransformConvention ||
                (string)data["marker_dictionary"] != MarkerDictionary || (int?)data["marker_id"] != MarkerId ||
                (Math.Abs(markerSize - MarkerSizeMeters) > 0.000001 &&
                 (!allowLegacyMountMarkerSize ||
                  Math.Abs(markerSize - LegacyMountMarkerSizeMeters) > 0.000001)) ||
                (string)data["tracker_role"] != TrackerRole) throw new FormatException("Unsupported record contract");
            RequiredString(data, "tracker_serial"); RequiredString(data, "mount_id");
            RequiredString(data, "stream_id"); RequiredString(data, "origin");
            return data;
        }

        private static IEnumerable<string> Latest(string root, string name) => Directory.Exists(root)
            ? Directory.GetDirectories(root).Select(d => Path.Combine(d, name)).Where(File.Exists)
                .OrderByDescending(p => Path.GetFileName(Path.GetDirectoryName(p)), StringComparer.Ordinal)
            : Enumerable.Empty<string>();
        private static string NewDirectory(string root, string kind) { Directory.CreateDirectory(root); var path = Path.Combine(root,
            DateTime.UtcNow.ToString("yyyyMMdd_HHmmss_fff") + "_" + kind + "_" + Guid.NewGuid().ToString("N").Substring(0, 8)); Directory.CreateDirectory(path); return path; }
        private static void AtomicWrite(string path, string text) { var temp = path + ".tmp"; File.WriteAllText(temp, text); File.Move(temp, path); }
        private static bool ValidMount(TrackerMarkerMountRecord value) => value != null && !string.IsNullOrWhiteSpace(value.MountId) &&
            !string.IsNullOrWhiteSpace(value.TrackerSerial) && TrackerMarkerPoseUtility.Finite(value.MarkerFromWorldAnker);
        private static bool Finite(Vector3 value) => !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) && !float.IsNaN(value.z) && !float.IsInfinity(value.z);
        private static string RequiredString(JObject data, string name) { var value = (string)data[name]; if (string.IsNullOrWhiteSpace(value)) throw new FormatException("Missing " + name); return value; }
        private static float RequiredFiniteFloat(JObject data, string name) { var value = (float?)data[name]; if (!value.HasValue || float.IsNaN(value.Value) || float.IsInfinity(value.Value)) throw new FormatException("Invalid " + name); return value.Value; }
        private static double RequiredFiniteDouble(JObject data, string name) { var value = (double?)data[name]; if (!value.HasValue || double.IsNaN(value.Value) || double.IsInfinity(value.Value)) throw new FormatException("Invalid " + name); return value.Value; }
        private static bool Expected(Exception error) => error is IOException || error is UnauthorizedAccessException || error is JsonException || error is FormatException || error is InvalidCastException || error is ArgumentException || error is OverflowException;
    }
}
