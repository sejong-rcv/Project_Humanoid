using System;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration2;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibration1Trim
{
    public sealed class UmiCalibration1TransformTrim
    {
        public Vector3 TranslationMeters;
        public Vector3 RotationDegrees;
    }

    public sealed class UmiCalibration1TrimSet
    {
        public UmiCalibration1TransformTrim Right = new UmiCalibration1TransformTrim();
        public UmiCalibration1TransformTrim Left = new UmiCalibration1TransformTrim();

        public UmiCalibration1TransformTrim ForRole(string role)
        {
            if (role == UmiTrackerMarkerCalibrationStore.RightRole) return Right;
            if (role == UmiTrackerMarkerCalibrationStore.LeftRole) return Left;
            throw new ArgumentException("Unsupported UMI role", nameof(role));
        }
    }

    public static class UmiCalibration1TrimStore
    {
        public const string DirectoryName = "UMICalibration1Trim";
        public const string FileName = "umi_calibration1_trim.json";
        private const int SchemaVersion = 1;

        public static bool TryLoad(string root, out UmiCalibration1TrimSet trims, out string status)
        {
            trims = new UmiCalibration1TrimSet();
            status = "Calibration1 trim: NOT SAVED";
            var path = Path.Combine(root, FileName);
            if (!File.Exists(path)) return false;
            try
            {
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    (string)data["record_kind"] != "umi_calibration1_pose_trim" ||
                    (string)data["base_resource"] != UmiCalibration1Loader.ResourcePath)
                    throw new FormatException("Unsupported Calibration1 trim contract");
                trims.Right = Read(data, UmiTrackerMarkerCalibrationStore.RightRole);
                trims.Left = Read(data, UmiTrackerMarkerCalibrationStore.LeftRole);
                status = "Calibration1 trim: LOADED";
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                trims = new UmiCalibration1TrimSet();
                status = "Calibration1 trim: INVALID JSON";
                return false;
            }
        }

        public static string Save(string root, UmiCalibration1TrimSet trims)
        {
            if (trims == null || !Valid(trims.Right) || !Valid(trims.Left))
                throw new ArgumentException("Calibration1 trim must be finite and within limits", nameof(trims));
            Directory.CreateDirectory(root);
            var data = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "umi_calibration1_pose_trim",
                ["base_resource"] = UmiCalibration1Loader.ResourcePath,
                [UmiTrackerMarkerCalibrationStore.RightRole] = Write(trims.Right),
                [UmiTrackerMarkerCalibrationStore.LeftRole] = Write(trims.Left)
            };
            var path = Path.Combine(root, FileName);
            File.WriteAllText(path, data.ToString());
            return path;
        }

        public static UmiTrackerMarkerCalibrationRecord Apply(UmiTrackerMarkerCalibrationRecord source,
            UmiCalibration1TransformTrim trim)
        {
            if (source == null || trim == null || !Valid(trim) ||
                !TrackerMarkerPoseUtility.Finite(source.TrackerFromMarker))
                throw new ArgumentException("Cannot apply an invalid Calibration1 trim");
            var trackerFromEe = new Pose(
                source.TrackerFromMarker.position + trim.TranslationMeters,
                Quaternion.Euler(trim.RotationDegrees) * source.TrackerFromMarker.rotation);
            return new UmiTrackerMarkerCalibrationRecord
            {
                FilePath = source.FilePath,
                TrackerRole = source.TrackerRole,
                TrackerSerial = source.TrackerSerial,
                StreamId = source.StreamId,
                Origin = source.Origin,
                TrackerFromMarker = trackerFromEe,
                MarkerFromTracker = HmdViveHandEyeSolver.Inverse(trackerFromEe),
                Result = source.Result,
                SampleCount = source.SampleCount
            };
        }

        private static JObject Write(UmiCalibration1TransformTrim trim) => new JObject
        {
            ["translation_trim_m_xyz"] = new JArray(
                trim.TranslationMeters.x, trim.TranslationMeters.y, trim.TranslationMeters.z),
            ["rotation_trim_deg_xyz"] = new JArray(
                trim.RotationDegrees.x, trim.RotationDegrees.y, trim.RotationDegrees.z)
        };

        private static UmiCalibration1TransformTrim Read(JObject root, string role)
        {
            if (!(root[role] is JObject value)) throw new FormatException("Missing " + role);
            var trim = new UmiCalibration1TransformTrim
            {
                TranslationMeters = ReadVector(value, "translation_trim_m_xyz"),
                RotationDegrees = ReadVector(value, "rotation_trim_deg_xyz")
            };
            if (!Valid(trim)) throw new FormatException("Invalid " + role + " trim");
            return trim;
        }

        private static Vector3 ReadVector(JObject root, string name)
        {
            if (!(root[name] is JArray values) || values.Count != 3)
                throw new FormatException("Invalid " + name);
            return new Vector3(Finite(values[0]), Finite(values[1]), Finite(values[2]));
        }

        private static float Finite(JToken token)
        {
            if (token == null || (token.Type != JTokenType.Float && token.Type != JTokenType.Integer))
                throw new FormatException("Trim contains a non-number");
            var value = (float)token;
            if (float.IsNaN(value) || float.IsInfinity(value)) throw new FormatException("Trim is not finite");
            return value;
        }

        private static bool Valid(UmiCalibration1TransformTrim trim) => trim != null &&
            Finite(trim.TranslationMeters) && Finite(trim.RotationDegrees) &&
            Mathf.Abs(trim.TranslationMeters.x) <= 0.25f && Mathf.Abs(trim.TranslationMeters.y) <= 0.25f &&
            Mathf.Abs(trim.TranslationMeters.z) <= 0.25f && Mathf.Abs(trim.RotationDegrees.x) <= 45f &&
            Mathf.Abs(trim.RotationDegrees.y) <= 45f && Mathf.Abs(trim.RotationDegrees.z) <= 45f;

        private static bool Finite(Vector3 value) =>
            !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) &&
            !float.IsNaN(value.z) && !float.IsInfinity(value.z);
    }
}
