using System;
using System.IO;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.UMICalibrationTrim
{
    public sealed class UmiCalibrationTrimTransform
    {
        public Vector3 TranslationMeters;
        public Vector3 RotationDegrees;
    }

    public sealed class UmiCalibrationTrimSet
    {
        public UmiCalibrationTrimTransform Right = new UmiCalibrationTrimTransform();
        public UmiCalibrationTrimTransform Left = new UmiCalibrationTrimTransform();

        public UmiCalibrationTrimTransform ForRole(string role)
        {
            if (role == UmiMarkerCalibrationStore.RightRole) return Right;
            if (role == UmiMarkerCalibrationStore.LeftRole) return Left;
            throw new ArgumentException("Unsupported UMI role", nameof(role));
        }
    }

    public static class UmiCalibrationTrimStore
    {
        public const string DirectoryName = "UMICalibrationTrim";
        public const string FileName = "umi_calibration_trim.json";
        private const int SchemaVersion = 1;

        public static bool TryLoad(string root, out UmiCalibrationTrimSet trims, out string status, string filePath = null)
        {
            trims = new UmiCalibrationTrimSet();
            status = "UMI Calibration Trim: NOT SAVED";
            try
            {
                var path = SceneArtifactSelection.Candidates(root, FileName, false, filePath).FirstOrDefault();
                if (path == null)
                {
                    if (SceneArtifactSelection.Read(root, FileName) == SceneArtifactSelection.Default)
                        status = "UMI Calibration Trim: DEFAULT (zero trim)";
                    return false;
                }
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != SchemaVersion ||
                    ((string)data["record_kind"] != "umi_calibration_trim" &&
                     (string)data["record_kind"] != "umi_calibration1_pose_trim") ||
                    ((string)data["base_resource"] != UmiCalibrationTrimBaseLoader.ResourcePath &&
                     (string)data["base_resource"] != UmiCalibrationTrimBaseLoader.LegacyResourcePath))
                    throw new FormatException("Unsupported UMI Calibration Trim contract");
                trims.Right = Read(data, UmiMarkerCalibrationStore.RightRole);
                trims.Left = Read(data, UmiMarkerCalibrationStore.LeftRole);
                status = "UMI Calibration Trim: LOADED";
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                trims = new UmiCalibrationTrimSet();
                status = "UMI Calibration Trim: INVALID JSON";
                return false;
            }
        }

        public static string Save(string root, UmiCalibrationTrimSet trims)
        {
            if (trims == null || !Valid(trims.Right) || !Valid(trims.Left))
                throw new ArgumentException("UMI Calibration Trim must be finite and within limits", nameof(trims));
            Directory.CreateDirectory(root);
            var data = new JObject
            {
                ["schema_version"] = SchemaVersion,
                ["record_kind"] = "umi_calibration_trim",
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["base_resource"] = UmiCalibrationTrimBaseLoader.ResourcePath,
                [UmiMarkerCalibrationStore.RightRole] = Write(trims.Right),
                [UmiMarkerCalibrationStore.LeftRole] = Write(trims.Left)
            };
            return SceneArtifactSelection.SaveLatest(root, FileName, data.ToString());
        }

        public static UmiMarkerCalibrationRecord Apply(UmiMarkerCalibrationRecord source,
            UmiCalibrationTrimTransform trim)
        {
            if (source == null || trim == null || !Valid(trim) ||
                !MarkerBoardCalibrationPoseUtility.Finite(source.TrackerFromMarker))
                throw new ArgumentException("Cannot apply an invalid UMI Calibration Trim");
            var trackerFromEe = new Pose(
                source.TrackerFromMarker.position + trim.TranslationMeters,
                Quaternion.Euler(trim.RotationDegrees) * source.TrackerFromMarker.rotation);
            return new UmiMarkerCalibrationRecord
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

        private static JObject Write(UmiCalibrationTrimTransform trim) => new JObject
        {
            ["translation_trim_m_xyz"] = new JArray(
                trim.TranslationMeters.x, trim.TranslationMeters.y, trim.TranslationMeters.z),
            ["rotation_trim_deg_xyz"] = new JArray(
                trim.RotationDegrees.x, trim.RotationDegrees.y, trim.RotationDegrees.z)
        };

        private static UmiCalibrationTrimTransform Read(JObject root, string role)
        {
            if (!(root[role] is JObject value)) throw new FormatException("Missing " + role);
            var trim = new UmiCalibrationTrimTransform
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

        private static bool Valid(UmiCalibrationTrimTransform trim) => trim != null &&
            Finite(trim.TranslationMeters) && Finite(trim.RotationDegrees) &&
            Mathf.Abs(trim.RotationDegrees.x) <= 180f &&
            Mathf.Abs(trim.RotationDegrees.y) <= 180f && Mathf.Abs(trim.RotationDegrees.z) <= 180f;

        private static bool Finite(Vector3 value) =>
            !float.IsNaN(value.x) && !float.IsInfinity(value.x) &&
            !float.IsNaN(value.y) && !float.IsInfinity(value.y) &&
            !float.IsNaN(value.z) && !float.IsInfinity(value.z);
    }
}
