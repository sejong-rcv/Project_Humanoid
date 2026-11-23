using System;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.MarkerBoardCalibration;
using PassthroughCameraSamples.UMIMarkerCalibration;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    public static class UmiCalibrationTrimBaseLoader
    {
        public const string ResourcePath = "UMICalibrationTrim/umi_calibration_trim_base";
        public const string LegacyResourcePath = "Calibrations/joint_umi_calibration_clean_11-38_44-47_standard_ee_axes";

        public static bool TryLoad(TextAsset asset, out UmiMarkerCalibrationRecord right,
            out UmiMarkerCalibrationRecord left, out string status)
        {
            right = null;
            left = null;
            status = "UMI UMI Calibration Trim: packaged JSON missing";
            if (asset == null) return false;
            try
            {
                var root = JObject.Parse(asset.text);
                if ((int?)root["schema_version"] != 3 ||
                    (string)root["mode"] != "joint_right_left_umi_with_pelvis" ||
                    !(root["hands"] is JObject hands))
                    throw new FormatException("unsupported joint UMI calibration contract");
                right = ReadHand(hands, UmiMarkerCalibrationStore.RightRole, "end_effector_right");
                left = ReadHand(hands, UmiMarkerCalibrationStore.LeftRole, "end_effector_left");
                status = "UMI Calibration Trim: packaged base LOADED";
                return true;
            }
            catch (Exception error) when (error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                status = "UMI UMI Calibration Trim: INVALID JSON (" + error.Message + ")";
                right = null;
                left = null;
                return false;
            }
        }

        private static UmiMarkerCalibrationRecord ReadHand(JObject hands, string role, string eeLink)
        {
            if (!(hands[role] is JObject hand) || string.IsNullOrWhiteSpace((string)hand["tracker_serial"]) ||
                (string)hand["end_effector_link"] != eeLink ||
                !(hand["T_UMITracker_EndEffector"]?["matrix"] is JArray matrix) || matrix.Count != 4)
                throw new FormatException("missing " + role + " transform");
            var source = new float[3, 3];
            var translation = new float[3];
            for (var row = 0; row < 3; row++)
            {
                if (!(matrix[row] is JArray values) || values.Count != 4)
                    throw new FormatException("invalid " + role + " matrix");
                for (var column = 0; column < 3; column++) source[row, column] = Finite(values[column]);
                translation[row] = Finite(values[3]);
            }
            if (!(matrix[3] is JArray last) || last.Count != 4 ||
                Mathf.Abs(Finite(last[0])) > 1e-5f || Mathf.Abs(Finite(last[1])) > 1e-5f ||
                Mathf.Abs(Finite(last[2])) > 1e-5f || Mathf.Abs(Finite(last[3]) - 1f) > 1e-5f)
                throw new FormatException("invalid " + role + " homogeneous row");

            var x = ConvertEeAxis(source, Vector3.right);
            var y = ConvertEeAxis(source, Vector3.up);
            var z = ConvertEeAxis(source, Vector3.forward);
            if (Mathf.Abs(Vector3.Dot(x, y)) > 0.01f || Mathf.Abs(Vector3.Dot(y, z)) > 0.01f ||
                Mathf.Abs(Vector3.Dot(z, x)) > 0.01f || Vector3.Dot(Vector3.Cross(x, y), z) < 0.99f)
                throw new FormatException("non-rigid " + role + " rotation");
            var trackerFromEe = new Pose(
                new Vector3(translation[0], translation[1], -translation[2]),
                Quaternion.LookRotation(z.normalized, y.normalized));
            return new UmiMarkerCalibrationRecord
            {
                TrackerRole = role,
                TrackerSerial = (string)hand["tracker_serial"],
                MarkerFromTracker = HmdViveHandEyeSolver.Inverse(trackerFromEe),
                TrackerFromMarker = trackerFromEe
            };
        }

        private static Vector3 ConvertEeAxis(float[,] rotation, Vector3 unityEeAxis)
        {
            var urdf = new Vector3(unityEeAxis.z, -unityEeAxis.x, unityEeAxis.y);
            var tracker = new Vector3(
                rotation[0, 0] * urdf.x + rotation[0, 1] * urdf.y + rotation[0, 2] * urdf.z,
                rotation[1, 0] * urdf.x + rotation[1, 1] * urdf.y + rotation[1, 2] * urdf.z,
                rotation[2, 0] * urdf.x + rotation[2, 1] * urdf.y + rotation[2, 2] * urdf.z);
            return new Vector3(tracker.x, tracker.y, -tracker.z);
        }

        private static float Finite(JToken token)
        {
            if (token == null || (token.Type != JTokenType.Float && token.Type != JTokenType.Integer))
                throw new FormatException("matrix contains a non-number");
            var value = (float)token;
            if (float.IsNaN(value) || float.IsInfinity(value)) throw new FormatException("matrix is not finite");
            return value;
        }
    }

    public static class DataCollectionRobotPlacementOverlay
    {
        public const string ResourcePath = "DataCollection/data_collection_robot_placement_overlay";

        public static bool TryLoad(TextAsset asset, out Pose originalBaseFromAdjustedBase, out string status)
        {
            originalBaseFromAdjustedBase = default;
            status = "robot placement: recovery overlay missing";
            if (asset == null) return false;
            try
            {
                var data = JObject.Parse(asset.text);
                if ((int?)data["schema_version"] != 1 ||
                    (string)data["record_kind"] != "robot_base_placement_adjustment" ||
                    (string)data["transform_convention"] != MarkerBoardCalibrationPoseUtility.TransformConvention)
                    throw new FormatException("unsupported recovery overlay contract");
                originalBaseFromAdjustedBase = MarkerBoardCalibrationPoseUtility.Read(
                    data["T_RobotBaseOriginal_RobotBaseAdjusted"]);
                if (!MarkerBoardCalibrationPoseUtility.Finite(originalBaseFromAdjustedBase))
                    throw new FormatException("invalid recovery overlay pose");
                status = "robot placement: recovered rcv_worker trim";
                return true;
            }
            catch (Exception error) when (error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                status = "robot placement: INVALID recovery overlay";
                return false;
            }
        }
    }

    public static class DataCollectionRobotPlacementStore
    {
        public const string FileName = "data_collection_robot_placement.json";

        public static bool TryLoad(string root, out Pose markerFromPelvis, out string status, string filePath = null)
            => TryLoad(root, out markerFromPelvis, out _, out status, filePath);

        public static bool TryLoad(string root, out Pose markerFromPelvis, out float pelvisHeightTrimMeters,
            out string status, string filePath = null)
        {
            markerFromPelvis = default;
            pelvisHeightTrimMeters = 0f;
            status = "robot placement: default marker offset";
            try
            {
                var path = System.Linq.Enumerable.FirstOrDefault(SceneArtifactSelection.Candidates(root, FileName, false, filePath));
                if (path == null) return false;
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != 1 ||
                    ((string)data["record_kind"] != "data_collection_robot_placement" &&
                     (string)data["record_kind"] != "hmd_igris_marker_pelvis") ||
                    (string)data["transform_convention"] != MarkerBoardCalibrationPoseUtility.TransformConvention)
                    throw new FormatException("unsupported placement contract");
                markerFromPelvis = MarkerBoardCalibrationPoseUtility.Read(data["T_Marker_Pelvis"]);
                if (!MarkerBoardCalibrationPoseUtility.Finite(markerFromPelvis)) throw new FormatException("invalid pose");
                var trim = data["pelvis_height_trim_meters"];
                if (trim != null && trim.Type != JTokenType.Float && trim.Type != JTokenType.Integer)
                    throw new FormatException("invalid height trim");
                var heightTrim = (float?)trim ?? 0f;
                if (float.IsNaN(heightTrim) || float.IsInfinity(heightTrim))
                    throw new FormatException("invalid height trim");
                pelvisHeightTrimMeters = heightTrim;
                status = "robot placement: saved marker offset LOADED";
                return true;
            }
            catch (Exception error) when (error is IOException || error is UnauthorizedAccessException ||
                                          error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                status = "robot placement: INVALID saved offset";
                return false;
            }
        }

        public static void Save(string root, Pose markerFromPelvis, float pelvisHeightTrimMeters = 0f)
        {
            if (!MarkerBoardCalibrationPoseUtility.Finite(markerFromPelvis))
                throw new ArgumentException("Placement pose must be finite", nameof(markerFromPelvis));
            if (float.IsNaN(pelvisHeightTrimMeters) || float.IsInfinity(pelvisHeightTrimMeters))
                throw new ArgumentException("Height trim must be finite", nameof(pelvisHeightTrimMeters));
            Directory.CreateDirectory(root);
            var data = new JObject
            {
                ["schema_version"] = 1,
                ["record_kind"] = "data_collection_robot_placement",
                ["created_utc"] = DateTime.UtcNow.ToString("O"),
                ["transform_convention"] = MarkerBoardCalibrationPoseUtility.TransformConvention,
                ["T_Marker_Pelvis"] = MarkerBoardCalibrationPoseUtility.Write(markerFromPelvis),
                ["pelvis_height_trim_meters"] = pelvisHeightTrimMeters
            };
            SceneArtifactSelection.SaveLatest(root, FileName, data.ToString());
        }

        public static void Delete(string root)
        {
            SceneArtifactSelection.ResetToDefault(root, FileName);
        }
    }
}
