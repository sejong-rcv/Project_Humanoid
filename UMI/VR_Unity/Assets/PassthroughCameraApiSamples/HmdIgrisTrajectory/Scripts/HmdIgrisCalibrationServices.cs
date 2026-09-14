using System;
using System.IO;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using PassthroughCameraSamples.TrackerMarkerCalibration;
using PassthroughCameraSamples.UMICalibration2;
using UnityEngine;

namespace PassthroughCameraSamples.HmdIgrisTrajectory
{
    public static class UmiCalibration1Loader
    {
        public const string ResourcePath = "Calibrations/joint_umi_calibration_clean_11-38_44-47_standard_ee_axes";

        public static bool TryLoad(TextAsset asset, out UmiTrackerMarkerCalibrationRecord right,
            out UmiTrackerMarkerCalibrationRecord left, out string status)
        {
            right = null;
            left = null;
            status = "UMI calibration1: packaged JSON missing";
            if (asset == null) return false;
            try
            {
                var root = JObject.Parse(asset.text);
                if ((int?)root["schema_version"] != 3 ||
                    (string)root["mode"] != "joint_right_left_umi_with_pelvis" ||
                    !(root["hands"] is JObject hands))
                    throw new FormatException("unsupported joint UMI calibration contract");
                right = ReadHand(hands, UmiTrackerMarkerCalibrationStore.RightRole, "end_effector_right");
                left = ReadHand(hands, UmiTrackerMarkerCalibrationStore.LeftRole, "end_effector_left");
                status = "UMI source: umicalibration1 LOADED";
                return true;
            }
            catch (Exception error) when (error is JsonException || error is FormatException ||
                                          error is InvalidCastException || error is ArgumentException ||
                                          error is OverflowException)
            {
                status = "UMI calibration1: INVALID JSON (" + error.Message + ")";
                right = null;
                left = null;
                return false;
            }
        }

        private static UmiTrackerMarkerCalibrationRecord ReadHand(JObject hands, string role, string eeLink)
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
            return new UmiTrackerMarkerCalibrationRecord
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

    public static class HmdIgrisRobotPlacementStore
    {
        private const string FileName = "marker_robot_placement.json";

        public static bool TryLoad(string root, out Pose markerFromPelvis, out string status)
        {
            markerFromPelvis = default;
            var path = Path.Combine(root, FileName);
            status = "robot placement: default marker offset";
            if (!File.Exists(path)) return false;
            try
            {
                var data = JObject.Parse(File.ReadAllText(path));
                if ((int?)data["schema_version"] != 1 || (string)data["record_kind"] != "hmd_igris_marker_pelvis" ||
                    (string)data["transform_convention"] != TrackerMarkerPoseUtility.TransformConvention)
                    throw new FormatException("unsupported placement contract");
                markerFromPelvis = TrackerMarkerPoseUtility.Read(data["T_Marker_Pelvis"]);
                if (!TrackerMarkerPoseUtility.Finite(markerFromPelvis)) throw new FormatException("invalid pose");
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

        public static void Save(string root, Pose markerFromPelvis)
        {
            if (!TrackerMarkerPoseUtility.Finite(markerFromPelvis))
                throw new ArgumentException("Placement pose must be finite", nameof(markerFromPelvis));
            Directory.CreateDirectory(root);
            var data = new JObject
            {
                ["schema_version"] = 1,
                ["record_kind"] = "hmd_igris_marker_pelvis",
                ["transform_convention"] = TrackerMarkerPoseUtility.TransformConvention,
                ["T_Marker_Pelvis"] = TrackerMarkerPoseUtility.Write(markerFromPelvis)
            };
            File.WriteAllText(Path.Combine(root, FileName), data.ToString());
        }

        public static void Delete(string root)
        {
            var path = Path.Combine(root, FileName);
            if (File.Exists(path)) File.Delete(path);
        }
    }
}
