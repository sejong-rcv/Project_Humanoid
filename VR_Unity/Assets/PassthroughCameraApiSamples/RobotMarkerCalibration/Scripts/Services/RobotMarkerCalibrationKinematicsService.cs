// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using System.Xml;
using UnityEngine;
using UnityEngine.Networking;

namespace PassthroughCameraSamples.RobotMarkerCalibration
{
    internal sealed class RobotMarkerCalibrationKinematicsService
    {
        private readonly string m_persistentDataPath;
        private readonly string m_streamingAssetsPath;
        private readonly RobotProfile m_profile;

        public RobotMarkerCalibrationKinematicsResult Result { get; private set; }

        public RobotMarkerCalibrationKinematicsService(
            string persistentDataPath,
            string streamingAssetsPath,
            RobotProfile profile)
        {
            m_persistentDataPath = persistentDataPath;
            m_streamingAssetsPath = streamingAssetsPath;
            m_profile = profile ?? RobotProfile.Default();
            Result = new RobotMarkerCalibrationKinematicsResult(
                false,
                new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity),
                new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity),
                Path.Combine(m_persistentDataPath, m_profile.robot_base_to_right_ee_relative_path),
                string.Empty,
                string.Empty);
        }

        public IEnumerator ComputeAndWriteRobotBaseToRightEe()
        {
            // The profile-specific output remains T_RobotBase_RightEE.json.
            var outputPath = Path.Combine(m_persistentDataPath, m_profile.robot_base_to_right_ee_relative_path);

            string qposText = null;
            var qposPath = CombineStreamingPath(m_streamingAssetsPath, m_profile.qpos_streaming_relative_path);
            yield return LoadStreamingText(qposPath, text => qposText = text);

            string urdfText = null;
            var urdfPath = CombineStreamingPath(m_streamingAssetsPath, m_profile.urdf_streaming_relative_path);
            yield return LoadStreamingText(urdfPath, text => urdfText = text);

            var qpos = ParseQpos(qposText);
            if (!TryComputeUrdfFkUnity(
                    urdfText,
                    qpos,
                    m_profile.robot_base_transform_name,
                    m_profile.robot_marker_transform_name,
                    out var robotBaseToRightEe))
            {
                Debug.LogWarning(
                    $"Failed to compute RobotBase_to_RightEE from qpos+URDF. " +
                    $"qpos={qposPath}, urdf={urdfPath}");
                yield break;
            }

            var metadata = PoseFileMetadata.From(
                robotBaseToRightEe,
                m_profile.robot_base_transform_name,
                m_profile.robot_marker_transform_name,
                m_profile.urdf_streaming_relative_path,
                m_profile.qpos_streaming_relative_path);
            var robotBaseToDetectedMarker = RobotMarkerCalibrationPose.Compose(
                robotBaseToRightEe,
                RightTcpToDetectedMarkerPose());
            var source =
                $"computed_qpos_urdf + {m_profile.robot_marker_transform_name}_to_detected_marker from robot profile {m_profile.robot_id}";
            string jsonSaveStatus;
            try
            {
                var directory = Path.GetDirectoryName(outputPath);
                if (!string.IsNullOrEmpty(directory))
                {
                    Directory.CreateDirectory(directory);
                }

                File.WriteAllText(outputPath, JsonUtility.ToJson(metadata, true));
                jsonSaveStatus = RecordJsonSaveComplete(outputPath);
            }
            catch (Exception exception)
            {
                jsonSaveStatus =
                    $"json save failed: {exception.GetType().Name}: {exception.Message}";
                Result = new RobotMarkerCalibrationKinematicsResult(
                    false,
                    robotBaseToRightEe,
                    robotBaseToDetectedMarker,
                    outputPath,
                    source,
                    jsonSaveStatus);
                Debug.LogError(
                    $"RobotMarkerCalibration could not write {outputPath}. " +
                    $"{exception.GetType().Name}: {exception.Message}");
                yield break;
            }

            Result = new RobotMarkerCalibrationKinematicsResult(
                true,
                robotBaseToRightEe,
                robotBaseToDetectedMarker,
                outputPath,
                source,
                jsonSaveStatus);
            Debug.Log(
                $"Computed RobotBase_to_RightEE from qpos+URDF and wrote {outputPath}. " +
                $"Applied {m_profile.robot_marker_transform_name}_to_detected_marker from profile for preview only.");
        }

        public RobotMarkerCalibrationPose ComputeTableMarkerToRobotMarker(
            RobotMarkerCalibrationPose vrRobotMarker,
            RobotMarkerCalibrationPose vrTableMarker)
        {
            return RobotMarkerCalibrationPose.Compose(
                RobotMarkerCalibrationPose.Inverse(vrTableMarker),
                vrRobotMarker);
        }

        public RobotMarkerCalibrationPose ComputeVrRobotBase(RobotMarkerCalibrationPose vrRobotMarker)
        {
            return RobotMarkerCalibrationPose.Compose(
                vrRobotMarker,
                RobotMarkerCalibrationPose.Inverse(Result.robotBaseToDetectedMarker));
        }

        public RobotMarkerCalibrationAxisDiagnostic ComputeAxisDiagnostic(
            RobotMarkerCalibrationPose detectedVrRobotMarker,
            RobotMarkerCalibrationPose vrTableMarker,
            RobotMarkerCalibrationPose tableMarkerToRobotMarker)
        {
            var inferredVrRobotMarker = RobotMarkerCalibrationPose.Compose(
                vrTableMarker,
                tableMarkerToRobotMarker);
            var markerDelta = RobotMarkerCalibrationPose.Compose(
                RobotMarkerCalibrationPose.Inverse(inferredVrRobotMarker),
                detectedVrRobotMarker);
            var positionErrorMeters = markerDelta.position.magnitude;
            var angleErrorDegrees = Quaternion.Angle(Quaternion.identity, markerDelta.rotation);
            return new RobotMarkerCalibrationAxisDiagnostic(
                detectedVrRobotMarker,
                inferredVrRobotMarker,
                positionErrorMeters,
                angleErrorDegrees,
                $"axis diag d={positionErrorMeters * 1000f:F1}mm a={angleErrorDegrees:F1}deg");
        }

        private RobotMarkerCalibrationPose RightTcpToDetectedMarkerPose()
        {
            return new RobotMarkerCalibrationPose(
                m_profile.right_tcp_to_detected_marker_position_meters,
                m_profile.RightTcpToDetectedMarkerRotation());
        }

        private IEnumerator LoadStreamingText(string path, Action<string> onLoaded)
        {
            string text = null;
            if (IsWebPath(path))
            {
                using (var request = UnityWebRequest.Get(path))
                {
                    yield return request.SendWebRequest();
                    if (request.result == UnityWebRequest.Result.Success)
                    {
                        text = request.downloadHandler.text;
                    }
                    else
                    {
                        Debug.LogWarning($"Failed to read {path}: {request.error}");
                    }
                }
            }
            else if (File.Exists(path))
            {
                text = File.ReadAllText(path);
            }

            onLoaded(text);
        }

        private Dictionary<string, float> ParseQpos(string json)
        {
            var qpos = new Dictionary<string, float>();
            if (string.IsNullOrEmpty(json))
            {
                Debug.LogWarning("RobotMarkerCalibration qpos file missing.");
                return qpos;
            }

            var qposMatch = Regex.Match(json, "\"qpos\"\\s*:\\s*\\{(?<body>.*?)\\}", RegexOptions.Singleline);
            if (!qposMatch.Success)
            {
                Debug.LogWarning("RobotMarkerCalibration qpos object missing.");
                return qpos;
            }

            foreach (Match match in Regex.Matches(
                         qposMatch.Groups["body"].Value,
                         "\"(?<name>[^\"]+)\"\\s*:\\s*(?<value>[-+0-9.eE]+)"))
            {
                if (float.TryParse(match.Groups["value"].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out var value))
                {
                    qpos[match.Groups["name"].Value] = value;
                }
            }

            Debug.Log($"RobotMarkerCalibration loaded qpos joints: {qpos.Count}");
            return qpos;
        }

        private static bool TryComputeUrdfFkUnity(
            string urdfText,
            Dictionary<string, float> qpos,
            string baseLinkName,
            string targetLinkName,
            out RobotMarkerCalibrationPose baseToTarget)
        {
            baseToTarget = new RobotMarkerCalibrationPose(Vector3.zero, Quaternion.identity);
            if (string.IsNullOrEmpty(urdfText) ||
                string.IsNullOrWhiteSpace(baseLinkName) ||
                string.IsNullOrWhiteSpace(targetLinkName))
            {
                return false;
            }

            var joints = ParseUrdfJoints(urdfText);
            var linkPoses = new Dictionary<string, UrdfTransform>
            {
                [baseLinkName] = UrdfTransform.Identity
            };

            var progressed = true;
            while (progressed && !linkPoses.ContainsKey(targetLinkName))
            {
                progressed = false;
                foreach (var joint in joints)
                {
                    if (!linkPoses.TryGetValue(joint.parentLink, out var parentPose) ||
                        linkPoses.ContainsKey(joint.childLink))
                    {
                        continue;
                    }

                    var jointPose = ComposeUrdf(joint.origin, JointMotionTransform(joint, qpos));
                    linkPoses[joint.childLink] = ComposeUrdf(parentPose, jointPose);
                    progressed = true;
                }
            }

            if (!linkPoses.TryGetValue(targetLinkName, out var rosBaseToTarget))
            {
                return false;
            }

            baseToTarget = RosTransformToUnity(rosBaseToTarget);
            return true;
        }

        private static List<UrdfJoint> ParseUrdfJoints(string urdfText)
        {
            var document = new XmlDocument();
            document.LoadXml(urdfText);
            var joints = new List<UrdfJoint>();
            var jointNodes = document.SelectNodes("//joint");
            if (jointNodes == null)
            {
                return joints;
            }

            foreach (XmlNode jointNode in jointNodes)
            {
                var parentNode = jointNode.SelectSingleNode("parent");
                var childNode = jointNode.SelectSingleNode("child");
                if (parentNode?.Attributes?["link"] == null || childNode?.Attributes?["link"] == null)
                {
                    continue;
                }

                var originNode = jointNode.SelectSingleNode("origin");
                var axisNode = jointNode.SelectSingleNode("axis");
                var rosPosition = ParseVector3Attribute(originNode, "xyz", Vector3.zero);
                var rosRpy = ParseVector3Attribute(originNode, "rpy", Vector3.zero);
                var rosAxis = ParseVector3Attribute(axisNode, "xyz", Vector3.forward);

                joints.Add(new UrdfJoint
                {
                    name = jointNode.Attributes?["name"]?.Value ?? "",
                    type = jointNode.Attributes?["type"]?.Value ?? "fixed",
                    parentLink = parentNode.Attributes["link"].Value,
                    childLink = childNode.Attributes["link"].Value,
                    origin = new UrdfTransform(rosPosition, Matrix3x3FromRosRpy(rosRpy.x, rosRpy.y, rosRpy.z)),
                    axis = rosAxis.normalized
                });
            }

            return joints;
        }

        private static UrdfTransform JointMotionTransform(UrdfJoint joint, Dictionary<string, float> qpos)
        {
            qpos ??= new Dictionary<string, float>();
            qpos.TryGetValue(joint.name, out var value);
            if (joint.type == "revolute" || joint.type == "continuous")
            {
                return new UrdfTransform(Vector3.zero, Matrix3x3FromAxisAngle(joint.axis, value));
            }

            if (joint.type == "prismatic")
            {
                return new UrdfTransform(joint.axis * value, Identity3x3());
            }

            return UrdfTransform.Identity;
        }

        private static Vector3 ParseVector3Attribute(XmlNode node, string attributeName, Vector3 fallback)
        {
            var value = node?.Attributes?[attributeName]?.Value;
            if (string.IsNullOrWhiteSpace(value))
            {
                return fallback;
            }

            var parts = value.Split(new[] { ' ', '\t', '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries);
            if (parts.Length != 3 ||
                !float.TryParse(parts[0], NumberStyles.Float, CultureInfo.InvariantCulture, out var x) ||
                !float.TryParse(parts[1], NumberStyles.Float, CultureInfo.InvariantCulture, out var y) ||
                !float.TryParse(parts[2], NumberStyles.Float, CultureInfo.InvariantCulture, out var z))
            {
                return fallback;
            }

            return new Vector3(x, y, z);
        }

        private static Vector3 RosVectorToUnity(Vector3 ros)
        {
            return new Vector3(-ros.y, ros.z, ros.x);
        }

        private static RobotMarkerCalibrationPose RosTransformToUnity(UrdfTransform rosTransform)
        {
            return new RobotMarkerCalibrationPose(
                RosVectorToUnity(rosTransform.position),
                QuaternionFromMatrix(RosRotationToUnity(rosTransform.rotation)));
        }

        private static UrdfTransform ComposeUrdf(UrdfTransform parent, UrdfTransform child)
        {
            return new UrdfTransform(
                parent.position + Multiply3x3Vector(parent.rotation, child.position),
                Multiply3x3(parent.rotation, child.rotation));
        }

        private static float[,] Matrix3x3FromRosRpy(float roll, float pitch, float yaw)
        {
            var cr = Mathf.Cos(roll);
            var sr = Mathf.Sin(roll);
            var cp = Mathf.Cos(pitch);
            var sp = Mathf.Sin(pitch);
            var cy = Mathf.Cos(yaw);
            var sy = Mathf.Sin(yaw);

            return new[,]
            {
                { cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr },
                { sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr },
                { -sp, cp * sr, cp * cr }
            };
        }

        private static float[,] Matrix3x3FromAxisAngle(Vector3 axis, float angle)
        {
            if (axis.sqrMagnitude < 1e-12f)
            {
                return Identity3x3();
            }

            axis.Normalize();
            var x = axis.x;
            var y = axis.y;
            var z = axis.z;
            var c = Mathf.Cos(angle);
            var s = Mathf.Sin(angle);
            var t = 1f - c;

            return new[,]
            {
                { t * x * x + c, t * x * y - s * z, t * x * z + s * y },
                { t * x * y + s * z, t * y * y + c, t * y * z - s * x },
                { t * x * z - s * y, t * y * z + s * x, t * z * z + c }
            };
        }

        private static float[,] Identity3x3()
        {
            return new[,]
            {
                { 1f, 0f, 0f },
                { 0f, 1f, 0f },
                { 0f, 0f, 1f }
            };
        }

        private static float[,] RosRotationToUnity(float[,] ros)
        {
            var c = new[,]
            {
                { 0f, -1f, 0f },
                { 0f, 0f, 1f },
                { 1f, 0f, 0f }
            };
            return Multiply3x3(Multiply3x3(c, ros), Transpose3x3(c));
        }

        private static float[,] Multiply3x3(float[,] a, float[,] b)
        {
            var result = new float[3, 3];
            for (var row = 0; row < 3; row++)
            {
                for (var col = 0; col < 3; col++)
                {
                    result[row, col] =
                        a[row, 0] * b[0, col] +
                        a[row, 1] * b[1, col] +
                        a[row, 2] * b[2, col];
                }
            }
            return result;
        }

        private static Vector3 Multiply3x3Vector(float[,] matrix, Vector3 vector)
        {
            return new Vector3(
                matrix[0, 0] * vector.x + matrix[0, 1] * vector.y + matrix[0, 2] * vector.z,
                matrix[1, 0] * vector.x + matrix[1, 1] * vector.y + matrix[1, 2] * vector.z,
                matrix[2, 0] * vector.x + matrix[2, 1] * vector.y + matrix[2, 2] * vector.z);
        }

        private static float[,] Transpose3x3(float[,] value)
        {
            return new[,]
            {
                { value[0, 0], value[1, 0], value[2, 0] },
                { value[0, 1], value[1, 1], value[2, 1] },
                { value[0, 2], value[1, 2], value[2, 2] }
            };
        }

        private static Quaternion QuaternionFromMatrix(float[,] matrix)
        {
            var forward = new Vector3(matrix[0, 2], matrix[1, 2], matrix[2, 2]);
            var upwards = new Vector3(matrix[0, 1], matrix[1, 1], matrix[2, 1]);
            return NormalizeQuaternion(Quaternion.LookRotation(forward, upwards));
        }

        private static Quaternion NormalizeQuaternion(Quaternion rotation)
        {
            var length = Mathf.Sqrt(
                rotation.x * rotation.x +
                rotation.y * rotation.y +
                rotation.z * rotation.z +
                rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(
                rotation.x / length,
                rotation.y / length,
                rotation.z / length,
                rotation.w / length);
        }

        private static bool IsWebPath(string path)
        {
            return path.IndexOf("://", StringComparison.Ordinal) >= 0 || path.StartsWith("jar:", StringComparison.Ordinal);
        }

        private static string CombineStreamingPath(string left, string right)
        {
            return $"{left.TrimEnd('/', '\\')}/{right.Replace('\\', '/')}";
        }

        private static string RecordJsonSaveComplete(string path)
        {
            var fileInfo = new FileInfo(path);
            var status =
                $"json saved: {Path.GetFileName(path)} {fileInfo.Length} bytes @ {DateTime.Now:HH:mm:ss}";
            Debug.Log($"RobotMarkerCalibration JSON save complete: {path}, bytes={fileInfo.Length}");
            return status;
        }

        private sealed class UrdfJoint
        {
            public string name;
            public string type;
            public string parentLink;
            public string childLink;
            public UrdfTransform origin;
            public Vector3 axis;
        }

        private readonly struct UrdfTransform
        {
            public static UrdfTransform Identity => new(Vector3.zero, Identity3x3());

            public readonly Vector3 position;
            public readonly float[,] rotation;

            public UrdfTransform(Vector3 position, float[,] rotation)
            {
                this.position = position;
                this.rotation = rotation;
            }
        }

        [Serializable]
        private class PoseFileMetadata
        {
            public string schema;
            public string frame;
            public string robot_base_link;
            public string robot_ee_link;
            public string source;
            public string urdf;
            public string qpos;
            public string unit;
            public string rotation_order;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PoseFileMetadata From(
                RobotMarkerCalibrationPose value,
                string robotBaseLink,
                string robotEeLink,
                string urdfPath,
                string qposPath) => new()
            {
                schema = "pose_value_v1",
                frame = "RobotBase_to_RightEE",
                robot_base_link = robotBaseLink,
                robot_ee_link = robotEeLink,
                source = "computed_at_RobotMarkerCalibration_session_start_from_urdf_fk_and_qpos",
                urdf = urdfPath,
                qpos = qposPath,
                unit = "meter",
                rotation_order = "xyzw",
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };
        }

        [Serializable]
        private struct SerializableVector3
        {
            public float x;
            public float y;
            public float z;

            public static SerializableVector3 From(Vector3 value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z
            };
        }

        [Serializable]
        private struct SerializableQuaternion
        {
            public float x;
            public float y;
            public float z;
            public float w;

            public static SerializableQuaternion From(Quaternion value) => new()
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };
        }
    }

    internal readonly struct RobotMarkerCalibrationKinematicsResult
    {
        public readonly bool succeeded;
        public readonly RobotMarkerCalibrationPose robotBaseToRightEe;
        public readonly RobotMarkerCalibrationPose robotBaseToDetectedMarker;
        public readonly string outputPath;
        public readonly string source;
        public readonly string jsonSaveStatus;

        public RobotMarkerCalibrationKinematicsResult(
            bool succeeded,
            RobotMarkerCalibrationPose robotBaseToRightEe,
            RobotMarkerCalibrationPose robotBaseToDetectedMarker,
            string outputPath,
            string source,
            string jsonSaveStatus)
        {
            this.succeeded = succeeded;
            this.robotBaseToRightEe = robotBaseToRightEe;
            this.robotBaseToDetectedMarker = robotBaseToDetectedMarker;
            this.outputPath = outputPath;
            this.source = source;
            this.jsonSaveStatus = jsonSaveStatus;
        }
    }

    internal readonly struct RobotMarkerCalibrationAxisDiagnostic
    {
        public readonly RobotMarkerCalibrationPose detectedVrRobotMarker;
        public readonly RobotMarkerCalibrationPose inferredVrRobotMarker;
        public readonly float positionErrorMeters;
        public readonly float angleErrorDegrees;
        public readonly string status;

        public RobotMarkerCalibrationAxisDiagnostic(
            RobotMarkerCalibrationPose detectedVrRobotMarker,
            RobotMarkerCalibrationPose inferredVrRobotMarker,
            float positionErrorMeters,
            float angleErrorDegrees,
            string status)
        {
            this.detectedVrRobotMarker = detectedVrRobotMarker;
            this.inferredVrRobotMarker = inferredVrRobotMarker;
            this.positionErrorMeters = positionErrorMeters;
            this.angleErrorDegrees = angleErrorDegrees;
            this.status = status;
        }
    }
}
