using System;
using System.Collections.Generic;
using System.Globalization;
using System.Xml;
using UnityEngine;

namespace PassthroughCameraSamples
{
    internal static class RobotUrdfFkApplier
    {
        internal sealed class Prepared
        {
            private readonly PreparedJoint[] m_joints;
            private readonly HashSet<string> m_jointNames;
            private readonly int m_missingLinks;

            internal Prepared(List<PreparedJoint> joints, int missingLinks)
            {
                m_joints = joints.ToArray();
                m_missingLinks = missingLinks;
                m_jointNames = new HashSet<string>(StringComparer.Ordinal);
                foreach (var entry in m_joints)
                {
                    m_jointNames.Add(entry.joint.name);
                }
            }

            internal bool ContainsJoint(string jointName) => m_jointNames.Contains(jointName);

            internal bool TryApply(
                IReadOnlyDictionary<string, float> qpos,
                bool syncPhysics,
                out int appliedJointCount,
                out string summary)
            {
                appliedJointCount = 0;
                foreach (var entry in m_joints)
                {
                    var localPose = RosTransformToUnity(
                        ComposeUrdf(entry.joint.origin, JointMotionTransform(entry.joint, qpos)));
                    entry.child.SetLocalPositionAndRotation(localPose.position, localPose.rotation);
                    appliedJointCount++;
                }

                if (syncPhysics)
                {
                    Physics.SyncTransforms();
                }

                summary = $"applied={appliedJointCount}/{appliedJointCount + m_missingLinks}, " +
                          $"missingChildLinks={m_missingLinks}";
                return appliedJointCount > 0;
            }
        }

        public static bool TryApplyQposToLinkTransforms(
            Transform robotRoot,
            string urdfText,
            IReadOnlyDictionary<string, float> qpos,
            out int appliedJointCount,
            out string summary)
        {
            if (!TryPrepare(robotRoot, urdfText, out var prepared, out summary))
            {
                appliedJointCount = 0;
                return false;
            }

            return prepared.TryApply(qpos, true, out appliedJointCount, out summary);
        }

        internal static bool TryPrepare(
            Transform robotRoot,
            string urdfText,
            out Prepared prepared,
            out string summary)
        {
            prepared = null;
            if (robotRoot == null)
            {
                summary = "missing robot root";
                return false;
            }

            if (string.IsNullOrWhiteSpace(urdfText))
            {
                summary = "missing URDF text";
                return false;
            }

            var joints = ParseUrdfJoints(urdfText);
            if (joints.Count == 0)
            {
                summary = "URDF has no joints";
                return false;
            }

            var transformsByName = new Dictionary<string, Transform>(StringComparer.Ordinal);
            CollectTransforms(robotRoot, transformsByName);

            var preparedJoints = new List<PreparedJoint>(joints.Count);
            var missingLinks = 0;
            foreach (var joint in joints)
            {
                if (!transformsByName.TryGetValue(joint.childLink, out var child))
                {
                    missingLinks++;
                    continue;
                }

                preparedJoints.Add(new PreparedJoint(joint, child));
            }

            prepared = new Prepared(preparedJoints, missingLinks);
            summary = $"prepared={preparedJoints.Count}/{joints.Count}, missingChildLinks={missingLinks}";
            return preparedJoints.Count > 0;
        }

        private static void CollectTransforms(Transform root, Dictionary<string, Transform> transformsByName)
        {
            if (!transformsByName.ContainsKey(root.name))
            {
                transformsByName.Add(root.name, root);
            }

            for (var i = 0; i < root.childCount; i++)
            {
                CollectTransforms(root.GetChild(i), transformsByName);
            }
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

                joints.Add(new UrdfJoint(
                    jointNode.Attributes?["name"]?.Value ?? "",
                    jointNode.Attributes?["type"]?.Value ?? "fixed",
                    parentNode.Attributes["link"].Value,
                    childNode.Attributes["link"].Value,
                    new UrdfTransform(rosPosition, Matrix3x3FromRosRpy(rosRpy.x, rosRpy.y, rosRpy.z)),
                    rosAxis.normalized));
            }

            return joints;
        }

        private static UrdfTransform JointMotionTransform(UrdfJoint joint, IReadOnlyDictionary<string, float> qpos)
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

        private static PoseValue RosTransformToUnity(UrdfTransform rosTransform)
        {
            return new PoseValue(
                RosVectorToUnity(rosTransform.position),
                QuaternionFromMatrix(RosRotationToUnity(rosTransform.rotation)));
        }

        private static Vector3 RosVectorToUnity(Vector3 ros)
        {
            return new Vector3(-ros.y, ros.z, ros.x);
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
            var length = Mathf.Sqrt(rotation.x * rotation.x + rotation.y * rotation.y + rotation.z * rotation.z + rotation.w * rotation.w);
            if (length < 1e-6f)
            {
                return Quaternion.identity;
            }

            return new Quaternion(rotation.x / length, rotation.y / length, rotation.z / length, rotation.w / length);
        }

        internal readonly struct UrdfJoint
        {
            public readonly string name;
            public readonly string type;
            public readonly string parentLink;
            public readonly string childLink;
            public readonly UrdfTransform origin;
            public readonly Vector3 axis;

            public UrdfJoint(string name, string type, string parentLink, string childLink, UrdfTransform origin, Vector3 axis)
            {
                this.name = name;
                this.type = type;
                this.parentLink = parentLink;
                this.childLink = childLink;
                this.origin = origin;
                this.axis = axis;
            }
        }

        internal readonly struct PreparedJoint
        {
            public readonly UrdfJoint joint;
            public readonly Transform child;

            public PreparedJoint(UrdfJoint joint, Transform child)
            {
                this.joint = joint;
                this.child = child;
            }
        }

        internal readonly struct UrdfTransform
        {
            public static readonly UrdfTransform Identity = new(Vector3.zero, Identity3x3());

            public readonly Vector3 position;
            public readonly float[,] rotation;

            public UrdfTransform(Vector3 position, float[,] rotation)
            {
                this.position = position;
                this.rotation = rotation;
            }
        }

        private readonly struct PoseValue
        {
            public readonly Vector3 position;
            public readonly Quaternion rotation;

            public PoseValue(Vector3 position, Quaternion rotation)
            {
                this.position = position;
                this.rotation = NormalizeQuaternion(rotation);
            }
        }
    }
}
