// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using System.IO;
using Meta.XR;
using UnityEngine;

namespace PassthroughCameraSamples.RealTrajectorySend
{
    internal sealed class RealTrajectorySendControllerPoseService
    {
        private readonly Transform m_leftController;
        private readonly Transform m_rightController;
        private readonly Transform m_trackingSpace;
        private readonly Transform m_head;
        private readonly RobotProfile m_robotProfile;
        private readonly string m_umiCalibrationDirectoryName;

        private bool m_hasLeftControllerToTcp;
        private bool m_hasRightControllerToTcp;
        private PoseValue m_leftControllerToTcp = PoseValue.Identity;
        private PoseValue m_rightControllerToTcp = PoseValue.Identity;

        public bool HasLatestLeftTcpVr { get; private set; }
        public bool HasLatestRightTcpVr { get; private set; }
        public bool HasLatestHeadVr { get; private set; }
        public PoseValue LatestLeftTcpVr { get; private set; } = PoseValue.Identity;
        public PoseValue LatestRightTcpVr { get; private set; } = PoseValue.Identity;
        public PoseValue LatestHeadVr { get; private set; } = PoseValue.Identity;

        public RealTrajectorySendControllerPoseService(
            Transform leftController,
            Transform rightController,
            Transform trackingSpace,
            Transform head,
            RobotProfile robotProfile,
            string umiCalibrationDirectoryName)
        {
            m_leftController = leftController;
            m_rightController = rightController;
            m_trackingSpace = trackingSpace;
            m_head = head;
            m_robotProfile = robotProfile ?? RobotProfile.Default();
            m_umiCalibrationDirectoryName = umiCalibrationDirectoryName;
        }

        public void LoadUmiControllerTcpCalibrations()
        {
            m_hasLeftControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "left_controller",
                out m_leftControllerToTcp,
                out var leftPath);
            m_hasRightControllerToTcp = TryLoadUmiControllerTcpCalibration(
                "right_controller",
                out m_rightControllerToTcp,
                out var rightPath);

            Debug.Log(
                $"RobotPlacement UMI TCP calibration: " +
                $"left={(m_hasLeftControllerToTcp ? leftPath : "missing")}, " +
                $"right={(m_hasRightControllerToTcp ? rightPath : "missing")}");
        }

        public bool TryReadRobotBaseTcpForZmq(
            bool useControllerTimestamp,
            double controllerTimestampSeconds,
            bool hasCurrentPlacementPose,
            PoseValue currentVrTableMarker,
            PoseValue currentVrRobotBase,
            out PoseValue leftTcpUrdf,
            out PoseValue rightTcpUrdf,
            out PoseValue headUrdf,
            out ControllerPoseVisualization visualization)
        {
            leftTcpUrdf = PoseValue.Identity;
            rightTcpUrdf = PoseValue.Identity;
            headUrdf = PoseValue.Identity;
            visualization = ControllerPoseVisualization.Empty;
            if (!hasCurrentPlacementPose)
            {
                return false;
            }

            var leftController = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.ControllerLeft, controllerTimestampSeconds)
                : ReadTransformPose(m_leftController);
            var rightController = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.ControllerRight, controllerTimestampSeconds)
                : ReadTransformPose(m_rightController);
            var head = useControllerTimestamp
                ? ReadControllerPoseAtTime(OVRPlugin.Node.Head, controllerTimestampSeconds)
                : ReadTransformPose(m_head);
            var leftTcpVr = ControllerTcpPose(leftController, m_hasLeftControllerToTcp, m_leftControllerToTcp);
            var rightTcpVr = ControllerTcpPose(rightController, m_hasRightControllerToTcp, m_rightControllerToTcp);

            visualization = CreateVisualization(
                leftController,
                rightController,
                leftTcpVr,
                rightTcpVr);
            UpdateLatestVrPoses(leftTcpVr, rightTcpVr, head);

            var leftTcpTable = TableMarkerPoseFromVrPose(leftTcpVr, currentVrTableMarker);
            var rightTcpTable = TableMarkerPoseFromVrPose(rightTcpVr, currentVrTableMarker);
            var headTable = TableMarkerPoseFromVrPose(head, currentVrTableMarker);
            var tableMarkerToRobotBase = Compose(Inverse(currentVrTableMarker), currentVrRobotBase);

            // ZMQ output is intentionally crossed: physical right drives robot left, and physical left drives robot right.
            var leftTcpUnity = PoseInReferenceFrame(rightTcpTable, tableMarkerToRobotBase, true);
            var rightTcpUnity = PoseInReferenceFrame(leftTcpTable, tableMarkerToRobotBase, true);
            var headUnity = PoseInReferenceFrame(headTable, tableMarkerToRobotBase, true);
            var leftTcpMetadata = RobotBasePoseToUrdfPose(leftTcpUnity);
            var rightTcpMetadata = RobotBasePoseToUrdfPose(rightTcpUnity);
            var headMetadata = RobotBasePoseToUrdfPose(headUnity);
            if (!leftTcpMetadata.TryGetPose(out leftTcpUrdf) ||
                !rightTcpMetadata.TryGetPose(out rightTcpUrdf) ||
                !headMetadata.TryGetPose(out headUrdf))
            {
                return false;
            }

            return true;
        }

        private static ControllerPoseVisualization CreateVisualization(
            PlacementPoseMetadata leftController,
            PlacementPoseMetadata rightController,
            PlacementPoseMetadata leftTcp,
            PlacementPoseMetadata rightTcp)
        {
            var hasLeftController = leftController.TryGetPose(out var leftControllerPose);
            var hasRightController = rightController.TryGetPose(out var rightControllerPose);
            var hasLeftTcp = leftTcp.TryGetPose(out var leftTcpPose);
            var hasRightTcp = rightTcp.TryGetPose(out var rightTcpPose);
            return new ControllerPoseVisualization(
                hasLeftController,
                leftControllerPose,
                hasRightController,
                rightControllerPose,
                hasLeftTcp,
                leftTcpPose,
                hasRightTcp,
                rightTcpPose);
        }

        private void UpdateLatestVrPoses(
            PlacementPoseMetadata leftTcpVr,
            PlacementPoseMetadata rightTcpVr,
            PlacementPoseMetadata headVr)
        {
            HasLatestLeftTcpVr = leftTcpVr.TryGetPose(out var latestLeftTcp);
            if (HasLatestLeftTcpVr)
            {
                LatestLeftTcpVr = latestLeftTcp;
            }

            HasLatestRightTcpVr = rightTcpVr.TryGetPose(out var latestRightTcp);
            if (HasLatestRightTcpVr)
            {
                LatestRightTcpVr = latestRightTcp;
            }

            HasLatestHeadVr = headVr.TryGetPose(out var latestHead);
            if (HasLatestHeadVr)
            {
                LatestHeadVr = latestHead;
            }
        }

        private bool TryLoadUmiControllerTcpCalibration(
            string controllerName,
            out PoseValue controllerToTcp,
            out string path)
        {
            controllerToTcp = PoseValue.Identity;
            path = "";
            var fileName = $"controller_marker_calibration_{controllerName}.json";
            string bestPath = null;
            var bestWriteTime = DateTime.MinValue;
            foreach (var root in UmiCalibrationRoots())
            {
                if (!Directory.Exists(root))
                {
                    continue;
                }

                foreach (var candidate in Directory.GetFiles(root, fileName, SearchOption.AllDirectories))
                {
                    var writeTime = File.GetLastWriteTimeUtc(candidate);
                    if (bestPath != null && writeTime <= bestWriteTime)
                    {
                        continue;
                    }

                    bestPath = candidate;
                    bestWriteTime = writeTime;
                }
            }

            if (string.IsNullOrEmpty(bestPath))
            {
                return false;
            }

            try
            {
                var calibration = JsonUtility.FromJson<UmiControllerMarkerCalibrationFile>(File.ReadAllText(bestPath));
                if (!string.IsNullOrEmpty(calibration?.target_controller) &&
                    calibration.target_controller != controllerName)
                {
                    Debug.LogWarning(
                        $"UMI calibration target mismatch: expected {controllerName}, " +
                        $"file says {calibration.target_controller}: {bestPath}");
                    return false;
                }

                if (calibration?.summary == null || !calibration.summary.mean_controller_marker.HasRotation())
                {
                    Debug.LogWarning($"UMI calibration has no valid mean_controller_marker: {bestPath}");
                    return false;
                }

                var controllerToMarker = calibration.summary.mean_controller_marker.ToPoseValue();
                var isLeftController = controllerName == "left_controller";
                var markerToTcp = isLeftController
                    ? DetectedMarkerToLeftTcpPose()
                    : DetectedMarkerToRightTcpPose();
                var tcpName = isLeftController ? "LeftTCP" : "RightTCP";
                controllerToTcp = Compose(controllerToMarker, markerToTcp);
                path = bestPath;
                Debug.Log(
                    $"UMI calibration loaded {controllerName}: controller->marker={Format6D(controllerToMarker)}, " +
                    $"applied marker->{tcpName} correction={Format6D(markerToTcp)}, " +
                    $"controller->{tcpName}={Format6D(controllerToTcp)}");
                return true;
            }
            catch (Exception e)
            {
                Debug.LogWarning($"Failed to load UMI calibration from {bestPath}: {e}");
                return false;
            }
        }

        private IEnumerable<string> UmiCalibrationRoots()
        {
            yield return Path.Combine(Application.persistentDataPath, m_umiCalibrationDirectoryName);
            yield return Path.Combine(
                Application.dataPath,
                "..",
                "ArucoCalibrationCaptures",
                m_umiCalibrationDirectoryName);
        }

        private PlacementPoseMetadata ReadControllerPoseAtTime(
            OVRPlugin.Node node,
            double timestampSeconds)
        {
            if (timestampSeconds <= 0)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var state = OVRPlugin.GetNodePoseStateAtTime(timestampSeconds, node);
            if (state.Time <= 0)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var trackingPose = state.Pose.ToOVRPose();
            if (m_trackingSpace != null)
            {
                return PlacementPoseMetadata.From(new PoseValue(
                    m_trackingSpace.TransformPoint(trackingPose.position),
                    m_trackingSpace.rotation * trackingPose.orientation));
            }

            var mainCamera = Camera.main;
            if (mainCamera == null)
            {
                return PlacementPoseMetadata.Invalid();
            }

            var worldPose = trackingPose.ToWorldSpacePose(mainCamera);
            return PlacementPoseMetadata.From(new PoseValue(worldPose.position, worldPose.orientation));
        }

        private static PlacementPoseMetadata ReadTransformPose(Transform transform)
        {
            return transform == null
                ? PlacementPoseMetadata.Invalid()
                : PlacementPoseMetadata.From(new PoseValue(transform.position, transform.rotation));
        }

        private static PlacementPoseMetadata ControllerTcpPose(
            PlacementPoseMetadata controller,
            bool hasControllerToTcp,
            PoseValue controllerToTcp)
        {
            if (!hasControllerToTcp || !controller.TryGetPose(out var controllerPose))
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(Compose(controllerPose, controllerToTcp));
        }

        private static PlacementPoseMetadata TableMarkerPoseFromVrPose(
            PlacementPoseMetadata vrPose,
            PoseValue currentVrTableMarker)
        {
            if (!vrPose.TryGetPose(out var pose))
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(Compose(Inverse(currentVrTableMarker), pose));
        }

        private static PlacementPoseMetadata PoseInReferenceFrame(
            PlacementPoseMetadata tableMarkerPose,
            PoseValue tableMarkerToReference,
            bool hasReference)
        {
            if (!hasReference || !tableMarkerPose.TryGetPose(out var pose))
            {
                return PlacementPoseMetadata.Invalid();
            }

            return PlacementPoseMetadata.From(Compose(Inverse(tableMarkerToReference), pose));
        }

        private static PlacementPoseMetadata RobotBasePoseToUrdfPose(
            PlacementPoseMetadata unityRobotBasePose)
        {
            return unityRobotBasePose.TryGetPose(out var pose)
                ? PlacementPoseMetadata.From(UnityRobotBasePoseToUrdfPose(pose))
                : PlacementPoseMetadata.Invalid();
        }

        internal static PoseValue UnityRobotBasePoseToUrdfPose(PoseValue unityPose)
        {
            return new PoseValue(
                UnityDirectionToUrdfDirection(unityPose.position),
                UnityRobotBaseRotationToUrdfRotation(unityPose.rotation));
        }

        private static Vector3 UnityDirectionToUrdfDirection(Vector3 unityPosition)
        {
            return new Vector3(unityPosition.z, -unityPosition.x, unityPosition.y);
        }

        private static Vector3 UrdfDirectionToUnityDirection(Vector3 urdfDirection)
        {
            return new Vector3(-urdfDirection.y, urdfDirection.z, urdfDirection.x);
        }

        private static Quaternion UnityRobotBaseRotationToUrdfRotation(Quaternion unityRotation)
        {
            var urdfXInUnity = UrdfDirectionToUnityDirection(Vector3.right);
            var urdfYInUnity = UrdfDirectionToUnityDirection(Vector3.up);
            var urdfZInUnity = UrdfDirectionToUnityDirection(Vector3.forward);
            var urdfX = UnityDirectionToUrdfDirection(unityRotation * urdfXInUnity);
            var urdfY = UnityDirectionToUrdfDirection(unityRotation * urdfYInUnity);
            var urdfZ = UnityDirectionToUrdfDirection(unityRotation * urdfZInUnity);
            return PoseValue.NormalizeQuaternion(QuaternionFromBasis(urdfX, urdfY, urdfZ));
        }

        private static Quaternion QuaternionFromBasis(
            Vector3 xAxis,
            Vector3 yAxis,
            Vector3 zAxis)
        {
            var matrix = Matrix4x4.identity;
            matrix.SetColumn(0, new Vector4(xAxis.x, xAxis.y, xAxis.z, 0f));
            matrix.SetColumn(1, new Vector4(yAxis.x, yAxis.y, yAxis.z, 0f));
            matrix.SetColumn(2, new Vector4(zAxis.x, zAxis.y, zAxis.z, 0f));
            return matrix.rotation;
        }

        private PoseValue RightTcpToDetectedMarkerPose()
        {
            return new PoseValue(
                m_robotProfile.right_tcp_to_detected_marker_position_meters,
                m_robotProfile.RightTcpToDetectedMarkerRotation());
        }

        private PoseValue DetectedMarkerToRightTcpPose()
        {
            var tcpLocalYFlip = new PoseValue(Vector3.zero, Quaternion.Euler(0f, 180f, 0f));
            return Compose(Inverse(RightTcpToDetectedMarkerPose()), tcpLocalYFlip);
        }

        private PoseValue DetectedMarkerToLeftTcpPose()
        {
            var leftTcpLocalYFlip = new PoseValue(Vector3.zero, Quaternion.Euler(0f, 180f, 0f));
            return Compose(DetectedMarkerToRightTcpPose(), leftTcpLocalYFlip);
        }

        private static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return PoseValue.Compose(a, b);
        }

        private static PoseValue Inverse(PoseValue pose)
        {
            return PoseValue.Inverse(pose);
        }

        private static string Format6D(PoseValue pose)
        {
            var euler = pose.rotation.eulerAngles;
            return
                $"[x={pose.position.x:F4}, y={pose.position.y:F4}, z={pose.position.z:F4}, " +
                $"rx={euler.x:F2}, ry={euler.y:F2}, rz={euler.z:F2}]";
        }

        [Serializable]
        private sealed class UmiControllerMarkerCalibrationFile
        {
            public string target_controller = default;
            public UmiControllerMarkerCalibrationSummary summary = default;
        }

        [Serializable]
        private sealed class UmiControllerMarkerCalibrationSummary
        {
            public PoseMetadata mean_controller_marker;
        }

        [Serializable]
        private struct PlacementPoseMetadata
        {
            public bool valid;
            public SerializableVector3 position;
            public SerializableQuaternion rotation_xyzw;

            public static PlacementPoseMetadata From(PoseValue value) => new()
            {
                valid = true,
                position = SerializableVector3.From(value.position),
                rotation_xyzw = SerializableQuaternion.From(value.rotation)
            };

            public static PlacementPoseMetadata Invalid() => new()
            {
                valid = false
            };

            public bool TryGetPose(out PoseValue pose)
            {
                if (!valid)
                {
                    pose = PoseValue.Identity;
                    return false;
                }

                pose = new PoseValue(position.ToVector3(), rotation_xyzw.ToQuaternion());
                return true;
            }
        }
    }

    internal readonly struct ControllerPoseVisualization
    {
        public static readonly ControllerPoseVisualization Empty = new(
            false,
            PoseValue.Identity,
            false,
            PoseValue.Identity,
            false,
            PoseValue.Identity,
            false,
            PoseValue.Identity);

        public readonly bool hasLeftController;
        public readonly PoseValue leftController;
        public readonly bool hasRightController;
        public readonly PoseValue rightController;
        public readonly bool hasLeftTcp;
        public readonly PoseValue leftTcp;
        public readonly bool hasRightTcp;
        public readonly PoseValue rightTcp;

        internal ControllerPoseVisualization(
            bool hasLeftController,
            PoseValue leftController,
            bool hasRightController,
            PoseValue rightController,
            bool hasLeftTcp,
            PoseValue leftTcp,
            bool hasRightTcp,
            PoseValue rightTcp)
        {
            this.hasLeftController = hasLeftController;
            this.leftController = leftController;
            this.hasRightController = hasRightController;
            this.rightController = rightController;
            this.hasLeftTcp = hasLeftTcp;
            this.leftTcp = leftTcp;
            this.hasRightTcp = hasRightTcp;
            this.rightTcp = rightTcp;
        }
    }

    internal readonly struct PoseValue
    {
        public static readonly PoseValue Identity = new(Vector3.zero, Quaternion.identity);

        public readonly Vector3 position;
        public readonly Quaternion rotation;

        public PoseValue(Vector3 position, Quaternion rotation)
        {
            this.position = position;
            this.rotation = NormalizeQuaternion(rotation);
        }

        public static PoseValue Compose(PoseValue a, PoseValue b)
        {
            return new PoseValue(a.position + a.rotation * b.position, a.rotation * b.rotation);
        }

        public static PoseValue Inverse(PoseValue pose)
        {
            var inverseRotation = Quaternion.Inverse(pose.rotation);
            return new PoseValue(inverseRotation * -pose.position, inverseRotation);
        }

        public static Quaternion NormalizeQuaternion(Quaternion rotation)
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
    }

    [Serializable]
    internal struct PoseMetadata
    {
        public SerializableVector3 position;
        public SerializableQuaternion rotation_xyzw;

        public bool HasRotation()
        {
            return rotation_xyzw.x * rotation_xyzw.x +
                   rotation_xyzw.y * rotation_xyzw.y +
                   rotation_xyzw.z * rotation_xyzw.z +
                   rotation_xyzw.w * rotation_xyzw.w > 1e-8f;
        }

        public PoseValue ToPoseValue()
        {
            return new PoseValue(position.ToVector3(), rotation_xyzw.ToQuaternion());
        }
    }

    [Serializable]
    internal struct SerializableVector3
    {
        public float x;
        public float y;
        public float z;

        public static SerializableVector3 From(Vector3 value)
        {
            return new SerializableVector3 { x = value.x, y = value.y, z = value.z };
        }

        public Vector3 ToVector3()
        {
            return new Vector3(x, y, z);
        }
    }

    [Serializable]
    internal struct SerializableQuaternion
    {
        public float x;
        public float y;
        public float z;
        public float w;

        public static SerializableQuaternion From(Quaternion value)
        {
            return new SerializableQuaternion
            {
                x = value.x,
                y = value.y,
                z = value.z,
                w = value.w
            };
        }

        public Quaternion ToQuaternion()
        {
            return new Quaternion(x, y, z, w);
        }
    }
}
