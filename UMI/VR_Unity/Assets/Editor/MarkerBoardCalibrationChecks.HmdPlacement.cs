using System;
using System.Reflection;
using PassthroughCameraSamples.DataCollection;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    private static void CheckHmdMarkerPlacement()
    {
        var method = typeof(DataCollectionManager).GetMethod("TryGetMarkerPelvisPose",
            BindingFlags.NonPublic | BindingFlags.Static);
        Require(method != null, "Saved and legacy placement retains its marker-relative baseline");
        var marker = new Pose(new Vector3(1f, 2f, 3f), Quaternion.Euler(0f, 90f, 0f));
        var pose = MarkerPelvis(method, marker);
        Require(PoseNear(pose, new Pose(new Vector3(1.5f, 0.86f, 3.5f), marker.rotation)),
            "Marker yaw rotates -0.5m X/+0.5m Z offset; pelvis Y stays 0.86m");
        marker.rotation = Quaternion.Euler(35f, 90f, 12f);
        pose = MarkerPelvis(method, marker);
        Require(Mathf.Abs(pose.position.y - 0.86f) < 0.0001f &&
            Vector3.Distance(pose.rotation * Vector3.up, Vector3.up) < 0.0001f &&
            Mathf.Abs(Vector3.ProjectOnPlane(pose.position - marker.position, Vector3.up).magnitude - Mathf.Sqrt(0.5f)) < 0.0001f,
            "Tilted marker keeps offset horizontal and robot upright at fixed height");
        marker.rotation = Quaternion.Euler(90f, 0f, 0f);
        pose = MarkerPelvis(method, marker);
        Require(PoseNear(pose, new Pose(new Vector3(0.5f, 0.86f, 3.5f), Quaternion.identity)),
            "Vertical marker normal uses horizontal marker X without degenerate heading");
        var args = new object[] { new Pose(new Vector3(float.NaN, 0f, 0f), Quaternion.identity), 0.86f, null };
        Require(!(bool)method.Invoke(null, args), "Malformed marker cannot place robot");
        CheckHmdGroundedPlacement();
    }

    private static void CheckHmdDefaultPlacement()
    {
        var method = typeof(DataCollectionManager).GetMethod("TryGetHmdPelvisPose",
            BindingFlags.NonPublic | BindingFlags.Static);
        Require(method != null, "Default placement resolves the current HMD pose");
        foreach (var item in new[]
        {
            (head: new Pose(new Vector3(1f, 1.7f, 3f), Quaternion.Euler(24f, 90f, 17f)), yaw: 90f, height: 0.86f),
            (head: new Pose(new Vector3(1f, 0.9f, 3f), Quaternion.Euler(24f, 90f, 17f)), yaw: 90f, height: 0.86f),
            (head: new Pose(new Vector3(-2f, 2.2f, 4f), Quaternion.Euler(-50f, -35f, 8f)), yaw: -35f, height: 1.06f),
            (head: new Pose(new Vector3(3f, 1.6f, -1f), Quaternion.Euler(90f, 0f, 0f)), yaw: 0f, height: 0.86f)
        })
        {
            var args = new object[] { item.head, item.height, null };
            Require((bool)method.Invoke(null, args), "Finite HMD default placement accepted");
            var pelvis = (Pose)args[2];
            var expected = new Pose(new Vector3(item.head.position.x, item.height, item.head.position.z),
                Quaternion.Euler(0f, item.yaw, 0f));
            Require(PoseNear(pelvis, expected),
                "Default uses the HMD X/Z and yaw with fixed pelvis ground height, ignoring head height, pitch and roll");
        }
        foreach (var args in new[]
        {
            new object[] { new Pose(new Vector3(float.NaN, 0f, 0f), Quaternion.identity), 0.86f, null },
            new object[] { Pose.identity, float.NaN, null },
            new object[] { Pose.identity, float.PositiveInfinity, null }
        })
            Require(!(bool)method.Invoke(null, args), "Invalid HMD or height cannot place the default robot");
    }

    private static void CheckHmdGroundedPlacement()
    {
        var owner = new GameObject("GroundedPlacementFixture");
        try
        {
            var manager = owner.AddComponent<DataCollectionManager>();
            var root = new GameObject("RobotRoot").transform;
            root.SetParent(owner.transform, false);
            var pelvis = new GameObject("pelvis").transform;
            pelvis.SetParent(root, false);
            pelvis.localPosition = new Vector3(0.12f, 0.18f, -0.06f);
            pelvis.localRotation = Quaternion.Euler(11f, -9f, 7f);
            Set(manager, "m_robotRoot", root);
            Set(manager, "m_robotPelvis", pelvis);
            Set(manager, "m_robotBase", pelvis);
            Set(manager, "m_robotLeftWrist", pelvis);
            Set(manager, "m_robotRightWrist", pelvis);
            Set(manager, "m_rootToPelvis", HmdStatic("RelativePose", root, pelvis));
            var poseType = typeof(DataCollectionManager).GetField("m_defaultWorldPelvis", Private).FieldType;
            foreach (var item in new[]
            {
                (requested: new Pose(new Vector3(1.4f, 2.1f, -0.6f), Quaternion.Euler(26f, 55f, -18f)), trim: 0f, height: 0.86f),
                (requested: new Pose(new Vector3(-2f, -0.5f, 4f), Quaternion.Euler(-39f, -20f, 25f)), trim: 0f, height: 0.86f),
                (requested: new Pose(new Vector3(1.4f, 2.1f, -0.6f), Quaternion.Euler(26f, 55f, -18f)), trim: 0.025f, height: 0.885f),
                (requested: new Pose(new Vector3(-2f, -0.5f, 4f), Quaternion.Euler(-39f, -20f, 25f)), trim: -0.017f, height: 0.843f)
            })
            {
                var requested = item.requested;
                Set(manager, "m_pelvisHeightTrimMeters", item.trim);
                Invoke(manager, "ApplyPelvisPose", Activator.CreateInstance(poseType,
                    requested.position, requested.rotation));
                var forward = Vector3.ProjectOnPlane(requested.rotation * Vector3.forward, Vector3.up).normalized;
                Require(Mathf.Abs(pelvis.position.y - item.height) < 0.0001f &&
                        Vector3.Distance(pelvis.up, Vector3.up) < 0.0001f &&
                        Vector3.Dot(pelvis.forward, forward) > 0.9999f &&
                        Vector2.Distance(new Vector2(pelvis.position.x, pelvis.position.z),
                            new Vector2(requested.position.x, requested.position.z)) < 0.0001f,
                    $"Placement keeps pelvis at ground height plus trim ({item.trim:F3} m) while ignoring requested Y/tilt; actual Y={pelvis.position.y:F3}, up={pelvis.up}");
            }
        }
        finally { UnityEngine.Object.DestroyImmediate(owner); }
    }

    private static Pose MarkerPelvis(MethodInfo method, Pose marker)
    {
        var args = new object[] { marker, 0.86f, null };
        Require((bool)method.Invoke(null, args), "Finite marker placement accepted");
        return (Pose)args[2];
    }
}
