using System;
using System.Reflection;
using PassthroughCameraSamples.HmdIgrisTrajectory;
using UnityEngine;

public static partial class TrackerMarkerCalibrationChecks
{
    private static void CheckHmdMarkerPlacement()
    {
        var method = typeof(HmdIgrisTrajectoryManager).GetMethod("TryGetMarkerPelvisPose",
            BindingFlags.NonPublic | BindingFlags.Static);
        Require(method != null, "HMD supports marker-relative pelvis placement instead of HMD-relative placement");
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
    }

    private static Pose MarkerPelvis(MethodInfo method, Pose marker)
    {
        var args = new object[] { marker, 0.86f, null };
        Require((bool)method.Invoke(null, args), "Finite marker placement accepted");
        return (Pose)args[2];
    }
}
