using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    internal static class DataCollectionRobotGroundPlacement
    {
        public static bool TryGetHomePelvisHeight(Transform root, Transform pelvis, out float height)
        {
            height = 0f;
            var lowest = float.PositiveInfinity;
            var pelvisFromWorld = Quaternion.Inverse(pelvis.rotation);
            foreach (var name in new[] { "l_foot_original", "r_foot_original" })
            {
                var foot = DataCollectionManager.FindChild(root, name);
                if (foot == null) return false;
                var found = false;
                foreach (var mesh in foot.GetComponentsInChildren<MeshFilter>(true))
                {
                    var renderer = mesh.GetComponent<MeshRenderer>();
                    if (mesh.sharedMesh == null || renderer == null || !renderer.enabled) continue;
                    var bounds = mesh.sharedMesh.bounds;
                    for (var corner = 0; corner < 8; corner++)
                    {
                        var point = bounds.center + Vector3.Scale(bounds.extents, new Vector3(
                            (corner & 1) == 0 ? -1f : 1f,
                            (corner & 2) == 0 ? -1f : 1f,
                            (corner & 4) == 0 ? -1f : 1f));
                        var relative = pelvisFromWorld * (mesh.transform.TransformPoint(point) - pelvis.position);
                        lowest = Mathf.Min(lowest, relative.y);
                    }
                    found = true;
                }
                if (!found) return false;
            }
            height = -lowest;
            return height > 0f && !float.IsInfinity(height) && !float.IsNaN(height);
        }

        public static Pose Constrain(Pose requested, float pelvisHeight)
        {
            var forward = Vector3.ProjectOnPlane(requested.rotation * Vector3.forward, Vector3.up);
            if (forward.sqrMagnitude < 0.0001f)
                forward = Vector3.Cross(requested.rotation * Vector3.right, Vector3.up);
            var position = requested.position;
            position.y = pelvisHeight;
            return new Pose(position, Quaternion.LookRotation(forward.normalized, Vector3.up));
        }
    }
}
