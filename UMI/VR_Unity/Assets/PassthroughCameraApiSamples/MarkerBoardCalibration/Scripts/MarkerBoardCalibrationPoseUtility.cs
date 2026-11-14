using System;
using System.Linq;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.MarkerBoardCalibration
{
    internal static class MarkerBoardCalibrationPoseUtility
    {
        internal const string CoordinateConvention = "Unity left-handed, metres, quaternion xyzw";
        internal const string TransformConvention = "T_A_B maps coordinates from B into A";

        internal static bool Finite(Pose pose)
        {
            var p = pose.position;
            var q = pose.rotation;
            return FloatFinite(p.x) && FloatFinite(p.y) && FloatFinite(p.z) &&
                FloatFinite(q.x) && FloatFinite(q.y) && FloatFinite(q.z) && FloatFinite(q.w) &&
                Mathf.Abs(Quaternion.Dot(q, q) - 1f) <= 0.02f;
        }

        internal static JObject Write(Pose pose) => new JObject
        {
            ["position_m"] = new JArray(pose.position.x, pose.position.y, pose.position.z),
            ["quaternion_xyzw"] = new JArray(pose.rotation.x, pose.rotation.y, pose.rotation.z, pose.rotation.w)
        };

        internal static Pose Read(JToken token)
        {
            if (!(token is JObject pose) || !(pose["position_m"] is JArray p) || p.Count != 3 ||
                !(pose["quaternion_xyzw"] is JArray q) || q.Count != 4) throw new FormatException("Invalid pose shape");
            var values = p.Concat(q).Select(ReadFloat).ToArray();
            var value = new Pose(new Vector3(values[0], values[1], values[2]),
                new Quaternion(values[3], values[4], values[5], values[6]));
            if (!Finite(value)) throw new FormatException("Invalid pose value or quaternion");
            return new Pose(value.position, value.rotation.normalized);
        }

        internal static bool SamePose(Pose a, Pose b) => Vector3.Distance(a.position, b.position) <= 0.0001f &&
            Quaternion.Angle(a.rotation, b.rotation) <= 0.01f;

        private static float ReadFloat(JToken token)
        {
            if (token == null || (token.Type != JTokenType.Float && token.Type != JTokenType.Integer))
                throw new FormatException("Non-numeric pose component");
            var value = (float)token;
            if (!FloatFinite(value)) throw new FormatException("Non-finite pose component");
            return value;
        }

        private static bool FloatFinite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);
    }
}
