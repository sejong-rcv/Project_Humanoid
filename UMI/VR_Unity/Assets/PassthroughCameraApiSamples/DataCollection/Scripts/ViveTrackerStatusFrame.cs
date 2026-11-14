using System;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.DataCollection
{
    public sealed class ViveTrackerStatusFrame
    {
        public string StreamId { get; }
        public long Sequence { get; }
        public string Origin { get; }
        public string RelativeReferenceSerial { get; }
        public bool IsRelative => RelativeReferenceSerial != null;
        public IReadOnlyDictionary<string, string> Trackers { get; }
        public IReadOnlyDictionary<string, string> Roles { get; }
        public IReadOnlyDictionary<string, Pose> SteamVrPoses { get; }

        private ViveTrackerStatusFrame(string streamId, long sequence, string origin,
            Dictionary<string, string> trackers, Dictionary<string, string> roles, Dictionary<string, Pose> poses,
            string relativeReferenceSerial)
        {
            StreamId = streamId;
            Sequence = sequence;
            Origin = origin;
            RelativeReferenceSerial = relativeReferenceSerial;
            Trackers = new System.Collections.ObjectModel.ReadOnlyDictionary<string, string>(trackers);
            Roles = new System.Collections.ObjectModel.ReadOnlyDictionary<string, string>(roles);
            SteamVrPoses = new System.Collections.ObjectModel.ReadOnlyDictionary<string, Pose>(poses);
        }

        public bool IsUnassigned(string serial) => serial != null && Roles.TryGetValue(serial, out var role) &&
            string.Equals(role, "Unassigned", StringComparison.Ordinal);

        public static Pose ToUnityPose(Pose steamVrPose)
        {
            var p = steamVrPose.position;
            var q = steamVrPose.rotation;
            // Reflect Z for both position and rotation: R_unity = S * R_steamvr * S.
            return new Pose(new Vector3(p.x, p.y, -p.z), new Quaternion(-q.x, -q.y, q.z, q.w).normalized);
        }

        public static ViveTrackerStatusFrame Parse(string json)
        {
            var root = JObject.Parse(json);
            if (root["schema_version"]?.Type != JTokenType.Integer ||
                ((int)root["schema_version"] != 1 && (int)root["schema_version"] != 2) ||
                root["stream_id"]?.Type != JTokenType.String || string.IsNullOrEmpty((string)root["stream_id"]) ||
                root["sequence"]?.Type != JTokenType.Integer || (long)root["sequence"] < 0 ||
                !(root["trackers"] is JObject trackers) ||
                (root["origin"] != null && root["origin"].Type != JTokenType.String))
            {
                throw new FormatException("Invalid VIVE schema, stream, sequence or trackers");
            }

            var legacy = (int)root["schema_version"] == 1;
            var origin = (string)root["origin"] ?? "standing";
            string referenceSerial = null;
            if (!legacy && (root["relative_to"] != null || root["relative_reference_serial"] != null))
            {
                if (root["relative_to"]?.Type != JTokenType.String ||
                    string.IsNullOrWhiteSpace((string)root["relative_to"]) ||
                    root["relative_reference_serial"]?.Type != JTokenType.String ||
                    string.IsNullOrWhiteSpace((string)root["relative_reference_serial"]))
                    throw new FormatException("Invalid VIVE relative reference");
                referenceSerial = (string)root["relative_reference_serial"];
                if (!(trackers[referenceSerial] is JObject reference) ||
                    reference["role"]?.Type != JTokenType.String ||
                    (string)reference["role"] != (string)root["relative_to"])
                    throw new FormatException("Missing or mismatched VIVE relative reference tracker");
                origin = "relative:" + (string)root["relative_to"] + ":" + referenceSerial;
            }

            var states = new Dictionary<string, string>(StringComparer.Ordinal);
            var roles = new Dictionary<string, string>(StringComparer.Ordinal);
            var poses = new Dictionary<string, Pose>(StringComparer.Ordinal);
            foreach (var entry in trackers.Properties())
            {
                if (string.IsNullOrWhiteSpace(entry.Name) || !(entry.Value is JObject tracker) ||
                    (legacy ? tracker["connected"]?.Type != JTokenType.Boolean ||
                        tracker["pose_valid"]?.Type != JTokenType.Boolean ||
                        tracker["tracking_state"]?.Type != JTokenType.String :
                        tracker["state"]?.Type != JTokenType.String || string.IsNullOrWhiteSpace((string)tracker["state"])) ||
                    (tracker["role"] != null && tracker["role"].Type != JTokenType.String && tracker["role"].Type != JTokenType.Null))
                {
                    throw new FormatException("Invalid VIVE tracker status");
                }

                var state = (string)tracker[legacy ? "tracking_state" : "state"];
                var connected = !legacy || (bool)tracker["connected"];
                var valid = legacy ? (bool)tracker["pose_valid"] : state == "OK";
                roles.Add(entry.Name, (string)tracker["role"]);
                if (connected && valid)
                {
                    if (!FiniteArray(tracker["position_m"], 3) ||
                        !FiniteArray(tracker["quaternion_xyzw"], 4))
                    {
                        throw new FormatException("Invalid VIVE pose values");
                    }

                    var norm = 0d;
                    foreach (var component in (JArray)tracker["quaternion_xyzw"])
                    {
                        var value = (double)component;
                        norm += value * value;
                    }
                    if (Math.Abs(norm - 1d) > 0.01d)
                    {
                        throw new FormatException("Invalid VIVE quaternion norm");
                    }
                    var p = (JArray)tracker["position_m"];
                    var q = (JArray)tracker["quaternion_xyzw"];
                    poses.Add(entry.Name, new Pose(
                        new Vector3((float)p[0], (float)p[1], (float)p[2]),
                        new Quaternion((float)q[0], (float)q[1], (float)q[2], (float)q[3])));
                }

                states.Add(entry.Name, !legacy ? state : !connected ? "DISCONNECTED" :
                    !valid ? $"INVALID ({state})" : state);
            }

            if (referenceSerial != null && !poses.ContainsKey(referenceSerial)) poses.Clear();
            return new ViveTrackerStatusFrame((string)root["stream_id"], (long)root["sequence"],
                origin, states, roles, poses, referenceSerial);
        }

        private static bool FiniteArray(JToken token, int count)
        {
            if (!(token is JArray values) || values.Count != count)
            {
                return false;
            }

            foreach (var item in values)
            {
                if (item.Type != JTokenType.Float && item.Type != JTokenType.Integer)
                {
                    return false;
                }
                var value = (double)item;
                if (double.IsNaN(value) || double.IsInfinity(value) || Math.Abs(value) > float.MaxValue)
                {
                    return false;
                }
            }
            return true;
        }
    }
}
