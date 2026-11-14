using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public readonly struct HmdVivePosePair
    {
        public readonly Pose Head;
        public readonly Pose Tracker;
        public readonly long Sequence;
        public HmdVivePosePair(Pose head, Pose tracker, long sequence)
        {
            Head = head;
            Tracker = tracker;
            Sequence = sequence;
        }
    }

    public sealed class HmdViveCalibrationResult
    {
        public Pose HeadFromTracker;
        public Pose QuestFromSteamVr;
        public float PositionRmsMeters;
        public float RotationRmsDegrees;
        public float MaxPositionErrorMeters;
        public float MaxRotationErrorDegrees;
        public double ExcitationRatio;
    }

    public static partial class HmdViveHandEyeSolver
    {
        public const int MinimumSamples = 12;
        public static Pose Compose(Pose a, Pose b) => new Pose(a.position + a.rotation * b.position, a.rotation * b.rotation);
        public static Pose Inverse(Pose pose)
        {
            var rotation = Quaternion.Inverse(pose.rotation);
            return new Pose(rotation * -pose.position, rotation);
        }

        public static bool TrySolve(IReadOnlyList<HmdVivePosePair> samples, out HmdViveCalibrationResult result, out string error)
            => TrySolveCore(samples, MinimumSamples, 12, out result, out error);

        private static bool TrySolveCore(IReadOnlyList<HmdVivePosePair> samples, int minimumSamples,
            int minimumMotions, out HmdViveCalibrationResult result, out string error)
        {
            result = null;
            error = $"Capture at least {minimumSamples} different stationary poses.";
            if (samples.Count < minimumSamples) return false;
            var motions = new List<HmdVivePosePair>();
            var normal = new double[4, 4];
            // A_i X = Y B_i; relative motions give (A_i^-1 A_j) X = X (B_i^-1 B_j).
            for (var i = 0; i < samples.Count; i++)
            for (var j = i + 1; j < samples.Count; j++)
            {
                var a = Compose(Inverse(samples[i].Head), samples[j].Head);
                var b = Compose(Inverse(samples[i].Tracker), samples[j].Tracker);
                if (Quaternion.Angle(Quaternion.identity, a.rotation) < 8f ||
                    Quaternion.Angle(Quaternion.identity, a.rotation) > 165f) continue;
                motions.Add(new HmdVivePosePair(a, b, 0));
                var left = QuaternionMatrix(a.rotation, true);
                var right = QuaternionMatrix(b.rotation, false);
                for (var r = 0; r < 4; r++)
                for (var c = 0; c < 4; c++)
                for (var k = 0; k < 4; k++)
                    normal[r, c] += (left[k, r] - right[k, r]) * (left[k, c] - right[k, c]);
            }
            SymmetricEigen(normal, out var eigenvalues, out var eigenvectors);
            var order = Enumerable.Range(0, 4).OrderBy(i => eigenvalues[i]).ToArray();
            error = "Insufficient rotation diversity. Tilt in pitch, yaw AND roll.";
            if (motions.Count < minimumMotions || eigenvalues[order[1]] < 0.01 ||
                eigenvalues[order[1]] / Math.Max(eigenvalues[order[3]], 1e-12) < 0.02) return false;
            var q = new Quaternion((float)eigenvectors[0, order[0]], (float)eigenvectors[1, order[0]],
                (float)eigenvectors[2, order[0]], (float)eigenvectors[3, order[0]]).normalized;
            var gram = new double[3, 3];
            var rhs = new double[3];
            foreach (var motion in motions)
            {
                var rotation = Matrix4x4.Rotate(motion.Head.rotation);
                var target = q * motion.Tracker.position - motion.Head.position;
                for (var r = 0; r < 3; r++)
                for (var k = 0; k < 3; k++)
                {
                    var value = rotation[k, r] - (k == r ? 1d : 0d);
                    rhs[r] += value * target[k];
                    for (var c = 0; c < 3; c++) gram[r, c] += value * (rotation[k, c] - (k == c ? 1d : 0d));
                }
            }
            SymmetricEigen(gram, out var values, out var vectors);
            var ratio = values.Min() / Math.Max(values.Max(), 1e-12);
            if (ratio < 0.02) return false;
            var translation = new double[3];
            for (var i = 0; i < 3; i++)
            {
                var projection = 0d;
                for (var k = 0; k < 3; k++) projection += vectors[k, i] * rhs[k];
                for (var k = 0; k < 3; k++) translation[k] += vectors[k, i] * projection / values[i];
            }
            var x = new Pose(new Vector3((float)translation[0], (float)translation[1], (float)translation[2]), q);
            var worlds = samples.Select(s => Compose(Compose(s.Head, x), Inverse(s.Tracker))).ToArray();
            var y = MeanPose(worlds);
            var positionSquared = 0f;
            var angleSquared = 0f;
            var candidate = new HmdViveCalibrationResult { HeadFromTracker = x, QuestFromSteamVr = y, ExcitationRatio = ratio };
            foreach (var sample in samples)
            {
                var predicted = Compose(sample.Head, x);
                var observed = Compose(y, sample.Tracker);
                var positionError = Vector3.Distance(predicted.position, observed.position);
                var angleError = Quaternion.Angle(predicted.rotation, observed.rotation);
                positionSquared += positionError * positionError;
                angleSquared += angleError * angleError;
                candidate.MaxPositionErrorMeters = Mathf.Max(candidate.MaxPositionErrorMeters, positionError);
                candidate.MaxRotationErrorDegrees = Mathf.Max(candidate.MaxRotationErrorDegrees, angleError);
            }
            candidate.PositionRmsMeters = Mathf.Sqrt(positionSquared / samples.Count);
            candidate.RotationRmsDegrees = Mathf.Sqrt(angleSquared / samples.Count);
            error = $"All-pose fit RMS {candidate.PositionRmsMeters * 1000f:F1} mm / {candidate.RotationRmsDegrees:F2} deg; max {candidate.MaxPositionErrorMeters * 1000f:F1} mm / {candidate.MaxRotationErrorDegrees:F2} deg.";
            if (!Finite(x) || !Finite(y) || candidate.PositionRmsMeters > 0.02f || candidate.RotationRmsDegrees > 2f ||
                candidate.MaxPositionErrorMeters > 0.04f || candidate.MaxRotationErrorDegrees > 4f) return false;
            result = candidate;
            error = "";
            return true;
        }

        public static Pose MeanPose(IReadOnlyList<Pose> poses)
        {
            var position = Vector3.zero;
            var quaternion = Vector4.zero;
            var reference = poses[0].rotation;
            foreach (var pose in poses)
            {
                position += pose.position / poses.Count;
                var q = pose.rotation;
                var sign = Quaternion.Dot(q, reference) < 0f ? -1f : 1f;
                quaternion += new Vector4(q.x, q.y, q.z, q.w) * sign;
            }
            return new Pose(position, new Quaternion(quaternion.x, quaternion.y, quaternion.z, quaternion.w).normalized);
        }

        private static bool Finite(Pose pose) => !float.IsNaN(pose.position.sqrMagnitude) &&
            !float.IsInfinity(pose.position.sqrMagnitude) && !float.IsNaN(Quaternion.Dot(pose.rotation, pose.rotation));

        private static double[,] QuaternionMatrix(Quaternion value, bool left)
        {
            var q = value.w < 0 ? new Quaternion(-value.x, -value.y, -value.z, -value.w) : value;
            var s = left ? 1d : -1d;
            return new double[,]
            {
                {q.w, -s*q.z, s*q.y, q.x}, {s*q.z, q.w, -s*q.x, q.y},
                {-s*q.y, s*q.x, q.w, q.z}, {-q.x, -q.y, -q.z, q.w}
            };
        }

        private static void SymmetricEigen(double[,] source, out double[] values, out double[,] vectors)
        {
            var n = source.GetLength(0);
            var matrix = (double[,])source.Clone();
            vectors = new double[n, n];
            for (var i = 0; i < n; i++) vectors[i, i] = 1d;
            for (var sweep = 0; sweep < 100; sweep++)
            {
                var p = 0;
                var q = 1;
                for (var i = 0; i < n; i++)
                for (var j = i + 1; j < n; j++)
                    if (Math.Abs(matrix[i, j]) > Math.Abs(matrix[p, q])) { p = i; q = j; }
                if (Math.Abs(matrix[p, q]) < 1e-12) break;
                var angle = 0.5 * Math.Atan2(2d * matrix[p, q], matrix[q, q] - matrix[p, p]);
                var c = Math.Cos(angle);
                var s = Math.Sin(angle);
                var pp = matrix[p, p];
                var qq = matrix[q, q];
                var pq = matrix[p, q];
                matrix[p, p] = c*c*pp - 2*s*c*pq + s*s*qq;
                matrix[q, q] = s*s*pp + 2*s*c*pq + c*c*qq;
                matrix[p, q] = matrix[q, p] = 0d;
                for (var k = 0; k < n; k++)
                {
                    if (k != p && k != q)
                    {
                        var kp = matrix[k, p];
                        var kq = matrix[k, q];
                        matrix[k, p] = matrix[p, k] = c*kp - s*kq;
                        matrix[k, q] = matrix[q, k] = s*kp + c*kq;
                    }
                    var vp = vectors[k, p];
                    var vq = vectors[k, q];
                    vectors[k, p] = c*vp - s*vq;
                    vectors[k, q] = s*vp + c*vq;
                }
            }
            values = new double[n];
            for (var i = 0; i < n; i++) values[i] = matrix[i, i];
        }
    }
}
