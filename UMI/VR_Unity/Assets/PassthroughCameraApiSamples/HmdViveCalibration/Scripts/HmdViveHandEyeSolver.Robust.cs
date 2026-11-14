using System;
using System.Collections.Generic;
using UnityEngine;

namespace PassthroughCameraSamples.HmdViveCalibration
{
    public static partial class HmdViveHandEyeSolver
    {
        public static bool TrySolveRobust(IReadOnlyList<HmdVivePosePair> samples,
            out HmdViveCalibrationResult result, out string error, out int rejectedCount)
        {
            result = null;
            rejectedCount = 0;
            error = "Need at least 3 poses with rotation about different axes.";
            if (samples == null || samples.Count < 3) return false;
            foreach (var sample in samples)
            {
                error = "Invalid calibration pose. Capture again.";
                if (!ValidRobustPose(sample.Head) || !ValidRobustPose(sample.Tracker)) return false;
            }

            if (TrySolveCore(samples, 3, 2, out result, out error)) return true;
            var allPoseError = error;

            var triples = new List<(int a, int b, int c)>();
            var random = new System.Random(7319);
            if (samples.Count <= 11)
            {
                for (var a = 0; a < samples.Count - 2; a++)
                for (var b = a + 1; b < samples.Count - 1; b++)
                for (var c = b + 1; c < samples.Count; c++) triples.Add((a, b, c));
            }
            else
            {
                var unique = new HashSet<(int, int, int)>();
                for (var attempt = 0; attempt < 1024 && triples.Count < 192; attempt++)
                {
                    var indices = new[] { random.Next(samples.Count), random.Next(samples.Count), random.Next(samples.Count) };
                    Array.Sort(indices);
                    if (indices[0] == indices[1] || indices[1] == indices[2]) continue;
                    var triple = (indices[0], indices[1], indices[2]);
                    if (unique.Add(triple)) triples.Add(triple);
                }
            }

            var minimumConsensus = Math.Max(3, samples.Count / 2 + 1);
            var bestCount = 0;
            var largestConsensus = 0;
            var bestScore = float.PositiveInfinity;
            foreach (var triple in triples)
            {
                var seed = new[] { samples[triple.a], samples[triple.b], samples[triple.c] };
                if (!TrySolveCore(seed, 3, 2, out var candidate, out _)) continue;
                var inliers = RobustInliers(samples, candidate);
                largestConsensus = Math.Max(largestConsensus, inliers.Count);
                if (inliers.Count < minimumConsensus || inliers.Count < bestCount) continue;
                if (!TrySolveCore(inliers, 3, 2, out candidate, out _)) continue;
                var finalInliers = RobustInliers(samples, candidate);
                if (finalInliers.Count < minimumConsensus || finalInliers.Count < bestCount) continue;
                if (!TrySolveCore(finalInliers, 3, 2, out candidate, out _)) continue;
                var score = candidate.PositionRmsMeters / 0.02f + candidate.RotationRmsDegrees / 2f;
                if (finalInliers.Count == bestCount && score >= bestScore) continue;
                bestCount = finalInliers.Count;
                bestScore = score;
                result = candidate;
            }
            error = allPoseError + (largestConsensus == 0 ? "\nNo reliable 3-pose fit." :
                $"\nSubset agreement: {largestConsensus}/{samples.Count}; need {minimumConsensus}.");
            if (result == null) return false;
            rejectedCount = samples.Count - bestCount;
            error = "";
            return true;
        }

        private static List<HmdVivePosePair> RobustInliers(IReadOnlyList<HmdVivePosePair> samples,
            HmdViveCalibrationResult candidate)
        {
            var inliers = new List<HmdVivePosePair>();
            foreach (var sample in samples)
            {
                var predicted = Compose(sample.Head, candidate.HeadFromTracker);
                var observed = Compose(candidate.QuestFromSteamVr, sample.Tracker);
                if (Vector3.Distance(predicted.position, observed.position) <= 0.04f &&
                    Quaternion.Angle(predicted.rotation, observed.rotation) <= 4f) inliers.Add(sample);
            }
            return inliers;
        }

        private static bool ValidRobustPose(Pose pose)
        {
            var norm = Quaternion.Dot(pose.rotation, pose.rotation);
            return Finite(pose) && !float.IsInfinity(norm) && Mathf.Abs(norm - 1f) < 0.01f;
        }
    }
}
