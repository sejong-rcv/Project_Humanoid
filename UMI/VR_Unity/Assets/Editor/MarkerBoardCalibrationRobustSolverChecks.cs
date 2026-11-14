using System;
using System.IO;
using System.Linq;
using PassthroughCameraSamples.HmdViveCalibration;
using UnityEditor;
using UnityEngine;

public static class MarkerBoardCalibrationRobustSolverChecks
{
    private const string Output = "Temp/MarkerBoardCalibrationChecks/robust-solver-results.txt";
    private const string Request = "Temp/MarkerBoardCalibrationChecks/robust-solver.request";
    private static readonly Pose X = new Pose(new Vector3(0.07f, -0.035f, 0.09f), Quaternion.Euler(17f, -23f, 12f));
    private static readonly Pose Y = new Pose(new Vector3(1.1f, 0.24f, -0.8f), Quaternion.Euler(-5f, 38f, 7f));

    [InitializeOnLoadMethod]
    private static void RunRequested()
    {
        if (File.Exists(Request)) EditorApplication.delayCall += Verify;
    }

    [MenuItem("Tools/MarkerBoard Calibration/Verify robust solver")]
    public static void Verify()
    {
        Directory.CreateDirectory(Path.GetDirectoryName(Output));
        File.Delete(Request);
        try
        {
            foreach (var count in new[] { 3, 5, 8, 11, 16, 40, 60 })
                CheckRecovery(Fixture(count), 0, "clean " + count);
            var noisy = Fixture(8);
            for (var i = 0; i < noisy.Length; i++)
            {
                var tracker = noisy[i].Tracker;
                tracker.position += new Vector3(Mathf.Sin(i), Mathf.Cos(i), Mathf.Sin(2 * i)) * 0.0005f;
                tracker.rotation *= Quaternion.Euler(0.03f * Mathf.Sin(i), 0.03f * Mathf.Cos(i), 0f);
                noisy[i] = new HmdVivePosePair(noisy[i].Head, tracker, i);
            }
            CheckRecovery(noisy, 0, "small measurement noise", 0.003f, 0.3f);
            var outliers = Fixture(10);
            Corrupt(outliers, 1);
            Corrupt(outliers, 6);
            CheckRecovery(outliers, 2, "two outliers");
            var forty = Fixture(40);
            for (var i = 0; i < 12; i++) Corrupt(forty, i * 3);
            var watch = System.Diagnostics.Stopwatch.StartNew();
            CheckRecovery(forty, 12, "40 poses with 12 outliers");
            watch.Stop();
            var fortyMilliseconds = watch.Elapsed.TotalMilliseconds;
            Require(!HmdViveHandEyeSolver.TrySolveRobust(Fixture(2), out _, out _, out _), "two poses rejected");
            var degenerate = Enumerable.Range(0, 10).Select(i => Pair(new Pose(Vector3.right * i * 0.01f,
                Quaternion.Euler(0f, i * 12f, 0f)), i)).ToArray();
            Require(!HmdViveHandEyeSolver.TrySolveRobust(degenerate, out _, out _, out _), "single-axis degeneracy rejected");
            var inconsistent = Fixture(10);
            for (var i = 0; i < inconsistent.Length; i++) Corrupt(inconsistent, i);
            Require(!HmdViveHandEyeSolver.TrySolveRobust(inconsistent, out _, out _, out _), "inconsistent data rejected");
            var split = Fixture(10);
            for (var i = 5; i < 10; i++)
            {
                var tracker = split[i].Tracker;
                tracker.position += new Vector3(0.8f, -0.5f, 0.3f);
                split[i] = new HmdVivePosePair(split[i].Head, tracker, i);
            }
            Require(!HmdViveHandEyeSolver.TrySolveRobust(split, out _, out _, out _), "50/50 incompatible calibrations rejected");
            var invalid = Fixture(5);
            invalid[0] = new HmdVivePosePair(new Pose(new Vector3(float.NaN, 0f, 0f), Quaternion.identity), Pose.identity, 0);
            Require(!HmdViveHandEyeSolver.TrySolveRobust(invalid, out _, out _, out _), "nonfinite input rejected");
            Require(!HmdViveHandEyeSolver.TrySolve(Fixture(11), out _, out var error) && error.Contains("12"),
                "legacy 12-pose gate unchanged");
            Require(HmdViveHandEyeSolver.TrySolve(Fixture(16), out var legacy, out _) && Near(legacy.HeadFromTracker, X),
                "legacy clean solve unchanged");
            File.WriteAllText(Output, "PASS robust solver: clean 3/5/8/11/16/40/60, noise, outliers, degeneracy, inconsistency, split consensus, finite input, legacy.\n" +
                $"40 poses / 12 outliers solve elapsed: {fortyMilliseconds:F2} ms.\nSynthetic only.\n");
            Debug.Log(File.ReadAllText(Output));
        }
        catch (Exception error)
        {
            File.WriteAllText(Output, "FAIL " + error);
            throw;
        }
    }

    private static HmdVivePosePair[] Fixture(int count) => Enumerable.Range(0, count)
        .Select(i => Pair(new Pose(new Vector3(Mathf.Sin(i * 0.47f) * 0.32f, 1.2f + Mathf.Cos(i * 0.31f) * 0.19f,
                0.8f + Mathf.Cos(i * 0.53f) * 0.27f), Quaternion.Euler(Mathf.Sin(i * 0.83f) * 42f,
                Mathf.Cos(i * 0.61f) * 57f, Mathf.Sin(i * 1.17f) * 36f)), i)).ToArray();

    private static HmdVivePosePair Pair(Pose a, int sequence) => new HmdVivePosePair(a,
        HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Compose(HmdViveHandEyeSolver.Inverse(Y), a), X), sequence);

    private static void Corrupt(HmdVivePosePair[] pairs, int index)
    {
        var tracker = pairs[index].Tracker;
        tracker.position += new Vector3(0.2f + index * 0.073f, Mathf.Sin(index * 2.1f) * 0.4f, -0.3f - index * 0.037f);
        tracker.rotation *= Quaternion.Euler(18f + index * 7f, -24f + index * 13f, index * 11f);
        pairs[index] = new HmdVivePosePair(pairs[index].Head, tracker, index);
    }

    private static void CheckRecovery(HmdVivePosePair[] pairs, int rejected, string label,
        float meters = 0.0001f, float degrees = 0.1f)
    {
        Require(HmdViveHandEyeSolver.TrySolveRobust(pairs, out var result, out var error, out var actualRejected), label + ": " + error);
        Require(actualRejected == rejected && Near(result.HeadFromTracker, X, meters, degrees) &&
            Near(result.QuestFromSteamVr, Y, meters, degrees), label + " known X/Y and rejected count");
    }

    private static bool Near(Pose actual, Pose expected, float meters = 0.0001f, float degrees = 0.1f) =>
        Vector3.Distance(actual.position, expected.position) < meters && Quaternion.Angle(actual.rotation, expected.rotation) < degrees;

    private static void Require(bool value, string label)
    {
        if (!value) throw new InvalidOperationException(label);
    }
}
