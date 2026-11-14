using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using PassthroughCameraSamples.UMIRgbRecording;
using UnityEditor;
using UnityEngine;

public static partial class MarkerBoardCalibrationChecks
{
    [MenuItem("Tools/UMI RGB Recording/Verify Recording Queue")]
    public static void VerifyRgbQueue()
    {
        Report.Clear();
        s_failures = 0;
        Section("bounded queue retry and stop drain", CheckRgbQueue);
        System.IO.Directory.CreateDirectory("UmiRgbRecordingEvidence");
        System.IO.File.WriteAllText("UmiRgbRecordingEvidence/queue-results.txt", Report.ToString());
        Debug.Log(Report.ToString());
    }

    private static void CheckRgbQueue()
    {
        var buffer = new UmiRecordingFrameBuffer();
        using var encoder = new BlockingCollection<UmiRecordedFrame>(1);
        var at = DateTime.UnixEpoch.Ticks;
        var first = new UmiRecordedFrame(buffer.BeginCapture(), at, at + 10, new sbyte[] { 11 }, null);
        var second = new UmiRecordedFrame(buffer.BeginCapture(), at + 333330, at + 333340, new sbyte[] { 22 }, null);
        buffer.EndCapture(second);
        buffer.Flush(frame => encoder.TryAdd(frame));
        Require(encoder.Count == 0 && !buffer.IsDrained,
            "Out-of-order readback waits for the missing earlier frame");
        buffer.EndCapture(first);
        buffer.Flush(frame => encoder.TryAdd(frame));
        Require(ReferenceEquals(encoder.Take(), first) && !buffer.IsDrained,
            "A full encoder retains the next accepted frame after all GPU requests finish");
        buffer.Flush(frame => encoder.TryAdd(frame));
        var retried = encoder.Take();
        Require(ReferenceEquals(retried, second) && retried.CameraUtcTicks == at + 333330 &&
                retried.Rgba[0] == 22 && buffer.IsDrained,
            "Retry drains the original video/EE frame with its camera timestamp unchanged");

        var held = new List<UmiRecordedFrame>();
        for (var i = 0; i < 4; i++)
            held.Add(new UmiRecordedFrame(buffer.BeginCapture(), at + (i + 2) * 333330, at, new sbyte[4], null));
        buffer.EndCapture(held[1]);
        buffer.EndCapture(held[3]);
        Require(buffer.BeginCapture() == -1 && buffer.SkippedFrames == 1,
            "In-flight plus ready frames bound admission even when ready readbacks are out of order");
        buffer.EndCapture(held[0]);
        buffer.EndCapture(held[2]);
        var saved = new List<UmiRecordedFrame>();
        buffer.Flush(frame => { saved.Add(frame); return true; });
        Require(saved.SequenceEqual(held) && buffer.IsDrained && buffer.BeginCapture() == 6,
            "Stop drain preserves every admitted frame in order and skipped exposures consume no index");
        buffer.Abort();
        buffer.EndCapture(new UmiRecordedFrame(6, at, at, new sbyte[4], null));
        buffer.Flush(frame => { saved.Add(frame); return true; });
        Require(buffer.IsDrained && saved.Count == 4 && buffer.BeginCapture() == -1,
            "Terminal encoder/readback failure discards late callbacks and cannot strand an index gap");
    }
}
