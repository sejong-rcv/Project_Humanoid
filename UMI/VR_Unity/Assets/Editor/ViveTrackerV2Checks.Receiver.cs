using System;
using System.Threading;
using NetMQ;
using NetMQ.Sockets;
using Newtonsoft.Json.Linq;
using PassthroughCameraSamples.DataCollection;

public static partial class ViveTrackerV2Checks
{
    private static void CheckReceiver()
    {
        using var publisher = new PublisherSocket();
        publisher.Options.Linger = TimeSpan.Zero;
        var port = publisher.BindRandomPort("tcp://127.0.0.1");
        using var receiver = new ViveTrackerStatusReceiver("tcp://127.0.0.1:" + port, 0.15d);
        receiver.Start();
        var packet = Packet();
        SendAndAwait(publisher, receiver, packet);
        packet = Packet("REPLACEMENT-ANKER");
        packet["sequence"] = 0;
        SendAndAwait(publisher, receiver, packet);
        Require(receiver.TryGetLatestFrame(out var changed) && changed.SteamVrPoses.ContainsKey("REPLACEMENT-ANKER"),
            "Receiver accepts sequence reset when reference origin changes in the same stream");
        packet["sequence"] = 1;
        packet["trackers"]["V2-UMI"] = new JObject { ["role"] = "RightUMI", ["state"] = "INVALID" };
        SendAndAwait(publisher, receiver, packet);
        Require(receiver.TryGetLatestFrame(out var invalid) && !invalid.SteamVrPoses.ContainsKey("V2-UMI"),
            "Real NetMQ receiver removes invalid v2 poses");
        SendAndAwait(publisher, receiver, AbsolutePacket(new UnityEngine.Pose(UnityEngine.Vector3.one,
            UnityEngine.Quaternion.identity), 0));
        Require(receiver.TryGetLatestFrame(out var absolute) && !absolute.IsRelative && absolute.Sequence == 0,
            "Receiver accepts a relative-to-absolute mode change and sequence reset within one stream");
        Require(SpinWait.SpinUntil(() => !receiver.TryGetLatestFrame(out _), 2000),
            "Real NetMQ receiver expires stale v2 data");
    }

    private static void SendAndAwait(PublisherSocket publisher, ViveTrackerStatusReceiver receiver, JObject packet)
    {
        var expected = Parse(packet);
        Require(SpinWait.SpinUntil(() =>
        {
            publisher.SendMoreFrame("vive.trackers").SendFrame(packet.ToString());
            return receiver.TryGetLatestFrame(out var frame) && frame.Sequence == expected.Sequence &&
                frame.StreamId == expected.StreamId && frame.Origin == expected.Origin;
        }, 3000), "Receive v2 multipart packet: " + expected.Origin + " seq=" + expected.Sequence);
    }

    private static void CheckLiveReceiver()
    {
        using var receiver = new ViveTrackerStatusReceiver("tcp://223.195.39.191:5555", 0.15d);
        receiver.Start();
        if (!SpinWait.SpinUntil(() => receiver.ReceivedFrames >= 120 && receiver.TryGetLatestFrame(out _), 6000))
        {
            Report.AppendLine("NOT VERIFIED: live sender unavailable. " + receiver.GetStatusText(true));
            return;
        }
        Require(receiver.TryGetLatestFrame(out var frame), "Unity NetMQ receiver accepts live VIVE stream");
        Report.AppendLine("LIVE ORIGIN " + frame.Origin);
        Report.AppendLine("LIVE " + receiver.GetStatusText(true));
    }
}
