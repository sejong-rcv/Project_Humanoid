using System.Collections.Concurrent;
using System.Threading;
using PassthroughCameraSamples.ArucoDetection;

var failures = new ConcurrentQueue<string>();

await Run("busy worker skips a second normal job", async () =>
{
    using var release = new ManualResetEventSlim();
    using var started = new ManualResetEventSlim();
    using var worker = new ArucoDetectionWorker<int, int>(input =>
    {
        started.Set();
        release.Wait();
        return input * 10;
    });

    Assert(worker.TrySubmitNormal(1), "first normal job was rejected");
    Assert(started.Wait(TimeSpan.FromSeconds(2)), "first normal job did not start");
    Assert(!worker.TrySubmitNormal(2), "busy worker accepted a second normal job");
    release.Set();
    await WaitUntil(() => worker.TryTakeCompleted(out _));
});

await Run("save job is preserved behind the active normal job", async () =>
{
    using var release = new ManualResetEventSlim();
    using var started = new ManualResetEventSlim();
    using var worker = new ArucoDetectionWorker<int, int>(input =>
    {
        if (input == 1)
        {
            started.Set();
            release.Wait();
        }

        return input * 10;
    });

    Assert(worker.TrySubmitNormal(1), "normal job was rejected");
    Assert(started.Wait(TimeSpan.FromSeconds(2)), "normal job did not start");
    Assert(worker.TrySubmitSave(7), "save job was rejected");
    Assert(!worker.TrySubmitSave(8), "pending save job was replaceable");
    Assert(!worker.TrySubmitNormal(2), "normal job was accepted while save was pending");
    release.Set();

    var completions = new List<ArucoDetectionCompleted<int>>();
    await WaitUntil(() =>
    {
        while (worker.TryTakeCompleted(out var completed))
        {
            completions.Add(completed);
        }

        return completions.Count == 2;
    });

    Assert(completions[0].Kind == ArucoDetectionJobKind.Normal, "normal completion order changed");
    Assert(completions[0].Result == 10, "normal result changed");
    Assert(completions[1].Kind == ArucoDetectionJobKind.Save, "save completion was not prioritized");
    Assert(completions[1].Result == 70, "save input was replaced");
});

await Run("dispose rejects work and discards late completion", async () =>
{
    using var release = new ManualResetEventSlim();
    using var started = new ManualResetEventSlim();
    var worker = new ArucoDetectionWorker<int, int>(input =>
    {
        started.Set();
        release.Wait();
        return input;
    });

    Assert(worker.TrySubmitNormal(1), "normal job was rejected");
    Assert(started.Wait(TimeSpan.FromSeconds(2)), "normal job did not start");
    worker.Dispose();
    Assert(!worker.TrySubmitNormal(2), "disposed worker accepted normal work");
    Assert(!worker.TrySubmitSave(3), "disposed worker accepted save work");
    release.Set();
    await Task.Delay(100);
    Assert(!worker.TryTakeCompleted(out _), "disposed worker exposed a late result");
});

await Run("capture timestamp must remain unchanged", () =>
{
    var timestamp = DateTime.UtcNow;
    Assert(
        ArucoDetectionCapture.IsTimestampStable(timestamp, timestamp),
        "identical timestamps were rejected");
    Assert(
        !ArucoDetectionCapture.IsTimestampStable(timestamp, timestamp.AddTicks(1)),
        "changed timestamp was accepted");
    return Task.CompletedTask;
});

if (!failures.IsEmpty)
{
    foreach (var failure in failures)
    {
        Console.Error.WriteLine(failure);
    }

    return 1;
}

Console.WriteLine("PASS: 4 ArucoDetectionWorker contract tests");
return 0;

async Task Run(string name, Func<Task> test)
{
    try
    {
        await test();
    }
    catch (Exception exception)
    {
        failures.Enqueue($"FAIL: {name}: {exception.Message}");
    }
}

static void Assert(bool condition, string message)
{
    if (!condition)
    {
        throw new InvalidOperationException(message);
    }
}

static async Task WaitUntil(Func<bool> condition)
{
    var deadline = DateTime.UtcNow + TimeSpan.FromSeconds(3);
    while (!condition())
    {
        if (DateTime.UtcNow >= deadline)
        {
            throw new TimeoutException("condition timed out");
        }

        await Task.Delay(10);
    }
}
