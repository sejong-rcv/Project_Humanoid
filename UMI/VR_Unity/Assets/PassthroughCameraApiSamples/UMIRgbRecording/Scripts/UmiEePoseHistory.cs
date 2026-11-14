using System;
using System.Collections.Generic;
using UnityEngine;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiEePoseSample
    {
        public long UtcTicks { get; }
        public long Sequence { get; }
        public Pose? Left { get; }
        public Pose? Right { get; }

        public UmiEePoseSample(long utcTicks, long sequence, Pose? left, Pose? right)
        {
            UtcTicks = utcTicks;
            Sequence = sequence;
            Left = left;
            Right = right;
        }
    }

    public sealed class UmiEePoseMatch
    {
        public Pose? Left { get; }
        public Pose? Right { get; }
        public long BeforeTicks { get; }
        public long AfterTicks { get; }
        public long BeforeSequence { get; }
        public long AfterSequence { get; }
        public double Fraction { get; }

        internal UmiEePoseMatch(UmiEePoseSample before, UmiEePoseSample after, double fraction)
        {
            BeforeTicks = before.UtcTicks;
            AfterTicks = after.UtcTicks;
            BeforeSequence = before.Sequence;
            AfterSequence = after.Sequence;
            Fraction = fraction;
            Left = Interpolate(before.Left, after.Left, (float)fraction);
            Right = Interpolate(before.Right, after.Right, (float)fraction);
        }

        private static Pose? Interpolate(Pose? a, Pose? b, float t) => a.HasValue && b.HasValue
            ? new Pose(Vector3.Lerp(a.Value.position, b.Value.position, t),
                Quaternion.Slerp(a.Value.rotation, b.Value.rotation, t))
            : null;
    }

    public sealed class UmiEePoseHistory
    {
        private const long MaximumGapTicks = TimeSpan.TicksPerMillisecond * 100;
        private readonly List<UmiEePoseSample> m_samples = new List<UmiEePoseSample>();

        public void Clear() => m_samples.Clear();

        public void Add(UmiEePoseSample sample)
        {
            if (m_samples.Count > 0 && sample.UtcTicks <= m_samples[m_samples.Count - 1].UtcTicks) return;
            m_samples.Add(sample);
            while (m_samples.Count > 2 && sample.UtcTicks - m_samples[0].UtcTicks > TimeSpan.TicksPerSecond * 2)
                m_samples.RemoveAt(0);
        }

        public UmiEePoseMatch Match(long cameraUtcTicks)
        {
            for (var i = 0; i < m_samples.Count; i++)
            {
                var a = m_samples[i];
                if (a.UtcTicks == cameraUtcTicks) return new UmiEePoseMatch(a, a, 0d);
                if (i + 1 >= m_samples.Count) break;
                var b = m_samples[i + 1];
                if (a.UtcTicks > cameraUtcTicks || b.UtcTicks < cameraUtcTicks) continue;
                if (b.UtcTicks - a.UtcTicks > MaximumGapTicks) return null;
                return new UmiEePoseMatch(a, b,
                    (cameraUtcTicks - a.UtcTicks) / (double)(b.UtcTicks - a.UtcTicks));
            }
            return null;
        }
    }
}
