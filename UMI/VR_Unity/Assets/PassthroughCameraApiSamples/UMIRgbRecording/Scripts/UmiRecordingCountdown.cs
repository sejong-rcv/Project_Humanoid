using System;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingCountdown
    {
        private double? m_startAt;
        public bool IsPending => m_startAt.HasValue;
        public void Begin(double now) => m_startAt = now + 3d;
        public void Cancel() => m_startAt = null;
        public int Remaining(double now) => m_startAt.HasValue
            ? Math.Max(0, (int)Math.Ceiling(m_startAt.Value - now)) : 0;

        public bool TakeStart(double now)
        {
            if (!m_startAt.HasValue || now < m_startAt.Value) return false;
            m_startAt = null;
            return true;
        }
    }
}
