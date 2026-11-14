namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingFrameClock
    {
        private readonly long m_startedUtcTicks;
        private long m_lastCameraTicks;
        private double m_lastObservedAt;

        public UmiRecordingFrameClock(long startedUtcTicks, double now)
        {
            m_startedUtcTicks = startedUtcTicks;
            m_lastObservedAt = now;
        }

        public bool TryAccept(long cameraUtcTicks, double now)
        {
            if (cameraUtcTicks < m_startedUtcTicks || cameraUtcTicks <= m_lastCameraTicks) return false;
            m_lastCameraTicks = cameraUtcTicks;
            m_lastObservedAt = now;
            return true;
        }

        public bool IsStalled(double now) => now - m_lastObservedAt >= 1d;
    }
}
