using System;
using System.Collections.Generic;

namespace PassthroughCameraSamples.UMIRgbRecording
{
    public sealed class UmiRecordingFrameBuffer
    {
        private readonly SortedDictionary<int, UmiRecordedFrame> m_completed = new SortedDictionary<int, UmiRecordedFrame>();
        private int m_issued;
        private int m_nextQueued;
        private bool m_aborted;
        public int PendingCount { get; private set; }
        public int SkippedFrames { get; private set; }
        public bool IsDrained => PendingCount == 0 && m_completed.Count == 0;

        public int BeginCapture()
        {
            if (m_aborted) return -1;
            if (PendingCount + m_completed.Count >= 4) { SkippedFrames++; return -1; }
            PendingCount++;
            return m_issued++;
        }

        public void EndCapture(UmiRecordedFrame frame)
        {
            PendingCount--;
            if (!m_aborted && frame != null) m_completed.Add(frame.Index, frame);
        }

        public void Flush(Func<UmiRecordedFrame, bool> tryWrite)
        {
            while (m_completed.TryGetValue(m_nextQueued, out var frame))
            {
                if (!tryWrite(frame)) return;
                m_completed.Remove(m_nextQueued++);
            }
        }

        public void Abort()
        {
            m_aborted = true;
            m_completed.Clear();
        }
    }
}
