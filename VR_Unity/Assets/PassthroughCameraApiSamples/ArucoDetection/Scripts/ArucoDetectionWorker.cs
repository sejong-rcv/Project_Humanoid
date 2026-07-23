// Copyright (c) Meta Platforms, Inc. and affiliates.

using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace PassthroughCameraSamples.ArucoDetection
{
    public static class ArucoDetectionCapture
    {
        public static bool IsTimestampStable(DateTime before, DateTime after)
        {
            return before == after;
        }
    }

    public enum ArucoDetectionJobKind
    {
        Normal,
        Save
    }

    public readonly struct ArucoDetectionCompleted<TResult>
    {
        public ArucoDetectionJobKind Kind { get; }
        public TResult Result { get; }
        public Exception Error { get; }
        public bool Succeeded => Error == null;

        internal ArucoDetectionCompleted(
            ArucoDetectionJobKind kind,
            TResult result,
            Exception error)
        {
            Kind = kind;
            Result = result;
            Error = error;
        }
    }

    public sealed class ArucoDetectionWorker<TInput, TResult> : IDisposable
    {
        private readonly object m_gate = new();
        private readonly Func<TInput, TResult> m_detect;
        private readonly Queue<ArucoDetectionCompleted<TResult>> m_completed = new();

        private bool m_disposed;
        private bool m_running;
        private bool m_hasPendingSave;
        private TInput m_pendingSave;

        public ArucoDetectionWorker(Func<TInput, TResult> detect)
        {
            m_detect = detect ?? throw new ArgumentNullException(nameof(detect));
        }

        public bool IsBusy
        {
            get
            {
                lock (m_gate)
                {
                    return m_running || m_hasPendingSave;
                }
            }
        }

        public bool HasPendingSave
        {
            get
            {
                lock (m_gate)
                {
                    return m_hasPendingSave;
                }
            }
        }

        public bool TrySubmitNormal(TInput input)
        {
            lock (m_gate)
            {
                if (m_disposed || m_running || m_hasPendingSave)
                {
                    return false;
                }

                m_running = true;
            }

            Start(ArucoDetectionJobKind.Normal, input);
            return true;
        }

        public bool TrySubmitSave(TInput input)
        {
            lock (m_gate)
            {
                if (m_disposed || m_hasPendingSave)
                {
                    return false;
                }

                if (m_running)
                {
                    m_pendingSave = input;
                    m_hasPendingSave = true;
                    return true;
                }

                m_running = true;
            }

            Start(ArucoDetectionJobKind.Save, input);
            return true;
        }

        public bool TryTakeCompleted(out ArucoDetectionCompleted<TResult> completed)
        {
            lock (m_gate)
            {
                if (m_disposed || m_completed.Count == 0)
                {
                    completed = default;
                    return false;
                }

                completed = m_completed.Dequeue();
                return true;
            }
        }

        public void Dispose()
        {
            lock (m_gate)
            {
                m_disposed = true;
                m_hasPendingSave = false;
                m_pendingSave = default;
                m_completed.Clear();
            }
        }

        private void Start(ArucoDetectionJobKind kind, TInput input)
        {
            _ = Task.Run(() =>
            {
                TResult result = default;
                Exception error = null;
                try
                {
                    result = m_detect(input);
                }
                catch (Exception exception)
                {
                    error = exception;
                }

                Complete(kind, result, error);
            });
        }

        private void Complete(
            ArucoDetectionJobKind kind,
            TResult result,
            Exception error)
        {
            var startSave = false;
            var saveInput = default(TInput);
            lock (m_gate)
            {
                m_running = false;
                if (m_disposed)
                {
                    return;
                }

                m_completed.Enqueue(new ArucoDetectionCompleted<TResult>(kind, result, error));
                if (m_hasPendingSave)
                {
                    saveInput = m_pendingSave;
                    m_pendingSave = default;
                    m_hasPendingSave = false;
                    m_running = true;
                    startSave = true;
                }
            }

            if (startSave)
            {
                Start(ArucoDetectionJobKind.Save, saveInput);
            }
        }
    }
}
