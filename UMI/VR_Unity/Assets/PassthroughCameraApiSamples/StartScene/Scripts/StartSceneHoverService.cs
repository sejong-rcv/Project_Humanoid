// Copyright (c) Meta Platforms, Inc. and affiliates.

using UnityEngine;

namespace PassthroughCameraSamples.StartScene
{
    internal sealed class StartSceneHoverService
    {
        private readonly float m_activationSeconds;
        private int? m_sceneIndex;
        private float m_hoverStartedAt;
        private bool m_loadRequested;

        public StartSceneHoverService(float activationSeconds)
        {
            m_activationSeconds = Mathf.Max(0f, activationSeconds);
        }

        public StartSceneHoverUpdate Poll(int? sceneIndex, float unscaledTime, bool allowDwell = true)
        {
            var targetChanged = m_sceneIndex != sceneIndex;
            if (!sceneIndex.HasValue)
            {
                m_sceneIndex = null;
                m_hoverStartedAt = unscaledTime;
                m_loadRequested = false;
                return new StartSceneHoverUpdate(
                    null,
                    0f,
                    m_activationSeconds,
                    targetChanged,
                    false);
            }

            if (targetChanged)
            {
                m_sceneIndex = sceneIndex;
                m_hoverStartedAt = unscaledTime;
                m_loadRequested = false;
            }

            var elapsed = Mathf.Max(0f, unscaledTime - m_hoverStartedAt);
            var remaining = Mathf.Max(0f, m_activationSeconds - elapsed);
            var activated = allowDwell && !m_loadRequested && elapsed >= m_activationSeconds;
            if (activated)
            {
                m_loadRequested = true;
            }

            return new StartSceneHoverUpdate(
                m_sceneIndex,
                elapsed,
                remaining,
                targetChanged,
                activated);
        }

        public void Reset()
        {
            m_sceneIndex = null;
            m_hoverStartedAt = 0f;
            m_loadRequested = false;
        }
    }

    public readonly struct StartSceneHoverUpdate
    {
        public readonly int? sceneIndex;
        public readonly float elapsed;
        public readonly float remaining;
        public readonly bool targetChanged;
        public readonly bool activated;

        public StartSceneHoverUpdate(
            int? sceneIndex,
            float elapsed,
            float remaining,
            bool targetChanged,
            bool activated)
        {
            this.sceneIndex = sceneIndex;
            this.elapsed = elapsed;
            this.remaining = remaining;
            this.targetChanged = targetChanged;
            this.activated = activated;
        }
    }
}
