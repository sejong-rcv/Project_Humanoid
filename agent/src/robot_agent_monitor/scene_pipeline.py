"""Frame-at-a-time composition of identity tracking and advisory reasoning."""

from __future__ import annotations

from dataclasses import dataclass

from .scene_contracts import NumberedScene, SceneFrame
from .scene_identity import SceneIdentityTracker
from .scene_reasoner import SceneJudgment, SceneReasoner


@dataclass(frozen=True, slots=True)
class SceneCycle:
    scene: NumberedScene
    judgment: SceneJudgment


class RealtimeScenePipeline:
    """Stateful online pipeline; ``push`` consumes exactly one camera frame."""

    def __init__(
        self,
        tracker: SceneIdentityTracker,
        reasoner: SceneReasoner,
    ) -> None:
        self._tracker = tracker
        self._reasoner = reasoner
        self._processed_frame_count = 0

    @property
    def processed_frame_count(self) -> int:
        return self._processed_frame_count

    def push(self, frame: SceneFrame) -> SceneCycle:
        scene = self._tracker.update(frame)
        judgment = self._reasoner.judge(scene)
        self._processed_frame_count += 1
        return SceneCycle(scene=scene, judgment=judgment)
