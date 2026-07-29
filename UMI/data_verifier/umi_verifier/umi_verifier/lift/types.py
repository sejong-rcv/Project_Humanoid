"""lift add-on 데이터 타입 — 기존 types.py 무수정 확장."""
from dataclasses import dataclass

from umi_verifier.types import Pose, TrajectoryFrame


@dataclass
class HeadTrajectoryFrame(TrajectoryFrame):
    head_pose: Pose | None = None
