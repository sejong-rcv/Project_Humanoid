from __future__ import annotations
from dataclasses import dataclass, field, asdict
import numpy as np

JOINT_ORDER = [f"arm_l_joint{i}" for i in range(1, 8)] + [f"arm_r_joint{i}" for i in range(1, 8)]

FAIL_CODES = ["DATA_GLITCH", "REACH_FAIL", "JOINT_LIMIT", "SELF_COLLISION",
              "WORLD_COLLISION", "TRACKING_DIVERGE", "GRASP_FAIL", "DROP",
              "PLACE_MISS", "SIM_UNSTABLE"]

@dataclass
class Pose:
    pos: np.ndarray   # (3,)
    quat: np.ndarray  # (4,) wxyz

    def to_array7(self) -> np.ndarray:
        return np.concatenate([self.pos, self.quat]).astype(np.float64)

    @staticmethod
    def from_array7(a) -> "Pose":
        a = np.asarray(a, dtype=np.float64)
        return Pose(pos=a[:3].copy(), quat=a[3:7].copy())

@dataclass
class TrajectoryFrame:
    t: float
    left_pose: Pose
    right_pose: Pose
    left_grip: float | None = None
    right_grip: float | None = None

@dataclass
class EpisodeMeta:
    episode_id: str
    num_frames: int
    fps: float

@dataclass
class IKFrameResult:
    success: bool
    q: np.ndarray          # (14,) JOINT_ORDER 순
    pos_err: float
    rot_err: float
    self_collision: bool = False
    world_collision: bool = False

@dataclass
class StepSnapshot:
    t: float
    cmd_left: Pose
    cmd_right: Pose
    meas_left: Pose
    meas_right: Pose
    joint_pos: np.ndarray  # (14,)
    box_front_pose: Pose
    box_front_linvel: np.ndarray  # (3,)
    box_rear_pose: Pose
    left_pad_contact: bool
    right_pad_contact: bool
    front_on_table: bool
    front_on_rear: bool

@dataclass
class TierResult:
    tier: int
    passed: bool
    fail_codes: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    frame_flags: dict = field(default_factory=dict)   # code -> [frame_idx]

@dataclass
class EpisodeVerdict:
    episode_id: str
    passed: bool
    fail_codes: list[str] = field(default_factory=list)
    tiers: list[TierResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d
