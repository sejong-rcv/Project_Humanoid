"""Wrap cuRobo's profile, moveJ and moveL planner without copying its algorithms."""
from dataclasses import dataclass, fields, MISSING
import math

from igris_ik.robot import trajectory as native_trajectory
from igris_ik.robot import trajectory_planner as native_planner
from igris_pyroki.robot import trajectory
from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory, PlannedArmTrajectory, PlanFailure
from .. import _types as convert
from ..solver import BimanualIK


@dataclass(frozen=True)
class TrajectoryLimits(trajectory.TrajectoryLimits):
    smoothing_window_s: float = .05

    def __post_init__(self):
        super().__post_init__()
        value = float(self.smoothing_window_s)
        if not math.isfinite(value) or value < 0:
            raise ValueError("smoothing_window_s must be finite and nonnegative")
        object.__setattr__(self, "smoothing_window_s", value)


def _limits(value):
    if not isinstance(value, trajectory.TrajectoryLimits):
        raise ValueError("limits must be an igris_pyroki TrajectoryLimits")
    return record(value, native_trajectory.TrajectoryLimits)


def record(value, cls):
    # New native-only fields (for example smoothing_window_s) keep their native
    # defaults. Missing required fields still raise instead of inventing values.
    return cls(**{f.name: getattr(value, f.name) for f in fields(cls)
                  if hasattr(value, f.name) or f.default is MISSING})


class _Workspace:
    def __init__(self, workspace):
        self.workspace = workspace

    def check(self, left, right):
        return self.workspace.check(convert.public_pose(left), convert.public_pose(right))


class BimanualTrajectoryPlanner:
    def __init__(self, ik, workspace):
        if not isinstance(ik, BimanualIK):
            raise ValueError("use a cuRobo BimanualIK for cuRobo trajectory planning")
        self.ik = ik
        self.native = native_planner.BimanualTrajectoryPlanner(ik.native, _Workspace(workspace))

    def _call(self, method, *args, **kwargs):
        with self.ik._lock:
            try:
                value = getattr(self.native, method)(*args, **kwargs)
            except native_planner.PlanFailure as exc:
                raise PlanFailure(exc.sample_index, exc.reasons) from exc
            if isinstance(value, native_planner.ArmJointTrajectory):
                return record(value, ArmJointTrajectory)
            samples = tuple(trajectory.BimanualPoseSample(s.time_s,
                convert.public_pose(s.left), convert.public_pose(s.right)) for s in value.pose_trajectory.samples)
            poses = trajectory.BimanualPoseTrajectory(value.pose_trajectory.rate_hz, samples)
            minimum = min(self.ik.minimum_self_collision_distance(q) for q in value.command.full_q)
            return PlannedArmTrajectory(poses, record(value.command, ArmJointTrajectory),
                value.max_position_residual_m, value.max_orientation_residual_rad, minimum, value.time_scale)

    def plan(self, capture, capture_hands, spec, limits, *, rate_hz=100., progress=None):
        if not isinstance(spec, trajectory.ProfileSpec) or not isinstance(limits, trajectory.TrajectoryLimits):
            raise ValueError("spec and limits must use igris_pyroki.robot.trajectory records")
        return self._call("plan", convert.configuration(capture), convert.hands(capture_hands),
            record(spec, native_trajectory.ProfileSpec), _limits(limits),
            rate_hz=rate_hz, progress=progress)

    def plan_move_j(self, capture, goals, *, duration_s, limits=trajectory.TrajectoryLimits(), rate_hz=100.):
        return self._call("plan_move_j", convert.configuration(capture), goals, duration_s=duration_s,
            limits=_limits(limits), rate_hz=rate_hz)

    def plan_move_l(self, capture, *, left=None, right=None, duration_s,
                    limits=trajectory.TrajectoryLimits(), rate_hz=100.):
        return self._call("plan_move_l", convert.configuration(capture),
            left=None if left is None else convert.pose(left), right=None if right is None else convert.pose(right),
            duration_s=duration_s, limits=_limits(limits), rate_hz=rate_hz)

    def validate_joint_path(self, full_q):
        try:
            with self.ik._lock:
                self.native.validate_joint_path(full_q)
        except native_planner.PlanFailure as exc:
            raise PlanFailure(exc.sample_index, exc.reasons) from exc
