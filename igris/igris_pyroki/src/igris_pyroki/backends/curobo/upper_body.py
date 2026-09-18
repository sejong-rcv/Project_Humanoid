"""Three-pose IGRIS contract over cuRobo's configurable upper-body solver."""
from dataclasses import dataclass, replace
import math
import threading
import time

import numpy as np

from igris_ik.ik_config import IKConfig
from igris_ik.geometry import UpperBodyTargets
from igris_pyroki import RobotConfiguration, UpperBodyPoses
from igris_pyroki._rigid import quaternion_angle
from . import _types as convert
from .solver import HandIK


@dataclass(frozen=True)
class UpperBodySolverConfig(IKConfig):
    max_torso_position_error_m: float = .008
    max_torso_orientation_error_rad: float = .08

    def __post_init__(self):
        super().__post_init__()
        for value in (self.max_torso_position_error_m, self.max_torso_orientation_error_rad):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("torso residual limits must be finite and positive")


class UpperBodyIK:
    def __init__(self, config=None):
        from igris_ik.ik import UpperBodyIK as NativeIK
        config = config or UpperBodySolverConfig()
        if not isinstance(config, UpperBodySolverConfig) or config.neck_mode != "fixed" or config.third_keypoint != "torso":
            raise ValueError("use UpperBodySolverConfig with fixed neck and torso keypoint")
        self.native = NativeIK(config, tool_frames=("l_hand_root", "r_hand_root"))
        self.config = config
        self.sdk_limits = self.native.model.full_joint_limits()
        self._lock = threading.RLock()

    def default_configuration(self):
        return RobotConfiguration(self.native.default_configuration().q_sdk)

    def reset(self, q_sdk=None):
        with self._lock:
            if q_sdk is not None:
                self.native.lock_to(convert.configuration(q_sdk))
            self.native.reset()

    def warmup(self, q_sdk):
        with self._lock:
            q = convert.configuration(q_sdk)
            self.native.lock_to(q)
            self.native.warmup(q)

    def forward(self, q_sdk):
        with self._lock, self.native._lock:
            fk = self.native.model.forward_full(convert.configuration(q_sdk).q_sdk)
            from igris_pyroki import Pose
            return UpperBodyPoses(Pose(*fk["torso"]), Pose(*fk["l_hand_root"]), Pose(*fk["r_hand_root"]))

    minimum_self_collision_distance = HandIK.minimum_self_collision_distance

    def _targets(self, targets):
        if not isinstance(targets, UpperBodyPoses):
            raise ValueError("targets must be UpperBodyPoses in the hand-root frames")
        return UpperBodyTargets(convert.pose(targets.left), convert.pose(targets.right),
                                torso=convert.pose(targets.torso))

    def _result(self, raw, targets):
        actual = self.forward(raw.configuration)
        torso_p = float(np.linalg.norm(actual.torso.position - targets.torso.position))
        torso_o = quaternion_angle(actual.torso.wxyz, targets.torso.wxyz)
        reasons = list(raw.reasons)
        if torso_p > self.config.max_torso_position_error_m:
            reasons.append("torso_position_residual")
        if torso_o > self.config.max_torso_orientation_error_rad:
            reasons.append("torso_orientation_residual")
        d = raw.diagnostics
        diagnostics = convert.CuroboUpperDiagnostics(d.solve_time_s, torso_p, torso_o,
            d.left_position_error_m, d.right_position_error_m,
            d.left_orientation_error_rad, d.right_orientation_error_rad,
            self.minimum_self_collision_distance(raw.configuration), d.used_global)
        return convert.CuroboUpperResult(RobotConfiguration(raw.q_sdk), raw.success and raw.feasible and not reasons,
            raw.collision_free, tuple(dict.fromkeys(reasons)), diagnostics, raw.constraints_satisfied)

    def arm_landmarks(self, q_sdk):
        with self._lock:
            q = convert.configuration(q_sdk)
            self.native.lock_to(q, preserve_warm_start=True)
            return self.native.arm_landmarks(q)

    def solve(self, q_sdk, targets, *, elbow_targets=None):
        started = time.perf_counter()
        native_targets = self._targets(targets)
        with self._lock:
            q = convert.configuration(q_sdk)
            # Pass-through values alone do not update cuRobo's locked transforms.
            self.native.lock_to(q, preserve_warm_start=True)
            result = self._result(self.native.solve(q, native_targets, elbow_targets=elbow_targets), targets)
            return replace(result, diagnostics=replace(result.diagnostics, solve_time_s=time.perf_counter()-started))


class RealtimeUpperBodyIK(UpperBodyIK):
    def __init__(self, config=None):
        super().__init__(replace(config or UpperBodySolverConfig(), recovery_after_frames=0))

    def _prime(self, q_sdk):
        q = convert.configuration(q_sdk)
        self.native.lock_to(q, preserve_warm_start=True)
        checked = self.native.check_configuration(q, self._targets(self.forward(q)), update_warm_start=True)
        if not checked.success:
            raise ValueError("invalid initial configuration: " + ",".join(checked.reasons))

    def warmup(self, q_sdk):
        with self._lock:
            super().warmup(q_sdk)
            self._prime(q_sdk)

    def reset(self, q_sdk=None):
        with self._lock:
            super().reset(q_sdk)
            self._prime(self.default_configuration() if q_sdk is None else q_sdk)

    def solve(self, q_sdk, targets, *, elbow_targets=None):
        started = time.perf_counter()
        with self._lock, self.native._lock:
            if self.native._prev_solution is None:
                self._prime(q_sdk)
            warm = self.native.warm_start()
            accepted = False
            try:
                result = super().solve(q_sdk, targets, elbow_targets=elbow_targets)
                if result.diagnostics.used_global:
                    result = replace(result, success=False, reasons=(*result.reasons, "solver_recovery"))
                if result.success:
                    # Separated-waist yaw is prescribed outside the optimizer's
                    # active joints. The native motion gate covers it as well.
                    motion = self.native.check_motion(convert.configuration(q_sdk),
                        convert.configuration(result.configuration), self._targets(targets))
                    result = replace(result, success=motion.success,
                        collision_free=result.collision_free and motion.collision_free,
                        constraints_satisfied=result.constraints_satisfied and motion.constraints_satisfied,
                        reasons=tuple(dict.fromkeys((*result.reasons, *motion.reasons))))
                accepted = result.success
            finally:
                if not accepted:
                    self.native.restore_warm_start(warm)
            return replace(result, diagnostics=replace(result.diagnostics, solve_time_s=time.perf_counter()-started))
