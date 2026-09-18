"""Hand-root IK adapters; numerical optimization stays in igris_ik.hand_ik."""
from dataclasses import dataclass, replace
import math
import threading
import time

import numpy as np

from igris_ik.hand_ik import HandIKConfig
from igris_pyroki import PoseDelta, RobotConfiguration
from igris_pyroki.solver_interfaces import BimanualSolver, RealtimeBimanualSolver
from . import _types as convert

SolverConfig = HandIKConfig


@dataclass(frozen=True)
class CollisionPathCheck:
    collision_free: bool
    min_collision_distance_m: float
    checked_samples: int
    first_blocked_fraction: float | None
    last_safe_configuration: RobotConfiguration


class HandIK:
    """Convert IGRIS values at the boundary; ``native`` owns the CUDA solver."""
    native_name = "HandIK"

    def __init__(self, config=None):
        from igris_ik import hand_ik
        self.native = getattr(hand_ik, self.native_name)(config or HandIKConfig())
        self.config = self.native.config
        self.sdk_limits = self.native.sdk_limits
        self._lock = threading.RLock()

    def default_configuration(self):
        return RobotConfiguration(self.native.default_configuration().q_sdk)

    def reset(self, q_sdk=None):
        with self._lock:
            q = None if q_sdk is None else convert.configuration(q_sdk)
            self.native.reset(q)
            # PyRoki reset(q) anchors continuation at q. Preserve this behavior
            # with cuRobo's validated local seed; invalid seeds remain unprimed.
            if q is not None and not self.native.constraint_reasons(q):
                self.native.prime(q)

    def prime(self, q_sdk):
        with self._lock:
            self.native.prime(convert.configuration(q_sdk))

    def warmup(self, q_sdk):
        with self._lock:
            self.native.warmup(convert.configuration(q_sdk))

    def forward(self, q_sdk):
        with self._lock:
            return convert.public_hands(self.native.forward(convert.configuration(q_sdk)))

    def forward_upper_body(self, q_sdk):
        with self._lock:
            return convert.public_upper(self.native.forward_upper_body(convert.configuration(q_sdk)))

    def constraint_reasons(self, q_sdk):
        with self._lock:
            return self.native.constraint_reasons(convert.configuration(q_sdk))

    def minimum_self_collision_distance(self, q_sdk):
        """Signed sphere surface clearance using cuRobo's actual enabled pairs.

        The reported distance excludes padding. constraint_reasons separately
        enforces cuRobo's configured padding and coupled vendor joint limits.
        """
        import torch
        from curobo.types import JointState
        with self._lock, self.native._lock:
            model = self.native.model
            kin = model._all_joints_kinematics()
            q = convert.configuration(q_sdk).q_sdk + model._joint_offsets
            state = JointState.from_position(torch.as_tensor(q[model._full_order],
                dtype=torch.float32, device=model.device_cfg.device).view(1, -1),
                joint_names=kin.joint_names)
            spheres = kin.compute_kinematics(state).get_link_spheres().reshape(-1, 4)
            pairs = kin.get_self_collision_config().collision_pairs.long()
            a, b = spheres[pairs[:, 0]], spheres[pairs[:, 1]]
            valid = (a[:, 3] > 0) & (b[:, 3] > 0)
            distances = torch.linalg.vector_norm(a[:, :3] - b[:, :3], dim=-1) - a[:, 3] - b[:, 3]
            return float(distances[valid].min().item()) if bool(valid.any()) else math.inf

    def check_self_collision_path(self, start_q_sdk, end_q_sdk, *,
                                  max_joint_step_rad=math.radians(.5), clearance_m=None):
        step = float(max_joint_step_rad)
        clearance = self.config.self_collision_buffer_m if clearance_m is None else float(clearance_m)
        if not math.isfinite(step) or step <= 0:
            raise ValueError("max_joint_step_rad must be finite and positive")
        if not math.isfinite(clearance) or clearance < 0:
            raise ValueError("clearance_m must be finite and non-negative")
        start, end = convert.configuration(start_q_sdk), convert.configuration(end_q_sdk)
        delta = end.q_sdk - start.q_sdk
        count = max(1, math.ceil(np.max(np.abs(delta)) / step))
        last_safe, minimum = RobotConfiguration(start.q_sdk), math.inf
        with self._lock:
            for index, fraction in enumerate(np.linspace(0, 1, count + 1)):
                q = RobotConfiguration(start.q_sdk + fraction * delta)
                distance = self.minimum_self_collision_distance(q)
                if not math.isfinite(distance) and distance != math.inf:
                    raise ValueError("non-finite collision distance")
                minimum = min(minimum, distance)
                if distance < clearance or self.constraint_reasons(q):
                    return CollisionPathCheck(False, minimum, index + 1, float(fraction), last_safe)
                last_safe = q
        return CollisionPathCheck(True, minimum, count + 1, None, last_safe)

    def solve(self, q_sdk, left, right):
        started = time.perf_counter()
        with self._lock:
            raw = self.native.solve(convert.configuration(q_sdk), convert.pose(left), convert.pose(right))
            raw = self._checked(raw)
            result = convert.result(raw, self.minimum_self_collision_distance(raw.configuration))
            return replace(result, diagnostics=replace(result.diagnostics, solve_time_s=time.perf_counter()-started))

    def _checked(self, raw):
        """Some native specializations recompute success from pose residuals.

        Re-evaluate the returned joints before exposing a pipeline candidate.
        """
        reasons = self.native.constraint_reasons(raw.configuration)
        return replace(raw, success=raw.success and not reasons,
            collision_free=raw.collision_free and not any("collision" in r for r in reasons),
            constraints_satisfied=raw.constraints_satisfied and not reasons,
            reasons=tuple(dict.fromkeys((*raw.reasons, *reasons))))

    def solve_delta(self, q_sdk, left_delta, right_delta, *, reference):
        if reference not in ("current", "default"):
            raise ValueError("reference must be current or default")
        if not isinstance(left_delta, PoseDelta) or not isinstance(right_delta, PoseDelta):
            raise ValueError("deltas must be PoseDelta values")
        with self._lock:
            base = self.forward(q_sdk if reference == "current" else self.default_configuration())
            return self.solve(q_sdk, left_delta.apply(base.left), right_delta.apply(base.right))


class BimanualIK(HandIK, BimanualSolver):
    native_name = "BimanualIK"

    def __init__(self, config=None):
        config = config or HandIKConfig()
        if not isinstance(config, HandIKConfig) or config.joint_set != "arms":
            raise ValueError("BimanualIK requires an arms-only HandIKConfig")
        super().__init__(config)


class RealtimeBimanualIK(BimanualIK, RealtimeBimanualSolver):
    def __init__(self, config=None):
        # Recovery can launch a global search. A streaming solver must reject
        # that branch and preserve the native per-cycle velocity bounds.
        super().__init__(replace(config or HandIKConfig(), recovery_after_frames=0,
                                 velocity_bounded_local=True))

    def warmup(self, q_sdk):
        with self._lock:
            super().warmup(q_sdk)
            self.prime(q_sdk)

    def solve(self, q_sdk, left, right):
        started = time.perf_counter()
        with self._lock, self.native._lock:
            q = convert.configuration(q_sdk)
            self.native._ensure_lock(q.q_sdk)
            if self.native._prev_solution is None:
                self.native.prime(q)
            warm = (self.native._prev_solution, self.native._prev_velocity, self.native._local_failures)
            accepted = False
            try:
                result = super().solve(q, left, right)
                if result.diagnostics.used_global:
                    result = replace(result, success=False, reasons=(*result.reasons, "solver_recovery"))
                accepted = result.success
            finally:
                if not accepted:
                    self.native._prev_solution, self.native._prev_velocity, self.native._local_failures = warm
            return replace(result, diagnostics=replace(result.diagnostics, solve_time_s=time.perf_counter()-started))
