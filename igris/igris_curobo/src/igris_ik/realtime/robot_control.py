"""Two-arm command state machine: hold snapshot, slewed IK follow, gain ramps, safety gates.

GUI-free core of ``igris-robot-monitor`` (design spec section 3). The tool never touches the
robot's control mode; every safety action lands in the same place -- ``ARMED(hold)`` with the
arm targets frozen at the **last commanded** values, so a trip cannot snap the arms back to
wherever the measurement happens to be.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from types import MappingProxyType

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES, UPPER_BODY_SDK_INDICES, WAIST_SDK_INDICES, URDF_JOINT_NAMES
from igris_ik.realtime.robot_io import (
    JOINT_COUNT,
    KINEMATIC_MODE_COUNT,
    RobotCommand,
    RobotState,
)

VENDOR_HOLD_KP = np.asarray([
    121.51457, 660.634418, 230.579719,
    118.435253, 122.136354, 121.51457, 118.435253, 93.373568, 77.634366,
    118.435253, 122.136354, 121.51457, 118.435253, 93.373568, 77.634366,
    121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0,
    121.51457, 121.51457, 121.51457, 121.51457, 30.0, 30.0, 30.0,
    0.0, 0.0,
])
VENDOR_HOLD_KD = np.asarray([
    6.077864, 34.67, 12.1,
    15.079645, 10.367256, 6.077864, 15.079645, 14.863025, 12.355893,
    15.079645, 10.367256, 6.077864, 15.079645, 14.863025, 12.355893,
    6.077864, 6.077864, 6.077864, 6.077864, 3.0, 3.0, 3.0,
    6.077864, 6.077864, 6.077864, 6.077864, 3.0, 3.0, 3.0,
    0.0, 0.0,
])
VENDOR_HOLD_KP.setflags(write=False)
VENDOR_HOLD_KD.setflags(write=False)

ARM_GROUPS = {"shoulder": [15, 16, 17, 22, 23, 24], "elbow": [18, 25], "wrist": [19, 20, 21, 26, 27, 28]}
ARM_GAIN_INIT = {"shoulder": (121.51457, 6.077864), "elbow": (121.51457, 6.077864), "wrist": (30.0, 3.0)}
# the vendor master-arm relay's softKpKd (igris_c_masterarm_node.cpp), which leans on the
# controller's own gravity compensation to hold the arm up
VENDOR_SOFT_ARM_GAINS = {"shoulder": (10.0, 0.05), "elbow": (10.0, 0.05), "wrist": (5.0, 0.05)}
# configs/controller/params.yaml: kp_real/kd_real, SDK waist yaw/roll/pitch.
VENDOR_REAL_WAIST_GAINS = ((50.0, 2.0),) * 3
ARM_GAIN_MAX = {group: (kp * 1.5, kd * 1.5) for group, (kp, kd) in ARM_GAIN_INIT.items()}

MODES = ("DISARMED", "ARMED", "FOLLOWING")
ARM_LIMIT_TOLERANCE_RAD = 0.05  # how far outside its limits a measured pose may be and still arm


def _finite(value, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _vector(values, size: int, label: str) -> np.ndarray:
    try:
        result = np.array(values, dtype=np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must contain {size} finite values") from exc
    if result.shape != (size,) or not np.isfinite(result).all():
        raise ValueError(f"{label} must contain {size} finite values")
    return result


@dataclass(frozen=True)
class ControlConfig:
    """Owned, read-only tuning of the arm command loop.

    ``arm_gains`` is the initial per-group ``(kp, kd)`` (``None`` -> :data:`ARM_GAIN_INIT`).
    ``hold_untracked=False`` sends ``kp=kd=0`` on every axis the controller is not following
    -- the vendor relay's convention, where the controller holds those itself -- instead of
    the :data:`VENDOR_HOLD_KP`/:data:`VENDOR_HOLD_KD` snapshot gains.
    """

    cmd_hz: float = 50.0
    slew_rad_s: float = 1.0
    accel_rad_s2: float | None = None
    gain_ramp_s: float = 0.5
    state_timeout_s: float = 0.3
    max_track_error_rad: float = 0.5
    ik_residual_gate_m: float = 0.05
    ik_residual_gate_frames: int = 30
    # The IK solves the waist too, so holding it at the Arm snapshot while the arms follow makes
    # the ghost and the robot disagree by whatever the waist solved to (0.22 rad measured).
    # Off by default: commanding the waist moves the torso, which is a bigger step than arms-only.
    command_waist: bool = False
    # A solution sitting on a self-collision boundary flickers collision_free frame to frame
    # (measured 2026-09-07: ~1 trip/s), and each trip stutters the arms. With this on a
    # colliding frame holds the last collision-free command instead of tripping.
    collision_hold: bool = False
    arm_gains: Mapping[str, tuple[float, float]] | None = None
    hold_untracked: bool = True
    required_robot_mode: str | None = None
    ik_relative_gate_m: float | None = None
    ik_orientation_gate_rad: float | None = None
    reference_timeout_s: float | None = None
    waist_gains: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.waist_gains is not None:
            gains = np.asarray(self.waist_gains, dtype=float)
            if gains.shape != (3, 2) or not np.isfinite(gains).all() or np.any(gains < 0):
                raise ValueError('waist_gains must be three finite non-negative (kp, kd) pairs')
            object.__setattr__(self, 'waist_gains', tuple(map(tuple, gains)))
        for name in ("ik_relative_gate_m", "ik_orientation_gate_rad", "reference_timeout_s", "accel_rad_s2"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")
        for name in ("cmd_hz", "gain_ramp_s", "state_timeout_s", "max_track_error_rad", "ik_residual_gate_m"):
            value = _finite(getattr(self, name), name)
            if value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)
        slew = _finite(self.slew_rad_s, "slew_rad_s")
        if slew < 0.0:
            raise ValueError("slew_rad_s must be non-negative")
        object.__setattr__(self, "slew_rad_s", slew)
        frames = self.ik_residual_gate_frames
        if isinstance(frames, bool) or not isinstance(frames, (int, np.integer)) or frames <= 0:
            raise ValueError("ik_residual_gate_frames must be a positive integer")
        object.__setattr__(self, "ik_residual_gate_frames", int(frames))
        object.__setattr__(self, "command_waist", bool(self.command_waist))
        object.__setattr__(self, "collision_hold", bool(self.collision_hold))
        object.__setattr__(self, "hold_untracked", bool(self.hold_untracked))
        if self.arm_gains is not None:
            if set(self.arm_gains) != set(ARM_GROUPS):
                raise ValueError(f"arm_gains must have exactly the keys {sorted(ARM_GROUPS)}")
            gains = {}
            for group, pair in self.arm_gains.items():
                kp, kd = (_finite(value, f"arm_gains[{group}]") for value in pair)
                if kp < 0.0 or kd < 0.0:
                    raise ValueError("arm_gains must be non-negative")
                gains[group] = (kp, kd)
            object.__setattr__(self, "arm_gains", MappingProxyType(gains))


class ArmController:
    """``DISARMED`` -> ``ARMED`` (31-axis hold) -> ``FOLLOWING`` (14 slewed arm axes).

    With ``ControlConfig.command_waist`` the three waist axes join the followed set, on the same
    slew limit and inside the same tracking-error gate.
    """

    def __init__(self, config: ControlConfig, joint_lower, joint_upper, *, joint_halfspaces=None,
                 command_guard=None) -> None:
        if not isinstance(config, ControlConfig):
            raise ValueError("config must be a ControlConfig")
        lower = _vector(joint_lower, JOINT_COUNT, "joint_lower")
        upper = _vector(joint_upper, JOINT_COUNT, "joint_upper")
        if (upper < lower).any():
            raise ValueError("joint_upper must be at least joint_lower on every axis")
        lower.setflags(write=False)
        upper.setflags(write=False)
        self.config = config
        self.joint_lower = lower
        self.joint_upper = upper
        self.mode = "DISARMED"
        self.last_trip: str | None = None
        self.collision_skips = 0   # ticks held by config.collision_hold instead of tripped
        self.slew_rad_s = config.slew_rad_s
        self._tracked = UPPER_BODY_SDK_INDICES if config.command_waist else ARM_SDK_INDICES
        self._q_cmd = np.zeros(JOINT_COUNT)
        self._joint_halfspaces = joint_halfspaces
        self.command_guard = command_guard
        self.coupled_limit_steps = 0
        self._cmd_velocity = np.zeros(JOINT_COUNT)
        self._gain = {
            group: np.asarray(value, dtype=np.float64)
            for group, value in (config.arm_gains or ARM_GAIN_INIT).items()
        }
        self._gain_target = dict(self._gain)
        self._gain_ramp: dict[str, tuple[np.ndarray, float | None]] = {}
        self._residual_frames = 0
        self._last_tick_s: float | None = None
        self._seq = 0

    @property
    def q_cmd(self) -> np.ndarray:
        return self._q_cmd.copy()

    def arm(self, state: RobotState) -> None:
        """Snapshot the measured pose as the 31-axis hold target.

        A measurement that sits outside the joint limits is refused rather than clamped: the
        clamp would command a step away from where the robot actually is, and more than a few
        hundredths of a radian of it means the limits and the robot disagree (wrong URDF, wrong
        joint order, a mis-zeroed axis) -- not something to hold a pose against.
        """
        if not isinstance(state, RobotState):
            raise ValueError("state must be a RobotState")
        if self.config.required_robot_mode is not None and state.mode != self.config.required_robot_mode:
            raise ValueError(f"robot mode must be {self.config.required_robot_mode}")
        measured = np.asarray(state.q, dtype=np.float64)
        clipped = np.clip(measured, self.joint_lower, self.joint_upper)
        excess = float(np.abs(clipped - measured).max())
        if excess > ARM_LIMIT_TOLERANCE_RAD:
            index = int(np.argmax(np.abs(clipped - measured)))
            raise ValueError(f"measured pose outside joint limits by {excess:.4f} rad: "
                             f"{URDF_JOINT_NAMES[index]}={measured[index]:.4f}, "
                             f"range=[{self.joint_lower[index]:.4f}, {self.joint_upper[index]:.4f}]")
        if self._joint_halfspaces is not None:
            a, b = self._joint_halfspaces
            if np.any(a @ clipped > b + 1e-6):
                raise ValueError('measured pose outside coupled joint limits')
        self._q_cmd = clipped
        self._cmd_velocity.fill(0.)
        self.mode = "ARMED"
        self.last_trip = None
        self._residual_frames = 0

    def disarm(self) -> None:
        self._cmd_velocity.fill(0.)
        self.mode = "DISARMED"
        self._residual_frames = 0

    def follow(self) -> None:
        if self.mode == "DISARMED":
            raise ValueError("follow() requires an armed controller")
        self.mode = "FOLLOWING"
        self.last_trip = None
        self._residual_frames = 0

    def stop(self, reason: str = "manual") -> None:
        """Freeze the arm targets where they were last commanded and keep holding."""
        if self.mode != "DISARMED":
            self.mode = "ARMED"
        self._cmd_velocity.fill(0.)
        self.last_trip = str(reason)
        self._residual_frames = 0

    def set_gains(self, group: str, kp: float, kd: float) -> None:
        if group not in ARM_GAIN_INIT:
            raise ValueError(f"group must be one of {sorted(ARM_GAIN_INIT)}")
        target = np.asarray([_finite(kp, "kp"), _finite(kd, "kd")])
        if (target < 0.0).any():
            raise ValueError("kp and kd must be non-negative")
        initial = (self.config.arm_gains or ARM_GAIN_INIT)[group]
        self._gain_target[group] = np.minimum(target, np.maximum(ARM_GAIN_MAX[group], initial))
        self._gain_ramp[group] = (self._gain[group].copy(), None)

    def set_slew(self, rad_s: float) -> None:
        slew = _finite(rad_s, "rad_s")
        if slew < 0.0:
            raise ValueError("rad_s must be non-negative")
        self.slew_rad_s = slew

    def tick(
        self,
        now: float,
        state: RobotState | None = None,
        ik_q_arm: np.ndarray | None = None,
        ik_ok: bool = True,
        ik_hand_error_m: float = 0.0,
        ik_q_waist: np.ndarray | None = None,
        *,
        ik_relative_error_m: float = 0.0,
        ik_hand_orientation_error_rad: float = 0.0,
        reference_age_s: float = 0.0,
        reference_active: bool = True,
    ) -> RobotCommand | None:
        """Advance one command period; ``None`` while ``DISARMED``."""
        if self.mode == "DISARMED":
            return None
        moment = _finite(now, "now")
        if state is not None and not isinstance(state, RobotState):
            raise ValueError("state must be a RobotState or None")
        if self.config.required_robot_mode is not None and (
            state is None or state.mode != self.config.required_robot_mode
        ):
            self.disarm()
            self.last_trip = "robot_mode"
            return None
        if self.mode == "FOLLOWING":
            if self.config.reference_timeout_s is not None:
                if not reference_active:
                    self.stop("reference_released")
                elif reference_age_s > self.config.reference_timeout_s:
                    self.stop("reference_timeout")
            if self.config.ik_orientation_gate_rad is not None and (
                _finite(ik_hand_orientation_error_rad, "orientation error") > self.config.ik_orientation_gate_rad
            ):
                self.stop("ik_orientation")
            if self.config.ik_relative_gate_m is not None and (
                _finite(ik_relative_error_m, "relative hand error") > self.config.ik_relative_gate_m
            ):
                self.stop("ik_relative")
        hold = False
        if self.mode == "FOLLOWING":
            hold = self._check_gates(
                moment, state, bool(ik_ok), _finite(ik_hand_error_m, "ik_hand_error_m")
            )
        if self.mode == "FOLLOWING" and not hold:
            previous = self._q_cmd.copy()
            dt = self._tick_dt(moment)
            if ik_q_arm is not None:
                self._slew(ARM_SDK_INDICES, ik_q_arm, "ik_q_arm", dt)
            if self.config.command_waist and ik_q_waist is not None:
                self._slew(WAIST_SDK_INDICES, ik_q_waist, "ik_q_waist", dt)
            if self.command_guard is not None:
                start, candidate = state.q.copy(), state.q.copy()
                start[self._tracked] = previous[self._tracked]
                candidate[self._tracked] = self._q_cmd[self._tracked]
                if state.joint_offsets is not None:
                    start += state.joint_offsets
                    candidate += state.joint_offsets
                try:
                    reason = self.command_guard(start, candidate)
                except Exception:
                    self._q_cmd[:] = previous
                    self.stop("command_guard_error")
                    raise
                if reason:
                    self._q_cmd[:] = previous
                    self.stop(reason)
        if hold:
            self._cmd_velocity.fill(0.)
        self._advance_gains(moment)
        self._last_tick_s = moment
        self._seq += 1
        kp, kd = self._gain_vectors()
        return RobotCommand(
            seq=self._seq,
            t_wall=moment,
            q=self._q_cmd,
            dq=np.zeros(JOINT_COUNT),
            kp=kp,
            kd=kd,
            kinematic_modes=np.ones(KINEMATIC_MODE_COUNT, dtype=np.int64),
        )

    def _check_gates(self, now: float, state: RobotState | None, ik_ok: bool, hand_error_m: float) -> bool:
        """Run the safety gates; ``True`` means hold this tick without leaving FOLLOWING."""
        if state is None or now - state.t_wall > self.config.state_timeout_s:
            self.stop("state_timeout")
            return False
        if np.abs(self._q_cmd[self._tracked] - state.q[self._tracked]).max() > self.config.max_track_error_rad:
            self.stop("tracking_error")
            return False
        if not ik_ok:
            if self.config.collision_hold:
                self.collision_skips += 1
                return True
            self.stop("ik_collision")
            return False
        if hand_error_m > self.config.ik_residual_gate_m:
            self._residual_frames += 1
            if self._residual_frames >= self.config.ik_residual_gate_frames:
                self.stop("ik_residual")
            return False
        self._residual_frames = 0
        return False

    def _slew(self, indices, values, label: str, dt: float) -> None:
        previous = self._q_cmd.copy()
        target = np.clip(_vector(values, len(indices), label), self.joint_lower[indices], self.joint_upper[indices])
        current = self._q_cmd[indices]
        if self.config.accel_rad_s2 is None:
            step = self.slew_rad_s * dt
            self._q_cmd[indices] = current + np.clip(target - current, -step, step)
        else:
            error = target - current
            dv = self.config.accel_rad_s2 * dt
            # Brake before a stationary goal; reversals decelerate rather than snap.
            braking_speed = np.sqrt(dv * dv + 2. * self.config.accel_rad_s2 * np.abs(error)) - dv
            desired = np.sign(error) * np.minimum(self.slew_rad_s, braking_speed)
            velocity = self._cmd_velocity[indices]
            velocity = velocity + np.clip(desired - velocity, -dv, dv)
            self._q_cmd[indices] = current + velocity * dt
            self._cmd_velocity[indices] = velocity
        np.clip(self._q_cmd, self.joint_lower, self.joint_upper, out=self._q_cmd)
        if self._joint_halfspaces is not None:
            # Independent axis acceleration can leave a slanted safe set even when
            # both endpoints are inside. Fall back to the straight joint segment
            # toward the accepted target, with no larger step magnitude.
            a, b = self._joint_halfspaces
            delta = self._q_cmd - previous
            if np.any(a @ self._q_cmd > b + 1e-9):
                max_step = np.max(np.abs(delta))
                delta[:] = 0.; delta[indices] = target - current
                fraction = min(1., max_step / max(np.max(np.abs(delta)), 1e-12))
                outward = a @ delta
                positive = outward > 1e-12
                if np.any(positive):
                    fraction = min(fraction, max(0., np.min((b - a @ previous)[positive] / outward[positive])))
                self._q_cmd[:] = previous + fraction * delta
                self._cmd_velocity[indices] = (self._q_cmd[indices] - previous[indices]) / dt
                self.coupled_limit_steps += 1

    def _tick_dt(self, now: float) -> float:
        period = 1.0 / self.config.cmd_hz
        if self._last_tick_s is None or now <= self._last_tick_s:
            return period
        # A stalled caller must not cash in its whole absence as one slew step. Two command
        # periods, not state_timeout_s: at 50 Hz the old cap let a 0.3 s stall spend 0.3 rad in
        # a single unslewed step, which is exactly the jump the slew limit exists to prevent.
        return min(now - self._last_tick_s, 2.0 * period)

    def _advance_gains(self, now: float) -> None:
        for group, (start, started_at) in list(self._gain_ramp.items()):
            if started_at is None:
                started_at = now
                self._gain_ramp[group] = (start, started_at)
            alpha = min(1.0, max(0.0, (now - started_at) / self.config.gain_ramp_s))
            self._gain[group] = start + (self._gain_target[group] - start) * alpha
            if alpha >= 1.0:
                del self._gain_ramp[group]

    def _gain_vectors(self) -> tuple[np.ndarray, np.ndarray]:
        if self.config.hold_untracked:
            kp = np.array(VENDOR_HOLD_KP, dtype=np.float64)
            kd = np.array(VENDOR_HOLD_KD, dtype=np.float64)
        else:
            kp, kd = np.zeros(JOINT_COUNT), np.zeros(JOINT_COUNT)
            if self.config.command_waist:   # followed, so it is the controller's axis to hold
                kp[WAIST_SDK_INDICES] = VENDOR_HOLD_KP[WAIST_SDK_INDICES]
                kd[WAIST_SDK_INDICES] = VENDOR_HOLD_KD[WAIST_SDK_INDICES]
        for group, indices in ARM_GROUPS.items():
            kp[indices], kd[indices] = self._gain[group]
        if self.config.command_waist and self.config.waist_gains is not None:
            kp[WAIST_SDK_INDICES], kd[WAIST_SDK_INDICES] = np.asarray(self.config.waist_gains).T
        return kp, kd
