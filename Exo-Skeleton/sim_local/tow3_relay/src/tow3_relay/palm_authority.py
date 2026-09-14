from __future__ import annotations

from dataclasses import dataclass, replace
import math
import threading
from functools import wraps
from typing import Literal, Protocol

from .config import PyrokiConfig
from .messages import LowCmdData, MotorCmdData
from .pyroki_protocol import ControlMessage, PalmMode, TargetMessage


class PalmAuthorityError(RuntimeError):
    pass


def _serialized(method):
    @wraps(method)
    def call(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return call


class _Link(Protocol):
    @property
    def connected(self) -> bool: ...

    def send_control(self, message: ControlMessage) -> None: ...


class AButtonClassifier:
    def __init__(self, double_click_seconds: float):
        self.window = float(double_click_seconds)
        self._first_press: float | None = None
        self._ready: Literal["double"] | None = None

    def press(self, now: float) -> None:
        if self._first_press is not None and now - self._first_press <= self.window:
            self._first_press = None
            self._ready = "double"
        else:
            self._first_press = now

    def poll(self, now: float) -> Literal["single", "double"] | None:
        if self._ready is not None:
            ready = self._ready
            self._ready = None
            return ready
        if self._first_press is not None and now - self._first_press >= self.window:
            self._first_press = None
            return "single"
        return None

    def clear(self) -> None:
        self._first_press = None
        self._ready = None


@dataclass(frozen=True)
class _Blend:
    offset: float
    velocity: float
    duration: float

    def sample(self, elapsed: float) -> tuple[float, float]:
        u = min(1.0, max(0.0, elapsed / self.duration))
        position_shape = 1.0 - 10.0*u**3 + 15.0*u**4 - 6.0*u**5
        velocity_shape = (-30.0*u**2 + 60.0*u**3 - 30.0*u**4) / self.duration
        # The velocity term makes the added offset cancel the initial live dq.
        t = min(self.duration, max(0.0, elapsed))
        boundary_velocity = self.velocity * t * (1.0 - u) ** 3
        boundary_velocity_dot = self.velocity * (
            (1.0 - u) ** 3 - 3.0 * t * (1.0 - u) ** 2 / self.duration
        )
        return (
            self.offset * position_shape + boundary_velocity,
            self.offset * velocity_shape + boundary_velocity_dot,
        )


class PalmAuthorityController:
    def __init__(self, config: PyrokiConfig, link: _Link):
        self.config = config
        self._lock = threading.RLock()
        self.link = link
        self.mode = PalmMode.TOW3
        self.requested_mode: PalmMode | None = None
        self.approach_gap_m = config.minimum_palm_gap_m
        self.approach_max_m = config.minimum_palm_gap_m
        self.twist_angle_rad = 0.0
        self.applied_twist_angle_rad = 0.0
        self.requested_twist_angle_rad = 0.0
        self.twist_limit_reason = ""
        self._sequence = 0
        self._requested_sequence: int | None = None
        self._latest_state_sequence: int | None = None
        self._last_target_sequence = -1
        self._last_target_at: float | None = None
        self._last_arm_q: tuple[float, ...] | None = None
        self._last_joystick_at: float | None = None
        self._joystick_dirty = False
        self._requested_at = 0.0
        self._blend_start = 0.0
        self._blends: dict[int, _Blend] = {}
        self._requested_refresh = False
        self._entry_start = 0.0
        self._entry_blends: dict[int, _Blend] = {}
        self._output_arm_q: tuple[float, ...] | None = None
        self._output_arm_dq: tuple[float, ...] | None = None

    @property
    def owns_arms(self) -> bool:
        return self.mode in {PalmMode.PALM_HOLD, PalmMode.PALM_FACING, PalmMode.PALM_APPROACH, PalmMode.PALM_TWIST}

    def output_fresh(self, now: float) -> bool:
        if self.mode is PalmMode.PALM_HOLD:
            return self._last_arm_q is not None  # Local hold needs fresh LowState, not IK replies.
        return (self.link.connected and self._last_target_at is not None
                and 0 <= now - self._last_target_at <= self.config.target_timeout_seconds)

    @property
    def joystick_reserved(self) -> bool:
        return self.requested_mode is not None or self.mode in {
            PalmMode.PALM_HOLD,
            PalmMode.PALM_FACING,
            PalmMode.PALM_APPROACH,
            PalmMode.PALM_TWIST,
        }

    @property
    def latest_state_sequence(self) -> int | None:
        return self._latest_state_sequence

    def set_latest_state_sequence(self, sequence: int) -> None:
        if isinstance(sequence, bool) or not isinstance(sequence, int) or sequence < 0:
            raise ValueError("state sequence must be a non-negative integer")
        if self._latest_state_sequence is None or sequence >= self._latest_state_sequence:
            self._latest_state_sequence = sequence

    def _request(self, mode: PalmMode, now: float, *, refresh_only: bool = False) -> bool:
        if not self.config.enabled or not self.link.connected:
            return False
        sequence = self._sequence
        message = ControlMessage(
            2, sequence, now, mode, self.approach_gap_m, self.twist_angle_rad, refresh_only,
        )
        try:
            self.link.send_control(message)
        except (OSError, RuntimeError):
            return False
        self._sequence += 1
        self._requested_sequence = sequence
        self.requested_mode = mode
        self._requested_at = now
        self._requested_refresh = refresh_only
        if mode is PalmMode.PALM_TWIST and not refresh_only:
            self.requested_twist_angle_rad = self.twist_angle_rad
        return True

    @_serialized
    def begin_hold(self, now: float, initial: LowCmdData, measured: LowCmdData) -> None:
        by_id = {m.id: m for m in measured.motors}
        self._last_arm_q = tuple(by_id[i].q for i in self.config.arm_joint_ids)
        self.mode = PalmMode.PALM_HOLD
        self.requested_mode = None
        self._requested_sequence = None
        self._last_target_at = None
        self._joystick_dirty = False
        self.begin_entry(now, initial)

    @_serialized
    def activate_facing(self, now: float) -> bool:
        if self.mode not in {PalmMode.TOW3, PalmMode.PALM_HOLD} or self.requested_mode is not None:
            return False
        return self._request(PalmMode.PALM_FACING, now)

    @_serialized
    def cycle_mode(self, now: float) -> bool:
        if self._entry_blends and now - self._entry_start < self.config.return_blend_seconds:
            return False
        if self.requested_mode is not None and self.requested_mode is not self.mode:
            return False
        self._joystick_dirty = False
        destination = {
            PalmMode.PALM_FACING: PalmMode.PALM_APPROACH,
            PalmMode.PALM_APPROACH: PalmMode.PALM_TWIST,
            PalmMode.PALM_TWIST: PalmMode.PALM_APPROACH,
        }.get(self.mode)
        if destination is None:
            return False
        return self._request(destination, now)

    @_serialized
    def accept_target(self, target: TargetMessage, now: float) -> bool:
        if (
            self.requested_mode is None
            or target.mode is not self.requested_mode
            or target.sequence != self._requested_sequence
            or target.sequence <= self._last_target_sequence
        ):
            return False
        source_age = now - target.source_state_at
        sent_age = now - target.sent_at
        if (
            target.source_state_sequence < 0
            or self._latest_state_sequence is None
            or target.source_state_sequence > self._latest_state_sequence
            or source_age < 0.0
            or source_age > self.config.target_timeout_seconds
            or sent_age < 0.0
            or sent_age > self.config.target_timeout_seconds
            or not target.valid
        ):
            self.requested_mode = None
            self._requested_sequence = None
            return False
        self._last_target_sequence = target.sequence
        self._last_target_at = now
        if self._requested_refresh:
            self.requested_mode = None
            self._requested_sequence = None
            if self._joystick_dirty:
                self._joystick_dirty = False
                self._request(self.mode, now)
            return True
        self._last_arm_q = target.arm_q
        self.approach_max_m = max(self.config.minimum_palm_gap_m, target.approach_max_m)
        if target.mode is PalmMode.PALM_FACING:
            self.approach_gap_m = self.approach_max_m
        self.mode = target.mode
        if target.mode in {PalmMode.PALM_FACING, PalmMode.PALM_APPROACH}:
            self.twist_angle_rad = self.applied_twist_angle_rad = 0.0
            self.twist_limit_reason = ""
        elif target.mode is PalmMode.PALM_TWIST and target.applied_twist_angle_rad is not None:
            self.applied_twist_angle_rad = target.applied_twist_angle_rad
            self.twist_angle_rad = target.applied_twist_angle_rad
            self.twist_limit_reason = target.limit_reason
            # Rebase from the accepted target, discarding accumulated unreachable demand.
            self._joystick_dirty = False
        self.requested_mode = None
        self._requested_sequence = None
        if target.mode is PalmMode.PALM_FACING:
            self._last_joystick_at = None
        if self._joystick_dirty:
            self._joystick_dirty = False
            self._request(self.mode, now)
        return True

    @_serialized
    def tick(self, now: float) -> None:
        if self.requested_mode is not None and now - self._requested_at > max(2., self.config.target_timeout_seconds * 4):
            self.requested_mode = None
            self._requested_sequence = None
        if self.mode is PalmMode.PALM_HOLD:
            return  # A rejected/timed-out solve leaves an explicit local hold.
        if self.requested_mode is None and self._joystick_dirty:
            self._joystick_dirty = False
            self._request(self.mode, now)
        elif (self.owns_arms and self.requested_mode is None
              and self._last_target_at is not None
              and now - self._last_target_at >= self.config.target_timeout_seconds / 3):
            self._request(self.mode, now, refresh_only=True)

    @_serialized
    def update_joystick(self, x: float, now: float) -> bool:
        previous = self._last_joystick_at
        self._last_joystick_at = now if x != 0 else None
        if self.mode not in {PalmMode.PALM_APPROACH, PalmMode.PALM_TWIST}:
            return False
        if self.requested_mode is not None and self.requested_mode is not self.mode:
            return False
        if self.mode is PalmMode.PALM_TWIST and self.requested_mode is not None and not self._requested_refresh:
            return False
        if x == 0:
            return False
        # An idle interval is not joystick hold time; tolerate normal 10 Hz jitter.
        dt = 0.0 if previous is None else min(0.2, max(0.0, now - previous))
        x = min(1.0, max(-1.0, float(x)))
        if self.mode is PalmMode.PALM_APPROACH:
            self.approach_gap_m = min(
                self.approach_max_m,
                max(
                    self.config.minimum_palm_gap_m,
                    self.approach_gap_m + x * self.config.approach_speed_m_s * dt,
                ),
            )
        else:
            degrees = math.degrees(self.twist_angle_rad)
            degrees += x * self.config.twist_speed_degrees_s * dt
            degrees = min(
                self.config.twist_max_degrees,
                max(self.config.twist_min_degrees, degrees),
            )
            self.twist_angle_rad = math.radians(degrees)
        if self.requested_mode is not None:
            self._joystick_dirty = True
            return False
        self._joystick_dirty = False
        return self._request(self.mode, now)

    @_serialized
    def return_to_tow3(self, now: float, live_cmd: LowCmdData) -> None:
        self._joystick_dirty = False
        self._last_joystick_at = None
        self.requested_mode = None
        self._requested_sequence = None
        if self.mode is PalmMode.TOW3:
            return
        live = {motor.id: motor for motor in live_cmd.motors}
        if self._last_arm_q is None:
            self.mode = PalmMode.TOW3
            return
        missing = set(self.config.arm_joint_ids) - set(live)
        if missing:
            raise PalmAuthorityError(f"LowCmd lacks arm motor IDs {sorted(missing)}")
        self._blend_start = now
        self._blends = {
            joint_id: _Blend(
                (self._output_arm_q or self._last_arm_q)[index] - live[joint_id].q,
                (self._output_arm_dq[index] if self._output_arm_dq is not None else 0.) - live[joint_id].dq,
                self.config.return_blend_seconds,
            )
            for index, joint_id in enumerate(self.config.arm_joint_ids)
        }
        self.mode = PalmMode.RETURN_BLEND
        self._entry_blends.clear()
        if self.link.connected:
            try:
                self.link.send_control(ControlMessage(
                    2, self._sequence, now, PalmMode.TOW3,
                    self.approach_gap_m, self.twist_angle_rad,
                ))
                self._sequence += 1
            except (OSError, RuntimeError):
                pass

    def _replace_arm(self, command: LowCmdData, arm_q: tuple[float, ...]) -> LowCmdData:
        by_id = dict(zip(self.config.arm_joint_ids, arm_q))
        seen: set[int] = set()
        motors: list[MotorCmdData] = []
        for motor in command.motors:
            if motor.id in by_id:
                motors.append(replace(motor, q=by_id[motor.id], dq=0.0))
                seen.add(motor.id)
            else:
                motors.append(motor)
        missing = set(self.config.arm_joint_ids) - seen
        if missing:
            raise PalmAuthorityError(f"LowCmd lacks arm motor IDs {sorted(missing)}")
        return replace(command, motors=tuple(motors))

    def _blend_to_tow3(self, now: float, command: LowCmdData) -> LowCmdData:
        elapsed = now - self._blend_start
        if elapsed >= self.config.return_blend_seconds:
            self.mode = PalmMode.TOW3
            self._blends.clear()
            return command
        motors: list[MotorCmdData] = []
        seen: set[int] = set()
        for motor in command.motors:
            blend = self._blends.get(motor.id)
            if blend is None:
                motors.append(motor)
                continue
            offset, offset_dq = blend.sample(elapsed)
            motors.append(replace(motor, q=motor.q + offset, dq=motor.dq + offset_dq))
            seen.add(motor.id)
        missing = set(self.config.arm_joint_ids) - seen
        if missing:
            raise PalmAuthorityError(f"LowCmd lacks arm motor IDs {sorted(missing)}")
        return replace(command, motors=tuple(motors))

    @_serialized
    def begin_entry(self, now: float, command: LowCmdData) -> None:
        if self._last_arm_q is None:
            return
        live = {m.id: m for m in command.motors}
        self._output_arm_q = tuple(live[i].q for i in self.config.arm_joint_ids)
        self._output_arm_dq = tuple(live[i].dq for i in self.config.arm_joint_ids)
        self._entry_start = now
        self._entry_blends = {
            joint_id: _Blend(live[joint_id].q - self._last_arm_q[i], live[joint_id].dq,
                             self.config.return_blend_seconds)
            for i, joint_id in enumerate(self.config.arm_joint_ids)
        }

    @_serialized
    def transform(self, now: float, command: LowCmdData) -> LowCmdData:
        if self.mode is PalmMode.TOW3:
            return command
        if self.mode is PalmMode.RETURN_BLEND:
            return self._blend_to_tow3(now, command)
        if self._last_arm_q is None:
            return command
        result = self._replace_arm(command, self._last_arm_q)
        if self._entry_blends:
            elapsed = now - self._entry_start
            if elapsed >= self.config.return_blend_seconds:
                self._entry_blends.clear()
            else:
                motors = []
                for motor in result.motors:
                    blend = self._entry_blends.get(motor.id)
                    if blend is not None:
                        offset, dq = blend.sample(elapsed)
                        motor = replace(motor, q=motor.q + offset, dq=dq)
                    motors.append(motor)
                result = replace(result, motors=tuple(motors))
        by_id = {m.id: m.q for m in result.motors}
        self._output_arm_q = tuple(by_id[i] for i in self.config.arm_joint_ids)
        by_id_dq = {m.id: m.dq for m in result.motors}
        self._output_arm_dq = tuple(by_id_dq[i] for i in self.config.arm_joint_ids)
        return result
