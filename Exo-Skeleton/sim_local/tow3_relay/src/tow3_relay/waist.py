from __future__ import annotations

from dataclasses import dataclass, replace
from enum import Enum, auto

from .messages import LowCmdData, LowStateData, MotorCmdData


class WaistStateError(RuntimeError):
    pass


class WaistMode(Enum):
    PASS_THROUGH = auto()
    HOLD = auto()
    BLEND_BACK = auto()


@dataclass(frozen=True)
class _Polynomial:
    a0: float
    a1: float
    a3: float
    a4: float
    a5: float

    @classmethod
    def boundary(cls, offset: float, velocity: float, duration: float) -> "_Polynomial":
        return cls(
            offset,
            velocity,
            (-10.0 * offset / duration**3) - (6.0 * velocity / duration**2),
            (15.0 * offset / duration**4) + (8.0 * velocity / duration**3),
            (-6.0 * offset / duration**5) - (3.0 * velocity / duration**4),
        )

    def sample(self, elapsed: float) -> tuple[float, float]:
        t = elapsed
        position = self.a0 + self.a1*t + self.a3*t**3 + self.a4*t**4 + self.a5*t**5
        velocity = self.a1 + 3*self.a3*t**2 + 4*self.a4*t**3 + 5*self.a5*t**4
        return position, velocity


class WaistController:
    def __init__(self, joint_ids: tuple[int, int, int], *, blend_seconds: float,
                 max_state_age: float, yaw_turn_seconds: float = 2.0,
                 yaw_target_radians: float = 1.5707963267948966):
        self.joint_ids = tuple(joint_ids)
        self.blend_seconds = blend_seconds
        self.max_state_age = max_state_age
        self.yaw_joint_id = self.joint_ids[0]
        self.yaw_turn_seconds = yaw_turn_seconds
        self.yaw_target_radians = yaw_target_radians
        self.mode = WaistMode.PASS_THROUGH
        self._hold_q: dict[int, float] = {}
        self._blend_start = 0.0
        self._polynomials: dict[int, _Polynomial] = {}
        self._yaw_target: float | None = None
        self._yaw_start_q = 0.0
        self._yaw_start = 0.0

    @property
    def yaw_target(self) -> float | None:
        return self._yaw_target

    def _fresh_joint_q(self, now: float, lowstate: LowStateData | None,
                       joint_id: int) -> float:
        if lowstate is None:
            raise WaistStateError("cannot command waist without LowState")
        age = now - lowstate.received_at
        if age < 0 or age > self.max_state_age:
            raise WaistStateError(f"stale LowState ({age:.3f}s)")
        if joint_id >= len(lowstate.joint_q):
            raise WaistStateError(f"LowState lacks waist joint {joint_id}")
        return lowstate.joint_q[joint_id]

    def _start_yaw(self, now: float, start_q: float) -> None:
        self._yaw_start = now
        self._yaw_start_q = start_q

    def toggle_yaw(self, now: float, lowstate: LowStateData | None) -> None:
        actual_q = self._fresh_joint_q(now, lowstate, self.yaw_joint_id)
        if self._yaw_target is None:
            closer_to_turn = abs(actual_q - self.yaw_target_radians) <= abs(actual_q)
            self._yaw_target = 0.0 if closer_to_turn else self.yaw_target_radians
        else:
            self._yaw_target = 0.0 if self._yaw_target != 0.0 else self.yaw_target_radians
        self._start_yaw(now, actual_q)
        self._polynomials.pop(self.yaw_joint_id, None)

    def _transform_yaw(self, now: float, command: LowCmdData) -> LowCmdData:
        if self._yaw_target is None:
            return command
        elapsed = max(0.0, now - self._yaw_start)
        u = min(1.0, elapsed / self.yaw_turn_seconds)
        blend = 10.0*u**3 - 15.0*u**4 + 6.0*u**5
        blend_dot = (30.0*u**2 - 60.0*u**3 + 30.0*u**4) / self.yaw_turn_seconds
        delta = self._yaw_target - self._yaw_start_q
        q = self._yaw_start_q + delta * blend
        dq = delta * blend_dot
        motors = tuple(
            replace(motor, q=q, dq=dq) if motor.id == self.yaw_joint_id else motor
            for motor in command.motors
        )
        if not any(motor.id == self.yaw_joint_id for motor in command.motors):
            raise WaistStateError(f"LowCmd lacks waist motor ID {self.yaw_joint_id}")
        return replace(command, motors=motors)

    def press(self, now: float, lowstate: LowStateData | None) -> None:
        if lowstate is None:
            raise WaistStateError("cannot HOLD without LowState")
        age = now - lowstate.received_at
        if age < 0 or age > self.max_state_age:
            raise WaistStateError(f"stale LowState ({age:.3f}s)")
        if max(self.joint_ids) >= len(lowstate.joint_q):
            raise WaistStateError("LowState lacks waist joints")
        self._hold_q = {joint_id: lowstate.joint_q[joint_id] for joint_id in self.joint_ids}
        self._polynomials.clear()
        self.mode = WaistMode.HOLD

    def release(self, now: float, live_cmd: LowCmdData) -> None:
        if self.mode is not WaistMode.HOLD:
            return
        blend_joint_ids = self.joint_ids
        if self._yaw_target is not None:
            self._start_yaw(now, self._hold_q[self.yaw_joint_id])
            live_cmd = self._transform_yaw(now, live_cmd)
            blend_joint_ids = tuple(
                joint_id for joint_id in self.joint_ids if joint_id != self.yaw_joint_id
            )
        live = {motor.id: motor for motor in live_cmd.motors}
        missing = [joint_id for joint_id in self.joint_ids if joint_id not in live]
        if missing:
            raise WaistStateError(f"LowCmd lacks waist motor IDs {missing}")
        self._blend_start = now
        self._polynomials = {
            joint_id: _Polynomial.boundary(
                self._hold_q[joint_id] - live[joint_id].q,
                -live[joint_id].dq,
                self.blend_seconds,
            )
            for joint_id in blend_joint_ids
        }
        self.mode = WaistMode.BLEND_BACK

    def _replace_waist(self, command: LowCmdData, transform) -> LowCmdData:
        motors: list[MotorCmdData] = []
        seen: set[int] = set()
        for motor in command.motors:
            if motor.id in self.joint_ids:
                q, dq = transform(motor)
                motors.append(replace(motor, q=q, dq=dq))
                seen.add(motor.id)
            else:
                motors.append(motor)
        missing = set(self.joint_ids) - seen
        if missing:
            raise WaistStateError(f"LowCmd lacks waist motor IDs {sorted(missing)}")
        return replace(command, motors=tuple(motors))

    def transform(self, now: float, live_cmd: LowCmdData) -> LowCmdData:
        live_cmd = self._transform_yaw(now, live_cmd)
        if self.mode is WaistMode.PASS_THROUGH:
            return live_cmd
        if self.mode is WaistMode.HOLD:
            return self._replace_waist(live_cmd, lambda motor: (self._hold_q[motor.id], 0.0))
        elapsed = now - self._blend_start
        if elapsed >= self.blend_seconds:
            self.mode = WaistMode.PASS_THROUGH
            self._polynomials.clear()
            return live_cmd
        elapsed = max(0.0, elapsed)

        def blend(motor: MotorCmdData) -> tuple[float, float]:
            if motor.id not in self._polynomials:
                return motor.q, motor.dq
            offset, offset_dot = self._polynomials[motor.id].sample(elapsed)
            return motor.q + offset, motor.dq + offset_dot

        return self._replace_waist(live_cmd, blend)
