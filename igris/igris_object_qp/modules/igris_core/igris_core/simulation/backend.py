"""SDK-neutral deterministic simulator backend used by contract tests.

The deterministic transport is intentionally a small controller/dynamics test
double.  It consumes complete LowCmd frames, evaluates the MIT torque equation,
and updates feedback only when simulation time is advanced.  It is not an
adapter to, or evidence about, the proprietary manufacturer simulator.
"""

from __future__ import annotations

import copy
import math
import numbers
import random
from collections.abc import Mapping, Sequence
from typing import Protocol, runtime_checkable

from ..core.backend import BackendCapabilities, ExecutionProfile
from ..core.joints import JOINT_COUNT
from ..robot_spec.limits import MANUFACTURER_KD, MANUFACTURER_KP


_COMMAND_FIELDS = ("q", "dq", "tau", "kp", "kd")
_EMULATED_COMMANDS = {
    "init", "torque_on", "home", "standby", "low", "walk", "hold", "stop",
}
_LIFECYCLE_FIELDS = (
    "initialized",
    "torque_on",
    "mode",
    "home_progress",
    "need_to_go_home",
)
_COMMAND_LIFECYCLE_FIELDS = {
    "init": {"initialized"},
    "torque_on": {"torque_on", "mode"},
    "home": {"mode", "home_progress", "need_to_go_home"},
    "standby": {"mode"},
    "low": {"mode"},
    "walk": {"mode"},
    "hold": {"mode"},
    "stop": {"mode"},
}


def _finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, numbers.Real)
        and math.isfinite(float(value))
    )


def _positive_finite(value: object, name: str) -> float:
    if not _finite_number(value) or float(value) <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return float(value)


def _nonnegative_finite(value: object, name: str) -> float:
    if not _finite_number(value) or float(value) < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return float(value)


def _normalise_lowcmd(
    command: Mapping[str, Sequence[float]], *, require_ids: bool = False
) -> dict:
    if not isinstance(command, Mapping):
        raise TypeError("LowCmd must be a mapping")

    result: dict[str, list] = {}
    for name in _COMMAND_FIELDS:
        values = command.get(name)
        if (
            isinstance(values, (str, bytes))
            or not isinstance(values, Sequence)
            or len(values) != JOINT_COUNT
        ):
            raise ValueError(
                "LowCmd q/dq/tau/kp/kd must each contain 31 finite values"
            )
        if any(not _finite_number(value) for value in values):
            raise ValueError(f"LowCmd {name} must contain 31 finite values")
        result[name] = [float(value) for value in values]

    if any(value < 0.0 for name in ("kp", "kd") for value in result[name]):
        raise ValueError("LowCmd kp/kd must contain non-negative finite values")

    modes = command.get("kinematic_modes")
    if (
        isinstance(modes, (str, bytes))
        or not isinstance(modes, Sequence)
        or len(modes) != 5
    ):
        raise ValueError("LowCmd kinematic_modes must contain 5 values")
    if any(
        type(value) not in (int, bool) or int(value) not in (0, 1)
        for value in modes
    ):
        raise ValueError("LowCmd kinematic_modes values must be 0 (MS) or 1 (PJS)")
    result["kinematic_modes"] = [int(value) for value in modes]

    ids = command.get("id")
    if require_ids or ids is not None:
        if (
            isinstance(ids, (str, bytes))
            or not isinstance(ids, Sequence)
            or len(ids) != JOINT_COUNT
            or any(type(value) is not int for value in ids)
            or list(ids) != list(range(JOINT_COUNT))
        ):
            raise ValueError(
                "LowCmd id must contain the ordered unique integer IDs 0..30"
            )
        result["id"] = list(ids)
        result["motor_ids"] = list(ids)
    else:
        # The deterministic in-memory transport predates an explicit ID input
        # and has a fixed, documented local axis order.  The manufacturer DDS
        # boundary calls this helper with require_ids=True.
        result["motor_ids"] = list(range(JOINT_COUNT))
    return result


@runtime_checkable
class SimulatorTransport(Protocol):
    """Transport seam consumed by :class:`ManufacturerSimBackend`."""

    fixed_timestep_s: float
    seed: int
    last_lowcmd: dict | None

    def connect(self) -> None: ...
    def close(self) -> None: ...
    def clock(self) -> float: ...
    def advance(self, dt: float) -> None: ...
    def snapshot(self) -> dict: ...
    def supports_service(self, name: str) -> bool: ...
    def command(self, name: str) -> float: ...
    def claim_writer(self, owner: object, *, allow_other_writer: bool = False) -> None: ...
    def release_writer(self, owner: object) -> None: ...
    def has_other_writer(self, owner: object) -> bool: ...
    def publish(self, command: Mapping[str, Sequence[float]]) -> None: ...


class DeterministicMitTransport:
    """In-memory LowCmd transport with deterministic fixed-step MIT dynamics."""

    def __init__(self, *, fixed_timestep_s: float = 0.001, seed: int = 0) -> None:
        self.fixed_timestep_s = _positive_finite(
            fixed_timestep_s, "fixed_timestep_s"
        )
        if type(seed) is not int or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.seed = seed

        generator = random.Random(seed)
        self.inertia = tuple(4.0 + generator.random() for _ in range(JOINT_COUNT))
        self.axis_ids = tuple(range(JOINT_COUNT))
        self.q = [0.0] * JOINT_COUNT
        self.dq = [0.0] * JOINT_COUNT
        self.tau = [0.0] * JOINT_COUNT
        self.last_lowcmd: dict | None = None
        self.fresh = True
        self.external_writer = False
        self.initialized = False
        self.torque_on = False
        self.mode = "NOT_READY"
        self.home_progress = 0
        self.need_to_go_home = True

        self._time = 0.0
        self._step_remainder = 0.0
        self._connections = 0
        self._writer_owner: object | None = None

    def connect(self) -> None:
        self._connections += 1

    def close(self) -> None:
        if self._connections > 0:
            self._connections -= 1

    def clock(self) -> float:
        return self._time

    def advance(self, dt: float) -> None:
        if not _finite_number(dt) or float(dt) < 0.0:
            raise ValueError("advance dt must be a finite non-negative number")
        elapsed = float(dt)
        self._time += elapsed
        self._step_remainder += elapsed

        while self._step_remainder + 1e-15 >= self.fixed_timestep_s:
            self._integrate_one_step(self.fixed_timestep_s)
            self._step_remainder -= self.fixed_timestep_s
        if self._step_remainder < 0.0 and self._step_remainder > -1e-12:
            self._step_remainder = 0.0

    def _integrate_one_step(self, dt: float) -> None:
        if self.last_lowcmd is None:
            return
        command = self.last_lowcmd
        for axis in range(JOINT_COUNT):
            effort = (
                command["kp"][axis] * (command["q"][axis] - self.q[axis])
                + command["kd"][axis]
                * (command["dq"][axis] - self.dq[axis])
                + command["tau"][axis]
            )
            self.tau[axis] = effort
            self.dq[axis] += (effort / self.inertia[axis]) * dt
            self.q[axis] += self.dq[axis] * dt

    def snapshot(self) -> dict:
        return {
            "fresh": self.fresh,
            "axis_ids": list(self.axis_ids),
            "q": list(self.q),
            "dq": list(self.dq),
            "tau": list(self.tau),
            "last_lowcmd": copy.deepcopy(self.last_lowcmd),
            "writer_active": self._writer_owner is not None or self.external_writer,
            "initialized": self.initialized,
            "torque_on": self.torque_on,
            "mode": self.mode,
            "home_progress": self.home_progress,
            "need_to_go_home": self.need_to_go_home,
        }

    def supports_service(self, name: str) -> bool:
        del name
        return False

    def command(self, name: str) -> float:
        raise RuntimeError(f"simulator transport service is unavailable: {name}")

    def claim_writer(self, owner: object, *, allow_other_writer: bool = False) -> None:
        if (self.external_writer and not allow_other_writer) or (
            self._writer_owner is not None and self._writer_owner is not owner
        ):
            raise RuntimeError("another LowCmd writer is active")
        if self._writer_owner is owner:
            raise RuntimeError("LowCmd writer is already active")
        self._writer_owner = owner

    def release_writer(self, owner: object) -> None:
        if self._writer_owner is owner:
            self._writer_owner = None

    def has_other_writer(self, owner: object) -> bool:
        return self.external_writer or (
            self._writer_owner is not None and self._writer_owner is not owner
        )

    def publish(self, command: Mapping[str, Sequence[float]]) -> None:
        self.last_lowcmd = _normalise_lowcmd(command)


class ManufacturerSimBackend:
    """Complete Backend implementation over an SDK-neutral simulator transport."""

    def __init__(
        self,
        *,
        transport: SimulatorTransport | None = None,
        config: Mapping | None = None,
        transport_factory=None,
        message_codec=None,
        record_path=None,
        record_metadata: dict | None = None,
        record_queue_size: int = 4096,
    ) -> None:
        if config is not None and not isinstance(config, Mapping):
            raise TypeError("simulator config must be a mapping")
        selected = dict(config or {})
        if transport is None:
            from .transport import ManufacturerDdsTransport

            transport = ManufacturerDdsTransport.from_config(
                selected,
                factory=transport_factory,
                codec=message_codec,
            )
        if not isinstance(transport, SimulatorTransport):
            raise TypeError("transport must implement SimulatorTransport")
        if record_metadata is not None and not isinstance(record_metadata, dict):
            raise TypeError("record_metadata must be a dictionary")
        if type(record_queue_size) is not int or record_queue_size <= 0:
            raise ValueError("record_queue_size must be a positive integer")
        if record_path is not None:
            raise RuntimeError(
                "recording is not available on the deterministic simulator test double"
            )

        self.transport = transport
        self.config = copy.deepcopy(selected)
        self._service_emulation_allowed = bool(
            getattr(self.transport, "service_emulation_allowed", True)
        )
        self._unavailable_services = frozenset(
            name for name in _EMULATED_COMMANDS
            if (
                self._service_emulation_allowed
                and not self.transport.supports_service(name)
            )
        )
        self.capabilities = BackendCapabilities(
            ExecutionProfile.SIM,
            services_emulated=bool(self._unavailable_services),
        )
        self._connected = False
        self._writer_token = object()
        self._acquired = False
        self._allow_other_writer = False
        self._initialized = False
        self._torque_on = False
        self._mode = "NOT_READY"
        self._home_progress = 0
        self._need_to_go_home = True
        self._authoritative_lifecycle_fields: set[str] = set()
        self._last_response: dict | None = None
        self._publish_count = 0

    def connect(self) -> None:
        if self._connected:
            return
        self.transport.connect()
        self._connected = True

    def close(self) -> None:
        if self._acquired:
            raise RuntimeError("active LowCmd writer; call hold() before close()")
        if self._connected:
            self.transport.close()
            self._connected = False

    def clock(self) -> float:
        return self.transport.clock()

    def sleep_until(self, deadline: float) -> None:
        if not _finite_number(deadline):
            raise ValueError("deadline must be finite")
        remaining = float(deadline) - self.clock()
        if remaining > 0.0:
            self.transport.advance(remaining)

    def snapshot(self) -> dict:
        state = self.transport.snapshot()
        command = state.get("last_lowcmd")
        q = self._state_vector(state.get("q"), "simulator q")
        dq = self._state_vector(state.get("dq"), "simulator dq")
        tau = self._state_vector(state.get("tau"), "simulator tau")
        command_q = q if command is None else list(command["q"])
        kp = list(MANUFACTURER_KP) if command is None else list(command["kp"])
        kd = list(MANUFACTURER_KD) if command is None else list(command["kd"])
        axis_ids = state.get("axis_ids", range(JOINT_COUNT))
        if list(axis_ids) != list(range(JOINT_COUNT)):
            raise RuntimeError("simulator axis IDs must preserve the 0..30 order")

        lifecycle = {
            name: (
                getattr(self, f"_{name}")
                if name in self._authoritative_lifecycle_fields
                else state.get(name, getattr(self, f"_{name}"))
            )
            for name in _LIFECYCLE_FIELDS
        }
        services_emulated = bool(self._unavailable_services)

        return {
            "fresh": state.get("fresh") is True,
            "real": False,
            "profile": "sim",
            "environment": "SIM",
            "adapter_ready": False,
            "runtime_verified": False,
            "service_emulated": services_emulated,
            "services_emulated": services_emulated,
            "emulated_services": sorted(self._unavailable_services),
            "simulator_version": self.config.get(
                "simulator_version",
                getattr(
                    self.transport,
                    "simulator_version",
                    "deterministic-mit-test-double",
                ),
            ),
            "fixed_timestep_s": self.transport.fixed_timestep_s,
            "seed": self.transport.seed,
            "initialized": lifecycle["initialized"],
            "torque_on": lifecycle["torque_on"],
            "estop": False,
            "mode": lifecycle["mode"],
            "home_progress": lifecycle["home_progress"],
            "need_to_go_home": lifecycle["need_to_go_home"],
            "other_writer": self.transport.has_other_writer(self._writer_token),
            "input_lowcmd_hz": 100 if self._acquired and self._publish_count else 0,
            "axis_ids": list(axis_ids),
            "q": list(q),
            "dq": list(dq),
            "tau": list(tau),
            "motor_q": list(q),
            "motor_dq": list(dq),
            "motor_tau": list(tau),
            "joint_q": list(q),
            "joint_dq": list(dq),
            "joint_tau": list(tau),
            "command_q": command_q,
            "kp": kp,
            "kd": kd,
            "kinematic_modes": (
                [0] * 5 if command is None else list(command["kinematic_modes"])
            ),
            "last_lowcmd": copy.deepcopy(command),
            "last_service_response": copy.deepcopy(self._last_response),
        }

    @staticmethod
    def _state_vector(value, name: str) -> list[float]:
        if (
            isinstance(value, (str, bytes))
            or not isinstance(value, Sequence)
            or len(value) != JOINT_COUNT
            or any(not _finite_number(item) for item in value)
        ):
            raise RuntimeError(f"{name} must contain 31 finite values")
        return [float(item) for item in value]

    def require_quiet(self, seconds: float | None = None) -> None:
        self._require_connected()
        if seconds is not None and (
            not _finite_number(seconds) or float(seconds) < 0.0
        ):
            raise ValueError("quiet interval must be finite and non-negative")
        state = self.snapshot()
        if not state["fresh"]:
            raise RuntimeError("fresh simulator telemetry required")
        if state["other_writer"]:
            raise RuntimeError("another LowCmd writer is active")

    def command(self, name: str) -> float:
        self._require_connected()
        if name not in _EMULATED_COMMANDS:
            raise ValueError(f"unsupported simulator command: {name}")

        supported = self.transport.supports_service(name)
        if not supported and not self._service_emulation_allowed:
            # Runtime-unverified transports own the targeted failure.  Never
            # turn an unknown response contract into a successful emulation.
            self.transport.command(name)
            raise RuntimeError(
                f"simulator transport did not fail closed for command: {name}"
            )

        emulated = not supported
        if emulated:
            self._synchronise_lifecycle()
            self._emulate_command(name)
            self._authoritative_lifecycle_fields.update(
                _COMMAND_LIFECYCLE_FIELDS[name]
            )
            completed_at = self.clock()
        else:
            completed_at = self.transport.command(name)
            if not _finite_number(completed_at):
                raise RuntimeError("simulator service returned an invalid timestamp")
            self._authoritative_lifecycle_fields.difference_update(
                _COMMAND_LIFECYCLE_FIELDS[name]
            )
        self._last_response = {
            "command": name,
            "success": True,
            "emulated": emulated,
            "received_at": completed_at,
        }
        return completed_at

    def _synchronise_lifecycle(self) -> None:
        state = self.transport.snapshot()
        for name in _LIFECYCLE_FIELDS:
            if name not in self._authoritative_lifecycle_fields and name in state:
                setattr(self, f"_{name}", state[name])

    def _emulate_command(self, name: str) -> None:
        if name == "init":
            self._initialized = True
        elif name == "torque_on":
            if not self._initialized:
                raise RuntimeError("simulator must be initialized before torque_on")
            self._torque_on = True
            self._mode = "IDLE"
        elif name == "home":
            if not self._initialized or not self._torque_on:
                raise RuntimeError("HOME requires initialized simulator torque")
            self._mode = "HIGH_MOTION_STANDBY"
            self._home_progress = 1
            self._need_to_go_home = False
        elif name == "standby":
            if (
                not self._initialized
                or not self._torque_on
                or self._home_progress != 1
                or self._need_to_go_home
            ):
                raise RuntimeError("WALK_STANDBY requires completed simulator HOME")
            # The manufacturer completes WALK_STANDBY as a motion preset but
            # reports the resulting state as HIGH_MOTION_STANDBY.  A few
            # controller revisions expose the walk-prefixed enum instead, so
            # LOW_LEVEL_WALKMODE_ON accepts either spelling below.
            self._mode = "HIGH_MOTION_STANDBY"
        elif name == "low":
            if (
                not self._initialized
                or not self._torque_on
                or self._home_progress != 1
                or self._need_to_go_home
            ):
                raise RuntimeError("LOW requires completed simulator HOME")
            self._mode = "LOW"
        elif name == "walk":
            if (
                not self._initialized
                or not self._torque_on
                or self._home_progress != 1
                or self._need_to_go_home
                or self._mode not in {
                    "HIGH_MOTION_STANDBY", "WALK_HIGH_MOTION_STANDBY",
                }
            ):
                raise RuntimeError(
                    "LOW-Level Walkmode requires completed WALK_STANDBY"
                )
        else:
            self._mode = "STOP"
        if name == "walk":
            self._mode = "WALK_LOW"

    @property
    def last_response(self) -> dict | None:
        return copy.deepcopy(self._last_response)

    def wait_home(self, *, after: float, timeout: float = 20.0) -> None:
        self._validate_wait(after, timeout)
        state = self.snapshot()
        if not (
            state["fresh"]
            and state["mode"] == "HIGH_MOTION_STANDBY"
            and state["home_progress"] == 1
            and state["need_to_go_home"] is False
        ):
            raise RuntimeError("fresh HOME completion timeout")

    def wait_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None:
        settle = _nonnegative_finite(settle_s, "LOW settle interval")
        limit = _positive_finite(timeout, "LOW timeout")
        if settle > limit:
            raise RuntimeError("fresh LOW plus settling timeout")
        state = self.snapshot()
        if not state["fresh"] or state["mode"] != "LOW":
            raise RuntimeError("fresh LOW plus settling timeout")
        self.sleep_until(self.clock() + settle)

    def wait_walk_standby(self, *, after: float, timeout: float = 10.0) -> None:
        self._validate_wait(after, timeout)
        state = self.snapshot()
        if (
            not state["fresh"]
            or state["mode"] not in {
                "HIGH_MOTION_STANDBY", "WALK_HIGH_MOTION_STANDBY",
            }
            or state["home_progress"] != 1
            or state["need_to_go_home"] is not False
        ):
            raise RuntimeError("fresh WALK_STANDBY completion timeout")

    def wait_walk_low(self, settle_s: float = 2.0, timeout: float = 10.0) -> None:
        settle = _nonnegative_finite(settle_s, "WALK_LOW settle interval")
        limit = _positive_finite(timeout, "WALK_LOW timeout")
        if settle > limit:
            raise RuntimeError("fresh WALK_LOW plus settling timeout")
        state = self.snapshot()
        if not state["fresh"] or state["mode"] != "WALK_LOW":
            raise RuntimeError("fresh WALK_LOW plus settling timeout")
        self.sleep_until(self.clock() + settle)

    @staticmethod
    def _validate_wait(after: float, timeout: float) -> None:
        if not _finite_number(after):
            raise ValueError("service timestamp must be finite")
        _positive_finite(timeout, "service timeout")

    def acquire(self, *, allow_other_writer: bool = False) -> None:
        self._require_connected()
        state = self.snapshot()
        if not state["fresh"] or state["mode"] not in {"LOW", "WALK_LOW"}:
            raise RuntimeError(
                "fresh LOW telemetry required before acquiring LowCmd "
                "(WALK_LOW is also accepted)"
            )
        if not state["initialized"] or not state["torque_on"]:
            raise RuntimeError("initialized simulator torque is required")
        if self._acquired:
            raise RuntimeError("LowCmd writer is already active")
        try:
            self.transport.claim_writer(
                self._writer_token,
                allow_other_writer=allow_other_writer,
            )
        except TypeError as exc:
            if "allow_other_writer" not in str(exc):
                raise
            self.transport.claim_writer(self._writer_token)
        self._acquired = True
        self._allow_other_writer = bool(allow_other_writer)

    def publish(self, command: Mapping[str, Sequence[float]]) -> None:
        if not self._acquired:
            raise RuntimeError("LowCmd publisher is inactive")
        state = self.snapshot()
        if not state["fresh"]:
            raise RuntimeError("fresh simulator telemetry required before publish")
        if state["other_writer"] and not self._allow_other_writer:
            raise RuntimeError("another LowCmd writer is active")
        if state["mode"] not in {"LOW", "WALK_LOW"} or not state["torque_on"]:
            raise RuntimeError("simulator must remain in LOW or WALK_LOW with torque ON")
        self.transport.publish(command)
        self._publish_count += 1

    def hold(self) -> None:
        self._require_connected()
        try:
            self.command("hold")
            if self.snapshot()["mode"] != "STOP":
                raise RuntimeError("simulator Hold did not reach STOP")
        finally:
            self.transport.release_writer(self._writer_token)
            self._acquired = False
            self._allow_other_writer = False
            self._publish_count = 0

    def release_overlay(self) -> None:
        """Release a simulated WALK_LOW overlay without requesting STOP."""

        self._require_connected()
        state = self.snapshot()
        if not self._acquired:
            return
        if not state["fresh"] or state["mode"] != "WALK_LOW":
            raise RuntimeError("fresh WALK_LOW telemetry required before overlay release")
        self.transport.release_writer(self._writer_token)
        self._acquired = False
        self._allow_other_writer = False
        self._publish_count = 0

    def recording_health(self) -> dict:
        return {"enabled": False}

    def _require_connected(self) -> None:
        if not self._connected:
            raise RuntimeError("simulator backend is not connected")
