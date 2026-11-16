import math
from pathlib import Path
import re

import pytest

from igris_core import (
    DeterministicMitTransport,
    ManufacturerSimBackend,
    Robot,
    SimulatorTransport,
)


class StructuralSimulatorTransport:
    """Protocol-compatible fixture whose lifecycle telemetry stays stale."""

    def __init__(self, *, services=()):
        self.fixed_timestep_s = 0.01
        self.seed = 19
        self.last_lowcmd = None
        self._inner = DeterministicMitTransport(
            fixed_timestep_s=self.fixed_timestep_s,
            seed=self.seed,
        )
        self._services = set(services)
        self.reported_lifecycle = {
            "initialized": False,
            "torque_on": False,
            "mode": "NOT_READY",
            "home_progress": 0,
            "need_to_go_home": True,
        }

    def connect(self):
        self._inner.connect()

    def close(self):
        self._inner.close()

    def clock(self):
        return self._inner.clock()

    def advance(self, dt):
        self._inner.advance(dt)

    def snapshot(self):
        return {**self._inner.snapshot(), **self.reported_lifecycle}

    def supports_service(self, name):
        return name in self._services

    def command(self, name):
        transitions = {
            "init": {"initialized": True},
            "torque_on": {"torque_on": True, "mode": "IDLE"},
            "home": {
                "mode": "HIGH_MOTION_STANDBY",
                "home_progress": 1,
                "need_to_go_home": False,
            },
            "standby": {"mode": "WALK_HIGH_MOTION_STANDBY"},
            "low": {"mode": "LOW"},
            "walk": {"mode": "WALK_LOW"},
            "hold": {"mode": "STOP"},
            "stop": {"mode": "STOP"},
        }
        self.reported_lifecycle.update(transitions[name])
        return self.clock()

    def claim_writer(self, owner):
        self._inner.claim_writer(owner)

    def release_writer(self, owner):
        self._inner.release_writer(owner)

    def has_other_writer(self, owner):
        return self._inner.has_other_writer(owner)

    def publish(self, command):
        self._inner.publish(command)
        self.last_lowcmd = self._inner.last_lowcmd


def lowcmd(**changes):
    command = {
        "q": [index / 100.0 for index in range(31)],
        "dq": [index / 1000.0 for index in range(31)],
        "tau": [-index / 1000.0 for index in range(31)],
        "kp": [10.0 + index for index in range(31)],
        "kd": [0.5 + index / 100.0 for index in range(31)],
        "kinematic_modes": [0, 1, 0, 1, 0],
    }
    command.update(changes)
    return command


def ready_backend(transport=None):
    backend = ManufacturerSimBackend(
        transport=transport
        or DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    )
    backend.connect()
    backend.command("init")
    backend.command("torque_on")
    home_at = backend.command("home")
    backend.wait_home(after=home_at)
    backend.command("low")
    backend.wait_low(settle_s=0.01)
    return backend


def test_transport_protocol_and_seed_are_deterministic():
    first = DeterministicMitTransport(fixed_timestep_s=0.01, seed=7)
    second = DeterministicMitTransport(fixed_timestep_s=0.01, seed=7)
    different = DeterministicMitTransport(fixed_timestep_s=0.01, seed=8)

    assert isinstance(first, SimulatorTransport)
    assert first.inertia == second.inertia
    assert first.inertia != different.inertia
    assert all(value > 0.0 for value in first.inertia)


def test_lowcmd_moves_feedback_only_when_time_advances():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    command = lowcmd(q=[-0.05] + [0.0] * 30, dq=[0.0] * 31, tau=[0.0] * 31)

    before_q = list(transport.q)
    before_dq = list(transport.dq)
    transport.publish(command)

    assert transport.q == before_q
    assert transport.dq == before_dq
    transport.advance(0.01)
    assert transport.q[0] < before_q[0]
    assert transport.dq[0] < before_dq[0]


def test_mit_step_uses_position_velocity_feedforward_and_semi_implicit_order():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    axis = 4
    transport.q[axis] = 0.25
    transport.dq[axis] = -0.4
    command = lowcmd(
        q=[0.0] * 31,
        dq=[0.0] * 31,
        tau=[0.0] * 31,
        kp=[0.0] * 31,
        kd=[0.0] * 31,
    )
    command["q"][axis] = 0.8
    command["dq"][axis] = 0.3
    command["tau"][axis] = 1.2
    command["kp"][axis] = 2.5
    command["kd"][axis] = 0.75

    expected_effort = 2.5 * (0.8 - 0.25) + 0.75 * (0.3 - (-0.4)) + 1.2
    expected_dq = -0.4 + expected_effort / transport.inertia[axis] * 0.01
    expected_q = 0.25 + expected_dq * 0.01

    transport.publish(command)
    transport.advance(0.01)

    assert transport.tau[axis] == pytest.approx(
        expected_effort, rel=0.0, abs=1e-15
    )
    assert transport.dq[axis] == pytest.approx(expected_dq, rel=0.0, abs=1e-15)
    assert transport.q[axis] == pytest.approx(expected_q, rel=0.0, abs=1e-15)


def test_virtual_clock_and_fixed_step_remainder_are_partition_equivalent():
    combined = DeterministicMitTransport(fixed_timestep_s=0.01, seed=5)
    partitioned = DeterministicMitTransport(fixed_timestep_s=0.01, seed=5)
    command = lowcmd(q=[0.1] * 31, dq=[0.2] * 31, tau=[0.3] * 31)
    combined.publish(command)
    partitioned.publish(command)

    combined.advance(0.025)
    for elapsed in (0.006, 0.004, 0.009, 0.006):
        before = partitioned.clock()
        partitioned.advance(elapsed)
        assert partitioned.clock() >= before

    assert combined.clock() == pytest.approx(0.025, abs=1e-15)
    assert partitioned.clock() == pytest.approx(combined.clock(), abs=1e-15)
    assert partitioned.q == pytest.approx(combined.q, abs=1e-15)
    assert partitioned.dq == pytest.approx(combined.dq, abs=1e-15)
    assert partitioned.tau == pytest.approx(combined.tau, abs=1e-15)

    before_remainder = list(combined.q)
    combined.advance(0.004)
    assert combined.clock() == pytest.approx(0.029, abs=1e-15)
    assert combined.q == before_remainder
    combined.advance(0.001)
    assert combined.clock() == pytest.approx(0.03, abs=1e-15)
    assert combined.q != before_remainder


def test_simulator_applies_robot_lowcmd_through_mit_dynamics():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    backend = ManufacturerSimBackend(transport=transport)

    with Robot(
        backend=backend,
        execution_profile="sim",
        minimum_motion_duration_s=0.2,
        max_velocity_rad_s=1.0,
    ) as robot:
        robot.initialize()
        robot.prepare(mode="low")
        with robot.motion(safety="none", tracking_error_gate=False) as motion:
            motion.move_by({"left_shoulder_pitch": -0.05}, duration=0.2)
        before = transport.q[15]
        transport.advance(0.2)

    assert transport.q[15] < before
    assert transport.last_lowcmd["q"][15] == pytest.approx(-0.05)
    assert transport.last_lowcmd["q"][0] == 0.0


def test_simulator_lifecycle_holds_stops_and_releases_writer():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    backend = ManufacturerSimBackend(transport=transport)

    with Robot(backend=backend, execution_profile="sim") as robot:
        report = robot.initialize()
        assert report["initialized"] is True
        assert report["torque_on"] is True
        assert report["home_progress"] == 1
        assert report["need_to_go_home"] is False
        robot.prepare(mode="low")
        with robot.motion(safety="none", tracking_error_gate=False) as motion:
            motion.wait(0.05)

    state = backend.snapshot()
    assert state["mode"] == "STOP"
    assert state["real"] is False
    assert state["environment"] == "SIM"
    assert state["adapter_ready"] is False
    assert state["runtime_verified"] is False
    assert state["other_writer"] is False


def test_simulator_walk_low_lifecycle_accepts_lowcmd_stream():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    backend = ManufacturerSimBackend(transport=transport)

    with Robot(
        backend=backend,
        execution_profile="sim",
        minimum_motion_duration_s=0.2,
        max_velocity_rad_s=1.0,
    ) as robot:
        robot.initialize()
        report = robot.prepare(mode="walk_low")
        assert report["mode"] == "WALK_LOW"
        assert report["prepared_mode"] == "walk_low"
        with robot.motion(safety="none", tracking_error_gate=False) as motion:
            motion.move_by({"left_shoulder_pitch": -0.05}, duration=0.2)

    assert transport.last_lowcmd["q"][15] == pytest.approx(-0.05)
    assert backend.snapshot()["mode"] == "STOP"


def test_absent_service_emulation_overrides_stale_structural_transport_state():
    transport = StructuralSimulatorTransport()
    assert isinstance(transport, SimulatorTransport)
    backend = ManufacturerSimBackend(transport=transport)

    with Robot(backend=backend, execution_profile="sim") as robot:
        initialized = robot.initialize()
        assert initialized["initialized"] is True
        assert initialized["torque_on"] is True
        assert initialized["mode"] == "HIGH_MOTION_STANDBY"
        robot.prepare(mode="low")
        assert backend.snapshot()["mode"] == "LOW"
        with robot.motion(safety="none", tracking_error_gate=False) as motion:
            motion.wait(0.01)

    state = backend.snapshot()
    assert state["mode"] == "STOP"
    assert state["services_emulated"] is True
    assert set(state["emulated_services"]) == {
        "init", "torque_on", "home", "standby", "low", "walk", "hold", "stop"
    }
    assert transport.reported_lifecycle["mode"] == "NOT_READY"


def test_service_capability_metadata_reflects_transport_support():
    transport = StructuralSimulatorTransport(services={
        "init", "torque_on", "home", "standby", "low", "walk", "hold", "stop"
    })
    backend = ManufacturerSimBackend(transport=transport)
    assert backend.capabilities.services_emulated is False
    backend.connect()
    try:
        backend.command("init")
        backend.command("torque_on")
        backend.command("home")
        backend.command("low")
        state = backend.snapshot()
        assert state["initialized"] is True
        assert state["torque_on"] is True
        assert state["mode"] == "LOW"
        assert state["services_emulated"] is False
        assert state["emulated_services"] == []
        assert backend.last_response["emulated"] is False
    finally:
        backend.close()


def test_partial_service_emulation_synchronizes_supported_lifecycle_fields():
    transport = StructuralSimulatorTransport(services={"init", "home", "hold"})
    backend = ManufacturerSimBackend(transport=transport)
    backend.connect()
    try:
        backend.command("init")
        backend.command("torque_on")
        backend.command("home")
        backend.command("low")
        state = backend.snapshot()
        assert state["initialized"] is True
        assert state["torque_on"] is True
        assert state["mode"] == "LOW"
        assert set(state["emulated_services"]) == {
            "torque_on", "standby", "low", "walk", "stop",
        }
        backend.hold()
        assert backend.snapshot()["mode"] == "STOP"
    finally:
        backend.close()


def test_full_axis_order_values_and_kinematic_modes_are_preserved():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    backend = ready_backend(transport)
    command = lowcmd()
    try:
        backend.acquire()
        backend.publish(command)
        state = backend.snapshot()
    finally:
        backend.hold()
        backend.close()

    assert transport.axis_ids == tuple(range(31))
    assert transport.last_lowcmd["motor_ids"] == list(range(31))
    for field in ("q", "dq", "tau", "kp", "kd", "kinematic_modes"):
        assert transport.last_lowcmd[field] == command[field]
    assert state["command_q"] == command["q"]
    assert state["kinematic_modes"] == command["kinematic_modes"]


def test_robot_preserves_untouched_axis_command_references():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=3)
    backend = ManufacturerSimBackend(transport=transport)
    with Robot(
        backend=backend,
        execution_profile="sim",
        minimum_motion_duration_s=0.2,
        max_velocity_rad_s=1.0,
    ) as robot:
        robot.initialize()
        robot.prepare(mode="low")
        reference = backend.snapshot()["command_q"]
        with robot.motion(safety="none", tracking_error_gate=False) as motion:
            motion.move_by({"left_shoulder_pitch": -0.05}, duration=0.2)

    assert all(
        transport.last_lowcmd["q"][axis] == reference[axis]
        for axis in range(31)
        if axis != 15
    )


def test_stale_telemetry_rejects_publish():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    backend = ready_backend(transport)
    try:
        backend.acquire()
        transport.fresh = False
        with pytest.raises(RuntimeError, match="fresh simulator telemetry"):
            backend.publish(lowcmd())
    finally:
        transport.fresh = True
        backend.hold()
        backend.close()


def test_second_writer_is_rejected():
    transport = DeterministicMitTransport(fixed_timestep_s=0.01, seed=0)
    first = ready_backend(transport)
    second = ready_backend(transport)
    try:
        first.acquire()
        assert second.snapshot()["other_writer"] is True
        with pytest.raises(RuntimeError, match="another LowCmd writer"):
            second.acquire()
    finally:
        first.hold()
        first.close()
        second.close()


@pytest.mark.parametrize("field", ["q", "dq", "tau", "kp", "kd"])
def test_lowcmd_rejects_incomplete_vectors(field):
    command = lowcmd()
    command[field] = command[field][:-1]
    with pytest.raises(ValueError, match="31 finite"):
        DeterministicMitTransport().publish(command)


@pytest.mark.parametrize("field", ["q", "dq", "tau", "kp", "kd"])
def test_lowcmd_rejects_non_finite_vectors(field):
    command = lowcmd()
    command[field][12] = math.nan
    with pytest.raises(ValueError, match="finite"):
        DeterministicMitTransport().publish(command)


def test_lowcmd_accepts_zero_kp_and_kd():
    transport = DeterministicMitTransport()
    command = lowcmd(kp=[0.0] * 31, kd=[0.0] * 31)
    transport.publish(command)
    assert transport.last_lowcmd["kp"] == [0.0] * 31
    assert transport.last_lowcmd["kd"] == [0.0] * 31


@pytest.mark.parametrize("field", ["kp", "kd"])
def test_lowcmd_rejects_negative_gain(field):
    command = lowcmd()
    command[field][0] = -1e-12
    with pytest.raises(ValueError, match="non-negative finite"):
        DeterministicMitTransport().publish(command)


@pytest.mark.parametrize(
    "modes",
    ([0, 1, 0, 1], [0, 1, 2, 1, 0], [0, 1, math.nan, 1, 0]),
)
def test_lowcmd_rejects_invalid_kinematic_modes(modes):
    with pytest.raises(ValueError, match="kinematic_modes"):
        DeterministicMitTransport().publish(lowcmd(kinematic_modes=modes))


def test_backend_requires_acquire_before_publish():
    backend = ready_backend()
    try:
        with pytest.raises(RuntimeError, match="publisher is inactive"):
            backend.publish(lowcmd())
    finally:
        backend.hold()
        backend.close()


def test_simulator_implementation_has_no_direct_state_write_escape_hatch():
    source = (
        Path(__file__).parents[1] / "igris_core" / "simulation" / "backend.py"
    ).read_text(encoding="utf-8")
    forbidden = re.compile(
        r'q\s*=\s*command\["q"\]|q' + "pos" + r'\s*=|set_' + "q" +
        "pos|tele" + "port"
    )
    assert forbidden.search(source) is None
