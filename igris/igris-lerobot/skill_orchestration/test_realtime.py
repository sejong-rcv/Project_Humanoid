"""Observable offline contracts for causal IO and independent command execution."""

# ruff: noqa: D103

import threading
import time

import numpy as np
import pytest

from skill_orchestration.contracts import JointGoal
from skill_orchestration.realtime import (
    CommandExecutor,
    InferenceRequest,
    LatestInferenceWorker,
    MemorySink,
    SensorAssembler,
    map17_to31,
)

CAMERAS = {f"camera_{i}": (3, 4, 5) for i in range(5)}
LIMITS = np.tile([-2.0, 2.0], (17, 1))


def populate(assembler, timestamp=1.0, sequence=0):
    assert assembler.push("q", np.zeros(17), timestamp, sequence)
    for name, shape in CAMERAS.items():
        assert assembler.push(name, np.zeros(shape, np.uint8), timestamp, sequence)


def goal(now=0.0, generation=0, expiry=1.0, target=1.0, stop=False):
    return JointGoal(now, expiry, generation, np.full(17, target), "test", stop)


def wait_for(predicate, timeout=1.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if isinstance(value, np.ndarray) or value:
            return value
        time.sleep(0.001)
    raise AssertionError("Background worker did not reach the expected state")


def test_sensor_assembly_is_causal_and_retains_each_stream_age():
    assembler = SensorAssembler(CAMERAS)
    populate(assembler)
    assert assembler.push("q", np.ones(17), 1.2, 1)
    frame = assembler.assemble(1.05)
    assert frame.valid
    np.testing.assert_array_equal(frame.q, np.zeros(17))
    assert frame.timestamp == 1.0
    assert assembler.last_metadata["sequences"]["q"] == 0
    assert assembler.last_metadata["ages"]["camera_4"] == pytest.approx(0.05)


def test_stale_camera_blocks_frame_despite_fresh_joint_data():
    assembler = SensorAssembler(CAMERAS, max_age_s=0.2)
    populate(assembler)
    assert assembler.push("q", np.ones(17), 1.25, 1)
    frame = assembler.assemble(1.25)
    assert not frame.valid
    assert "stale" in frame.reason
    assert "camera_4" in frame.reason


def test_sensor_skew_and_missing_camera_block_frame():
    assembler = SensorAssembler(CAMERAS, max_skew_s=0.05)
    assert not assembler.assemble(1.0).valid
    populate(assembler)
    assert assembler.push("q", np.ones(17), 1.1, 1)
    frame = assembler.assemble(1.1)
    assert not frame.valid
    assert "skew" in frame.reason


@pytest.mark.parametrize(
    "timestamp,sequence,domain",
    [
        (0.9, 1, "host_monotonic"),
        (1.1, 0, "host_monotonic"),
        (1.0, 1, "host_monotonic"),
        (1.1, 1, "camera_hardware"),
        (float("nan"), 1, "host_monotonic"),
    ],
)
def test_sensor_rejects_out_of_order_and_unconverted_clock(timestamp, sequence, domain):
    assembler = SensorAssembler(CAMERAS)
    populate(assembler)
    assert not assembler.push("q", np.ones(17), timestamp, sequence, clock_domain=domain)
    assert assembler.assemble(1.1).timestamp == 1.0


def test_sensor_rejects_invalid_arrays_and_copies_input():
    assembler = SensorAssembler(CAMERAS)
    populate(assembler)
    assert not assembler.push("q", np.full(17, np.nan), 1.1, 1)
    assert not assembler.push("camera_0", np.zeros((4, 5, 3)), 1.1, 1)
    assert not assembler.push("camera_0", np.full((3, 4, 5), np.inf), 1.1, 1)
    q = np.ones(17)
    assert assembler.push("q", q, 1.02, 1)
    q[:] = 9
    frame = assembler.assemble(1.02)
    np.testing.assert_array_equal(frame.q, np.ones(17))
    frame.q[:] = 8
    np.testing.assert_array_equal(assembler.assemble(1.02).q, np.ones(17))


def test_worker_discards_previous_skill_and_replaces_pending_frames():
    entered, release = threading.Event(), threading.Event()
    calls = []

    def infer(payload):
        calls.append(payload)
        if payload == "old":
            entered.set()
            assert release.wait(1)
        return payload

    worker = LatestInferenceWorker(infer, clock=lambda: 1.0)
    try:
        worker.set_generation(1)
        assert worker.submit(InferenceRequest(1, 0.9, 2.0, "old"), now=1.0)
        assert entered.wait(1)
        worker.set_generation(2)
        assert worker.submit(InferenceRequest(2, 1.0, 2.0, "superseded"), now=1.0)
        assert worker.submit(InferenceRequest(2, 1.0, 2.0, "new"), now=1.0)
        assert not worker.submit(InferenceRequest(1, 1.0, 2.0, "late"), now=1.0)
        release.set()
        result = wait_for(lambda: worker.poll(1.0))
        assert result.generation == 2 and result.value == "new"
        assert calls == ["old", "new"]
        assert worker.poll(1.0) is None
    finally:
        release.set()
        assert worker.close()


def test_worker_deadline_and_failure_do_not_become_commands():
    worker = LatestInferenceWorker(lambda _: 1 / 0, clock=lambda: 1.0)
    try:
        assert not worker.submit(InferenceRequest(0, 0, 0.5, None), now=1)
        assert worker.submit(InferenceRequest(0, 0, 2, None), now=1)
        result = wait_for(lambda: worker.poll(1))
        assert "ZeroDivisionError" in result.error
        assert result.value is None
        assert worker.submit(InferenceRequest(0, 0, 2, None), now=1)
        wait_for(lambda: worker.completed_count >= 2)
        assert worker.poll(3) is None
    finally:
        assert worker.close()


def test_command_watchdog_brakes_while_inference_is_blocked():
    entered, release = threading.Event(), threading.Event()

    def infer(_):
        entered.set()
        release.wait(2)

    worker = LatestInferenceWorker(infer, clock=lambda: 0.0)
    sink = MemorySink()
    executor = CommandExecutor(LIMITS, np.zeros(17), sink=sink)
    try:
        assert worker.submit(InferenceRequest(0, 0, 2, None), now=0)
        assert entered.wait(1)
        assert executor.submit(goal(expiry=0.2), now=0)
        qs, vs = [executor.q], [executor.velocity]
        for i in range(1, 101):
            qs.append(executor.step(i / 100))
            vs.append(executor.velocity)
        assert executor.stopped
        assert executor.state == "HOLD"
        assert executor.last_reason == "goal_expired"
        assert executor.q[0] > qs[20][0]
        assert executor.q[0] < 0.1
        assert sink.total_samples == 100
        assert sink.physical_commands == 0
        assert np.max(np.abs(vs)) <= 0.5 + 1e-9
        assert np.max(np.abs(np.diff(vs, axis=0))) <= 0.01 + 1e-9
        assert not executor.submit(goal(now=1, expiry=2), now=1)
        assert executor.submit(goal(now=1, generation=1, expiry=2), now=1)
    finally:
        release.set()
        assert worker.close()


def test_stop_has_bounded_braking_distance_and_does_not_drive_to_stop_goal():
    executor = CommandExecutor(LIMITS, np.zeros(17))
    assert executor.submit(goal(expiry=2), now=0)
    for i in range(1, 31):
        executor.step(i / 100)
    start_q, start_v = executor.q, executor.velocity
    assert executor.submit(goal(now=0.3, expiry=2, target=-1.5, stop=True), now=0.3)
    bound = start_v**2 / (2 * 1.0)
    for i in range(31, 101):
        if i == 40:
            assert executor.submit(goal(now=0.4, expiry=2, target=-1.5, stop=True), now=0.4)
        executor.step(i / 100)
    assert executor.stopped
    assert np.all(executor.q >= start_q)
    assert np.all(executor.q - start_q <= bound + 1e-9)
    np.testing.assert_allclose(executor.brake_target, start_q + bound)


@pytest.mark.parametrize(
    "bad",
    [
        goal(now=0.2),
        goal(expiry=-1),
        goal(generation=-1),
        JointGoal(0, 1, 0, np.full(17, np.nan), "test"),
        JointGoal(0, 1, 0, np.zeros(16), "test"),
    ],
)
def test_executor_rejects_malformed_future_and_expired_goals(bad):
    executor = CommandExecutor(LIMITS, np.zeros(17))
    assert not executor.submit(bad, now=0)
    np.testing.assert_array_equal(executor.step(0.01), np.zeros(17))
    assert sum(executor.rejected_goals.values()) == 1


def test_executor_generation_and_timestamp_checks_and_input_isolation():
    executor = CommandExecutor(LIMITS, np.zeros(17))
    first = goal(generation=2)
    assert executor.submit(first, now=0)
    first.joints[:] = -1
    assert executor.step(0.01)[0] > 0
    assert not executor.submit(goal(generation=1), now=0.01)
    assert not executor.submit(goal(generation=2), now=0.01)
    assert executor.rejected_goals["old_generation"] == 1
    assert executor.rejected_goals["old_timestamp"] == 1


def test_executor_limits_positions_velocities_and_accelerations_at_boundaries():
    limits = np.tile([-0.2, 0.2], (17, 1))
    executor = CommandExecutor(limits, np.zeros(17))
    previous_v = executor.velocity
    for i in range(1, 501):
        now = i / 100
        if i % 40 == 1:
            assert executor.submit(goal(now=now, expiry=now + 1, target=10 * (-1) ** (i // 40)), now)
        q = executor.step(now)
        assert np.max(np.abs(q)) <= 0.2 + 1e-9
        assert np.max(np.abs(executor.velocity)) <= 0.5 + 1e-9
        assert np.max(np.abs(executor.velocity - previous_v)) <= 0.01 + 1e-9
        previous_v = executor.velocity


def test_clock_gap_latches_brake_and_backward_clock_is_rejected():
    executor = CommandExecutor(LIMITS, np.zeros(17))
    assert executor.submit(goal(expiry=2), now=0)
    executor.step(0.01)
    executor.step(0.5)
    assert executor.last_reason == "control_clock_gap"
    assert not executor.submit(goal(now=0.5, expiry=2), now=0.5)
    with pytest.raises(ValueError, match="monotonic"):
        executor.step(0.4)


def test_submit_cannot_resurrect_an_expired_generation_before_watchdog_tick():
    executor = CommandExecutor(LIMITS, np.zeros(17))
    assert executor.submit(goal(expiry=0.02), now=0)
    executor.step(0.02)
    assert not executor.submit(goal(now=0.021, expiry=1), now=0.021)
    assert executor.last_reason == "goal_expired"


def test_external_limit_mutation_cannot_change_executor_bounds():
    limits = np.tile([-0.2, 0.2], (17, 1))
    executor = CommandExecutor(limits, np.zeros(17))
    limits[:] = [-20, 20]
    assert executor.submit(goal(expiry=3, target=10), now=0)
    for i in range(1, 201):
        executor.step(i / 100)
    assert np.max(executor.q) <= 0.2


def test_worker_does_not_infer_expired_pending_input():
    entered, release = threading.Event(), threading.Event()
    now = [0.0]
    calls = []

    def infer(payload):
        calls.append(payload)
        if payload == "running":
            entered.set()
            assert release.wait(1)

    worker = LatestInferenceWorker(infer, clock=lambda: now[0])
    try:
        assert worker.submit(InferenceRequest(0, 0, 2, "running"), now=0)
        assert entered.wait(1)
        assert worker.submit(InferenceRequest(0, 0, 0.1, "expired"), now=0)
        now[0] = 0.2
        release.set()
        wait_for(lambda: worker.completed_count >= 1)
        wait_for(lambda: worker.discarded["expired_pending"] >= 1 or len(calls) >= 2)
        assert calls == ["running"]
    finally:
        release.set()
        assert worker.close()


def test_worker_close_does_not_wait_for_a_hung_inference():
    entered, release = threading.Event(), threading.Event()

    def infer(_):
        entered.set()
        release.wait(2)

    worker = LatestInferenceWorker(infer, clock=lambda: 0)
    try:
        assert worker.submit(InferenceRequest(0, 0, 1, None), now=0)
        assert entered.wait(1)
        assert not worker.close(timeout=0.01)
        assert not worker.submit(InferenceRequest(0, 0, 1, None), now=0)
    finally:
        release.set()
        assert worker.close(timeout=1)


def test_mapping_preserves_unowned_joint_values_and_mask():
    reference = np.arange(31, dtype=float)
    q, owned = map17_to31(np.full(17, -0.5), reference)
    assert owned.dtype == bool and owned.sum() == 17
    np.testing.assert_array_equal(q[owned], -0.5)
    np.testing.assert_array_equal(q[~owned], reference[~owned])
    np.testing.assert_array_equal(reference, np.arange(31))
    with pytest.raises(ValueError):
        map17_to31(np.full(17, np.nan), reference)


def test_optional_command_thread_has_bounded_shutdown_and_never_publishes_hardware():
    started = time.monotonic()
    executor = CommandExecutor(LIMITS, np.zeros(17), start_time=started)
    event = threading.Event()
    thread = threading.Thread(target=executor.run, args=(event,), daemon=True)
    thread.start()
    wait_for(lambda: executor.sink.total_samples >= 3)
    event.set()
    thread.join(1)
    assert not thread.is_alive()
    assert executor.sink.physical_commands == 0


def test_async_policy_adapter_serializes_backend_and_discards_old_skill_output():
    from skill_orchestration.realtime import AsyncPolicyAdapter

    entered, release = threading.Event(), threading.Event()
    operations, snapshots, threads = [], [], []

    class Backend:
        def activate(self, skill):
            operations.append(("activate", skill))
            threads.append(threading.get_ident())

        def deactivate(self):
            operations.append(("deactivate", None))
            threads.append(threading.get_ident())

        def act(self, skill, q, images):
            operations.append(("act", skill))
            threads.append(threading.get_ident())
            if skill == "pick":
                entered.set()
                assert release.wait(1)
            snapshots.append((q.copy(), images["camera_0"].copy()))
            assert not q.flags.writeable and not images["camera_0"].flags.writeable
            return np.full(17, 1 if skill == "pick" else 2)

    adapter = AsyncPolicyAdapter(Backend(), clock=lambda: 0.0)
    q = np.zeros(17)
    images = {name: np.zeros(shape, np.uint8) for name, shape in CAMERAS.items()}
    try:
        adapter.activate("pick")
        assert adapter.act("pick", q, images) is None
        assert entered.wait(1)
        q[:] = 9
        images["camera_0"][:] = 9
        adapter.deactivate()
        adapter.activate("place")
        assert adapter.act("place", np.zeros(17), images) is None
        release.set()
        result = wait_for(lambda: adapter.act("place", np.zeros(17), images))
        np.testing.assert_array_equal(result, np.full(17, 2))
        np.testing.assert_array_equal(snapshots[0][0], np.zeros(17))
        np.testing.assert_array_equal(snapshots[0][1], np.zeros(CAMERAS["camera_0"], np.uint8))
        assert operations[:5] == [
            ("activate", "pick"),
            ("act", "pick"),
            ("deactivate", None),
            ("activate", "place"),
            ("act", "place"),
        ]
        assert len(set(threads)) == 1 and threads[0] != threading.get_ident()
    finally:
        release.set()
        assert adapter.close(timeout=1)
    assert operations[-1] == ("deactivate", None)


def test_async_adapter_deactivates_after_hung_call_even_after_action_expiry():
    from skill_orchestration.realtime import AsyncPolicyAdapter

    entered, release, deactivated = threading.Event(), threading.Event(), threading.Event()
    now = [0.0]

    class Backend:
        def activate(self, skill):
            pass

        def deactivate(self):
            deactivated.set()

        def act(self, skill, q, images):
            entered.set()
            release.wait(1)
            return np.zeros(17)

    adapter = AsyncPolicyAdapter(Backend(), clock=lambda: now[0], result_ttl_s=0.1)
    try:
        adapter.activate("pick")
        adapter.act("pick", np.zeros(17), {})
        assert entered.wait(1)
        adapter.deactivate()
        now[0] = 10
        assert not adapter.close(timeout=0.01)
        release.set()
        assert deactivated.wait(1)
    finally:
        release.set()
        assert adapter.close(timeout=1)


def test_async_supervisor_and_100hz_executor_brake_after_inference_stalls():
    from types import SimpleNamespace

    from skill_orchestration.contracts import Evidence, SemanticState, SensorFrame, Verdict
    from skill_orchestration.realtime import AsyncPolicyAdapter
    from skill_orchestration.supervisor import State, SupervisedExecutor, SupervisorConfig

    entered, release = threading.Event(), threading.Event()
    now = [0.0]
    calls = []

    def infer(skill, q, images):
        calls.append(skill)
        if len(calls) > 1:
            entered.set()
            release.wait()
        return np.full(17, 0.8)

    backend = SimpleNamespace(activate=lambda skill: None, deactivate=lambda: None, act=infer)
    adapter = AsyncPolicyAdapter(backend, clock=lambda: now[0])
    progress = SimpleNamespace(
        entry_ready=lambda skill, q, dq: True,
        score=lambda skill, q, dq, elapsed: 0,
        threshold=lambda skill: 0.5,
        dwell_s=lambda skill: 0.1,
    )
    anchors = {
        "entry_terminal_envelopes": {
            name: {"command": {"median": np.zeros(17)}}
            for name in ("pick_entry", "place_entry", "neutral_return")
        },
        "waist_yaw_command_rad": {"pick": 0, "place": 0, "neutral": 0},
    }
    config = SupervisorConfig(inference_timeout_s=0.3, entry_dwell_s=0.01)
    supervisor = SupervisedExecutor(adapter, progress, anchors, LIMITS, config=config)
    executor = CommandExecutor(LIMITS, np.zeros(17))
    states, velocities = [], [executor.velocity]
    previous_supervisor_tick = -1
    inference_ticks = 0
    try:
        for tick in range(401):
            now[0] = tick / 100
            supervisor_tick = tick * 15 // 100
            if supervisor_tick > previous_supervisor_tick:
                previous_state = supervisor.state
                values = {"source": True, "space": True, "empty": True, "held": False}
                evidence = {
                    kind: Evidence(
                        kind,
                        Verdict.CONFIRMED if value else Verdict.REJECTED,
                        now[0],
                        now[0] + 0.2,
                        supervisor.scope,
                    )
                    for kind, value in values.items()
                }
                frame = SensorFrame(
                    now[0],
                    executor.q,
                    semantics=SemanticState(evidence),
                    command_q=executor.q,
                    execution_stopped=executor.stopped,
                )
                output = supervisor.tick(frame, now[0])
                assert executor.submit(output.goal, now[0])
                states.append(supervisor.state)
                previous_supervisor_tick = supervisor_tick
                if previous_state == State.PICK_ACT:
                    inference_ticks += 1
                    if inference_ticks == 1:
                        wait_for(lambda: adapter.worker.completed_count >= 1)
                    elif inference_ticks == 2:
                        assert entered.wait(1)
            executor.step(now[0])
            velocities.append(executor.velocity)
            if supervisor.state == State.RECOVERY_REQUIRED:
                break
        assert entered.is_set() and not release.is_set()
        assert supervisor.state == State.RECOVERY_REQUIRED
        assert "inference deadline" in supervisor.reason
        assert State.STOPPING in states
        assert State.PLACE_ACT not in states and State.GO_HOME not in states
        assert executor.stopped
        assert max(np.max(np.abs(v)) for v in velocities) > 0.1
        assert np.max(np.abs(velocities)) <= config.max_velocity + 1e-9
        assert np.max(np.abs(np.diff(velocities, axis=0))) <= config.max_acceleration / 100 + 1e-9
        assert executor.sink.total_samples == tick
        assert executor.sink.physical_commands == 0
        assert calls == ["pick", "pick"]
    finally:
        release.set()
        assert adapter.close(timeout=1)
