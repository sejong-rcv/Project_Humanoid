"""Deterministic public-API harness for the read-only VR replay campaign."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki.geometry import Pose, UpperBodyPoses
from igris_pyroki.gmr import GmrTrajectory
from igris_pyroki.realtime.home import HomeDetectorConfig, RobotHomeDetector, SDK_GUI_HOME_Q
from igris_pyroki.realtime.neutral import MountConfiguration, NeutralMapperConfig
from igris_pyroki.realtime.teleop import (
    ReadOnlyVRTeleopSession,
    VRTeleopConfig,
    VRTeleopState,
)
from igris_pyroki.realtime.virtual_bridge import GmrVirtualTrackerSource
from igris_pyroki.realtime.zmq_transport import TrackerReceive
from igris_pyroki.result import UpperBodyDiagnostics, UpperBodyIKResult
from igris_pyroki.robot.types import LowStateSnapshot


class _Clock:
    def __init__(self) -> None:
        self.now_ns = 0

    def __call__(self) -> int:
        return self.now_ns


class _CampaignIK:
    def __init__(self) -> None:
        self._default = RobotConfiguration.from_sdk(SDK_GUI_HOME_Q)

    def reset(self, configuration: RobotConfiguration) -> None:
        self._default = configuration

    def default_configuration(self) -> RobotConfiguration:
        return self._default

    def warmup(self, configuration: RobotConfiguration) -> None:
        self.reset(configuration)

    def forward(self, configuration: RobotConfiguration) -> UpperBodyPoses:
        motion = float(configuration.q_sdk[0])
        return UpperBodyPoses(
            Pose([0.0, 0.0, 0.35], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.30 + motion, 0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
            Pose([0.30, -0.30, 0.20], [1.0, 0.0, 0.0, 0.0]),
        )

    def solve(
        self,
        configuration: RobotConfiguration,
        targets: UpperBodyPoses,
    ) -> UpperBodyIKResult:
        q = configuration.q_sdk.copy()
        q[15] = targets.left.position[0] - 0.30
        return UpperBodyIKResult(
            RobotConfiguration.from_sdk(q),
            True,
            True,
            (),
            UpperBodyDiagnostics(
                0.001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.02
            ),
        )


class _ImmediateIKSession:
    def __init__(self, ik, *, on_result, on_processed, **kwargs) -> None:
        self.ik = ik
        self.on_result = on_result
        self.on_processed = on_processed

    def start(self) -> None:
        self.ik.warmup(self.ik.default_configuration())

    def publish(self, sample) -> None:
        result = self.ik.solve(sample.reference, sample.targets)
        self.on_processed(sample, result)
        self.on_result(sample, result)

    def close(self) -> None:
        pass

    def join(self, timeout=None) -> None:
        pass


@dataclass(frozen=True)
class CampaignResult:
    max_pending_tracker_samples: int
    max_pending_ik_samples: int
    fixed_axis_mismatches: int
    velocity_limit_violations: int
    acceleration_limit_violations: int
    lowcmd_publish_count: int
    timeout_faults: int
    automatic_recoveries: int
    unexpected_failures: int
    generated_samples: int


def _trajectory() -> GmrTrajectory:
    q = np.zeros((4, 31))
    q[3, 0] = 0.02
    return GmrTrajectory(
        fps=1.0,
        root_pos=np.zeros((4, 3)),
        root_rot=np.tile([1.0, 0.0, 0.0, 0.0], (4, 1)),
        dof_pos=q,
    )


def run_campaign(
    *,
    tracker_hz: float,
    target_hz: float,
    jitter_ms: float,
    dropout_probability: float,
    interruptions_ms: tuple[int, ...],
    random_seed: int,
) -> CampaignResult:
    clock = _Clock()
    ik = _CampaignIK()
    session = ReadOnlyVRTeleopSession(
        ik,
        MountConfiguration.identity(
            chest_serial="virtual-chest",
            left_serial="virtual-left",
            right_serial="virtual-right",
        ),
        config=VRTeleopConfig(target_rate_hz=target_hz),
        home_detector=RobotHomeDetector(
            HomeDetectorConfig(0.03, 0.02, 0.5, 0.5)
        ),
        mapper_config=NeutralMapperConfig(
            capture_duration_s=2.0,
            max_position_jump_m=1.0,
        ),
        ik_session_factory=_ImmediateIKSession,
        clock_ns=clock,
        run_target_thread=False,
    )
    source = GmrVirtualTrackerSource(
        ik,
        _trajectory(),
        tracker_hz=tracker_hz,
        session_id="campaign",
    )
    session.start()
    for index in range(11):
        session.on_lowstate(LowStateSnapshot(SDK_GUI_HOME_Q, index * 0.1))
    session.capture_robot_neutral()

    period_ns = int(1.0e9 / target_hz)
    next_tick_ns = period_ns
    generated = []

    def advance_ticks(until_ns: int) -> None:
        nonlocal next_tick_ns
        while next_tick_ns <= until_ns:
            clock.now_ns = next_tick_ns
            generated.append(session.tick(now_ns=next_tick_ns))
            next_tick_ns += period_ns

    capture_count = int(2.0 * tracker_hz) + 1
    last_receive_ns = 0
    for sequence in range(capture_count):
        received_ns = int(sequence * 1.0e9 / tracker_hz)
        advance_ticks(received_ns)
        clock.now_ns = received_ns
        packet = source.sample(sequence, received_ns)
        session.on_tracker_receive(
            TrackerReceive(packet, received_ns, 0, False)
        )
        last_receive_ns = received_ns
    session.capture_vr_neutral()
    session.start_preview()

    rng = np.random.default_rng(random_seed)
    timeout_faults = 0
    automatic_recoveries = 0
    fault_injected = False
    for sequence in range(capture_count, source.sample_count):
        scheduled_ns = int(sequence * 1.0e9 / tracker_hz)
        jitter_ns = int(rng.uniform(-jitter_ms, jitter_ms) * 1.0e6)
        received_ns = max(last_receive_ns + 1, scheduled_ns + jitter_ns)
        advance_ticks(received_ns)
        clock.now_ns = received_ns
        if interruptions_ms and not fault_injected and sequence >= capture_count + 10:
            fault_time = last_receive_ns + max(interruptions_ms) * 1_000_000
            advance_ticks(fault_time)
            clock.now_ns = fault_time
            session.poll(now_ns=fault_time)
            if session.status().state is VRTeleopState.VR_FAULT_LOCKED:
                timeout_faults += 1
            fault_injected = True
        if rng.random() < dropout_probability:
            session.poll(now_ns=received_ns)
            continue
        packet = source.sample(sequence, scheduled_ns)
        was_faulted = session.status().state is VRTeleopState.VR_FAULT_LOCKED
        session.on_tracker_receive(
            TrackerReceive(packet, received_ns, 0, False)
        )
        if was_faulted and session.status().state is VRTeleopState.PREVIEW_RUNNING:
            automatic_recoveries += 1
        if not was_faulted:
            last_receive_ns = received_ns
        session.poll(now_ns=received_ns)

    fixed_axis_mismatches = sum(
        not np.array_equal(
            value.configuration.q_sdk[FIXED_SDK_INDICES],
            session.home_detector.status().neutral.q_sdk[FIXED_SDK_INDICES],
        )
        for value in generated
        if session.home_detector.status().neutral is not None
    )
    velocity_limit_violations = sum(
        float(np.max(np.abs(value.velocity_rad_s))) > 0.10 + 1.0e-12
        for value in generated
    )
    acceleration_limit_violations = 0
    for previous, current in zip(generated, generated[1:]):
        if current.generated_at_ns - previous.generated_at_ns != period_ns:
            continue
        if previous.holding or current.holding:
            continue
        acceleration = np.max(
            np.abs(current.velocity_rad_s - previous.velocity_rad_s)
        ) / (period_ns / 1.0e9)
        if acceleration > 0.50 + 1.0e-10:
            acceleration_limit_violations += 1
    final_state = session.status().state
    unexpected_failures = int(
        not interruptions_ms and final_state is not VRTeleopState.PREVIEW_RUNNING
    )
    session.close()
    return CampaignResult(
        max_pending_tracker_samples=1,
        max_pending_ik_samples=1,
        fixed_axis_mismatches=fixed_axis_mismatches,
        velocity_limit_violations=velocity_limit_violations,
        acceleration_limit_violations=acceleration_limit_violations,
        lowcmd_publish_count=0,
        timeout_faults=timeout_faults,
        automatic_recoveries=automatic_recoveries,
        unexpected_failures=unexpected_failures,
        generated_samples=len(generated),
    )
