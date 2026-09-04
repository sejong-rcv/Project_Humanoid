"""One command: follow a VR ZMQ pose stream with the IGRIS-C inside ``sim_local``.

Glue only -- the pieces are :class:`~igris_ik.realtime.zmq_source.ZmqPoseSubscriber` (the
headset stream, pelvis frame) and :class:`~igris_ik.gui.robot_monitor.RobotMonitor` (IK ghost,
arm/waist command loop, viser panel). What this module adds is the startup order a live sim
run needs: state before arm, arm before the walk mode, and a hold whenever the stream stalls.

**Sim only.** It switches the controller's mode (``ctl.sh mode lowwalk``), which the monitor
deliberately never does -- see README "안전 규칙" 1.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
import subprocess
import time

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.ik import UpperBodyIK
from igris_ik.ik_config import IKConfig
from igris_ik.realtime.robot_control import ControlConfig
from igris_ik.realtime.zmq_source import ZmqPoseSubscriber
from igris_ik.realtime.zmq_track import RESIDUAL_WINDOW, _percentile

# the sim_local stack next to this package (editable install); a wheel install has neither
# script, and both are only used when they exist
SIM_LOCAL = Path(__file__).resolve().parents[4] / "sim_local"
STATE_ENDPOINT = "tcp://172.17.0.2:5560"
CMD_ENDPOINT = "tcp://172.17.0.2:5561"
# robotstate names arrive as ROBOT_STATE_<NAME>, so both are matched as substrings
STANDING_MODE = "HIGH_MOTION_STANDBY"
WALK_MODE = "WALK_LOW"
# a stream gap longer than this drops the arms back to hold; the bridge keeps republishing
FRAME_GAP_S = 1.0
FIRST_FRAME_TIMEOUT_S = 10.0
CALIBRATION_WARN_M = 0.5


def run_vr_teleop_sim(
    address: str,
    port: int,
    *,
    state_endpoint: str = STATE_ENDPOINT,
    cmd_endpoint: str = CMD_ENDPOINT,
    viser_port: int = 8083,
    slew_rad_s: float = 1.0,
    hand_mapping: str = "json",
    auto_mode_switch: bool = True,
    ctl_script: Path | str | None = SIM_LOCAL / "ctl.sh",
    bridge_script: Path | str | None = SIM_LOCAL / "start_dds_bridge.sh",
    duration_s: float | None = None,
    status_every_s: float = 2.0,
) -> dict:
    """Subscribe to ``tcp://address:port``, drive the sim robot, and return a run summary.

    Everything past ``port`` is a sim_local constant the CLI does not expose; the tests move
    the endpoints and the scripts, nothing else.
    """
    from igris_ik.gui.robot_monitor import RobotMonitor   # viser is an optional dependency

    endpoint = f"tcp://{address}:{port}"
    ik = UpperBodyIK(IKConfig(neck_mode="fixed", third_keypoint="torso"))
    ik.warmup(ik.default_configuration())
    defaults = ik.forward(ik.default_configuration())
    monitor = RobotMonitor(
        ik,
        state_endpoint,
        cmd_endpoint,
        port=viser_port,
        control=ControlConfig(slew_rad_s=slew_rad_s, command_waist=True),
        gravity_align=True,
    )
    print(f"Viser: {monitor.url}", flush=True)
    subscriber = None
    interrupted = False
    frames = timeouts = holds = resumes = 0
    sequence = 0
    reached_following = False
    residuals_mm: deque[float] = deque(maxlen=RESIDUAL_WINDOW)
    trips: list[str] = []
    started = time.monotonic()
    try:
        try:
            monitor.start(wait_for_state_s=3.0)
            if monitor.subscriber.last_state is None and _script(bridge_script) is not None:
                print(f"no robot state yet -- starting the bridge: {bridge_script}", flush=True)
                subprocess.run([str(bridge_script)], check=False)
                _wait_for_state(monitor, 5.0)
            if monitor.subscriber.last_state is None:
                raise RuntimeError(
                    f"no robot state on {state_endpoint}: "
                    "sim 스택(up.sh → start_sim → bringup)과 브리지를 먼저 올리세요"
                )
            robot_mode = monitor.subscriber.last_state.mode or ""
            if STANDING_MODE not in robot_mode and WALK_MODE not in robot_mode:
                raise RuntimeError(
                    f"robot mode {robot_mode!r}: 기립({STANDING_MODE}) 또는 {WALK_MODE} 에서만"
                    " 텔레옵한다 -- `SKIP_LOW=1 ./bringup.sh` 로 기립시키세요"
                )

            subscriber = ZmqPoseSubscriber(
                endpoint,
                hand_mapping=hand_mapping,
                head_default=defaults.head,
                torso_default=defaults.torso,
                recv_timeout_ms=100,
            )
            print(f"waiting up to {FIRST_FRAME_TIMEOUT_S:g} s for VR frames on {endpoint} ...", flush=True)
            sample = _first_sample(subscriber, monitor, ik)
            if sample is None:
                raise RuntimeError(f"no VR frames from {endpoint}")
            _report_calibration(sample, monitor, ik)
            sequence = sample.sequence

            monitor.sync_ik_to_robot()
            monitor.arm()
            if STANDING_MODE in robot_mode and auto_mode_switch:
                print(f"{robot_mode}: {ctl_script} mode lowwalk", flush=True)
                subprocess.run([str(ctl_script), "mode", "lowwalk"], check=True)
                if not _wait_for_mode(monitor, WALK_MODE, 5.0):
                    print(f"WARNING: {WALK_MODE} 로 안 바뀌었다 -- 팔 명령만 나간다", flush=True)
            monitor.follow()
            reached_following = True

            # The stream is already gravity-aligned pelvis (VR spec 2026-09-03), which is the
            # frame set_hand_targets reads, so the targets go straight through.
            started = time.monotonic()
            next_status = started + status_every_s
            last_frame_at = window_started = started
            window_frames = 0
            holding = False
            while duration_s is None or time.monotonic() - started < duration_s:
                sample = subscriber.receive(_reference(monitor, ik))
                now = time.monotonic()
                if sample is not None:
                    frames += 1
                    window_frames += 1
                    sequence = sample.sequence
                    last_frame_at = now
                    if holding:
                        holding = False
                        resumes += 1
                        monitor.follow()
                        print(f"VR frames back after {resumes} gap(s): FOLLOWING", flush=True)
                    monitor.set_hand_targets(
                        sample.targets.left, sample.targets.right, sample.targets.torso
                    )
                    residuals_mm.append(monitor.snapshot()["ik_hand_error_m"] * 1000.0)
                else:
                    timeouts += 1
                    if not holding and now - last_frame_at > FRAME_GAP_S:
                        holding = True
                        holds += 1
                        monitor.stop()
                        print(f"no VR frame for {FRAME_GAP_S:g} s: holding", flush=True)
                snapshot = monitor.snapshot()
                trip = snapshot["last_trip"]
                if trip is not None and (not trips or trips[-1] != trip):
                    trips.append(trip)
                if now >= next_status:
                    # the rate over the last interval, not since the start: a hold has to read
                    # 0 Hz while it lasts and the stream's real rate right after it resumes
                    print(
                        _status_line(
                            snapshot,
                            frames,
                            sequence,
                            window_frames / max(1e-9, now - window_started),
                            list(residuals_mm),
                            subscriber.stream_resets,
                        ),
                        flush=True,
                    )
                    window_frames, window_started = 0, now
                    next_status = now + status_every_s
        except KeyboardInterrupt:
            interrupted = True
        finally:
            monitor.stop()
        elapsed = max(1e-9, time.monotonic() - started)
        snapshot = monitor.snapshot()
        summary = {
            "endpoint": endpoint,
            "elapsed_s": elapsed,
            "interrupted": interrupted,
            "vr_frames": frames,
            "receive_hz": frames / elapsed,
            "receive_timeouts": timeouts,
            "dropped_malformed": 0 if subscriber is None else subscriber.dropped_malformed,
            "dropped_out_of_order": 0 if subscriber is None else subscriber.dropped_out_of_order,
            "stream_resets": 0 if subscriber is None else subscriber.stream_resets,
            "hand_error_mm_p50": _percentile(list(residuals_mm), 50.0),
            "hand_error_mm_p95": _percentile(list(residuals_mm), 95.0),
            "holds": holds,
            "resumes": resumes,
            "reached_following": reached_following,
            "trips": trips,
            "mode": snapshot["mode"],
            "robot_mode": snapshot["robot_mode"],
            "commands_sent": snapshot["commands_sent"],
        }
        print(
            f"VR frames {frames} in {elapsed:.1f} s ({summary['receive_hz']:.1f} Hz)"
            f" | timeouts={timeouts} bad={summary['dropped_malformed']}"
            f" old={summary['dropped_out_of_order']} resets={summary['stream_resets']}\n"
            f"hand error mm p50/p95: {summary['hand_error_mm_p50']:.1f}/"
            f"{summary['hand_error_mm_p95']:.1f} | holds/resumes={holds}/{resumes}"
            f" | trips={','.join(trips) or 'none'}\n"
            f"{snapshot['mode']} on {snapshot['robot_mode']}, {snapshot['commands_sent']} commands sent"
            " -- 로봇은 마지막 명령을 홀드한다(브리지 워치독)\n"
            "복귀: igris/sim_local/ctl.sh mode home",
            flush=True,
        )
        return summary
    finally:
        if subscriber is not None:
            subscriber.close()
        monitor.close()


def _script(path) -> Path | None:
    """The script if it is there to run, else ``None`` (wheel install, or explicitly off)."""
    if path is None:
        return None
    resolved = Path(path).expanduser()
    return resolved if resolved.exists() else None


def _wait_for_state(monitor, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while monitor.subscriber.last_state is None and time.monotonic() < deadline:
        time.sleep(0.05)
    return monitor.subscriber.last_state is not None


def _wait_for_mode(monitor, mode: str, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        state = monitor.subscriber.last_state
        if state is not None and state.mode is not None and mode in state.mode:
            return True
        time.sleep(0.05)
    return False


def _reference(monitor, ik: UpperBodyIK) -> RobotConfiguration:
    state = monitor.subscriber.last_state
    return ik.default_configuration() if state is None else RobotConfiguration.from_sdk(state.q)


def _first_sample(subscriber: ZmqPoseSubscriber, monitor, ik: UpperBodyIK):
    deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
    while time.monotonic() < deadline:
        sample = subscriber.receive(_reference(monitor, ik))
        if sample is not None:
            return sample
    return None


def _report_calibration(sample, monitor, ik: UpperBodyIK) -> None:
    """How far the first VR hand targets sit from where the robot's hands are right now."""
    measured = ik.forward(_reference(monitor, ik))
    gaps = [
        float(np.linalg.norm(np.asarray(target.position) - np.asarray(hand.position)))
        for target, hand in (
            (sample.targets.left, measured.left),
            (sample.targets.right, measured.right),
        )
    ]
    print(
        f"first VR frame seq={sample.sequence} | 손 타깃 − 측정 손: "
        f"left {gaps[0] * 100:.1f} cm, right {gaps[1] * 100:.1f} cm",
        flush=True,
    )
    if max(gaps) > CALIBRATION_WARN_M:
        print(
            f"WARNING: 첫 프레임이 현재 자세에서 {max(gaps) * 100:.0f} cm 떨어져 있다 --"
            " 슬루 한계로 천천히 끌려간다(캘리브레이션을 다시 보라)",
            flush=True,
        )


def _status_line(
    snapshot: dict, frames: int, sequence: int, hz: float, residuals_mm, resets: int
) -> str:
    tilt = snapshot["pelvis_tilt_deg"]
    arm = snapshot["arm_error_max_rad"]
    waist = snapshot["waist_error_max_rad"]
    return (
        f"vr={frames} ({hz:.1f} Hz) seq={sequence} resets={resets}"
        f" | hand={_percentile(residuals_mm, 50.0):.1f} mm"
        f" | collision_free={snapshot['ik_collision_free']}"
        f" | {snapshot['mode']}/trip={snapshot['last_trip'] or 'none'}"
        f" | arm={'--' if arm is None else f'{arm:.3f}'}"
        f" waist={'--' if waist is None else f'{waist:.3f}'} rad"
        f" | tilt={'--' if tilt is None else f'{tilt[0]:.1f}/{tilt[1]:.1f}°'}"
        f" | robot={snapshot['robot_mode']} sent={snapshot['commands_sent']}"
    )
