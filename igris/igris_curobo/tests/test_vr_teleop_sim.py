from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import tempfile
import threading
import time
import unittest

import numpy as np

from igris_ik.constants import ARM_SDK_INDICES, URDF_JOINT_NAMES
from tests.cuda import CUDA_AVAILABLE

ARM = np.asarray(ARM_SDK_INDICES)
WAIST_YAW = URDF_JOINT_NAMES.index("waist_yaw")
SHOULDERS = [URDF_JOINT_NAMES.index(f"{side}_shoulder_pitch") for side in "lr"]
ENTRY_JUMP_RAD = -0.8   # what the controller does to the arms on the WALK_LOW entry


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def _shifted(targets, offset_m, yaw_deg: float):
    """The same poses seen from an operator frame: moved by ``offset_m``, turned about z."""
    from igris_ik.geometry import Pose, UpperBodyTargets, multiply_wxyz

    half = math.radians(yaw_deg) / 2.0
    spin = np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)])

    def moved(pose: "Pose") -> "Pose":
        return Pose(pose.position + np.asarray(offset_m), multiply_wxyz(spin, pose.wxyz))

    return UpperBodyTargets(
        left=moved(targets.left),
        right=moved(targets.right),
        head=moved(targets.head),
        torso=moved(targets.torso),
    )


def _turned(targets, yaw_deg: float):
    """The operator turning his whole body: the head yaws and carries the hands with it.

    Rigid about the head, so the head -> hand-midpoint bearing turns with the head -- the
    signature :class:`~igris_ik.realtime.retarget.TorsoYawEstimator` reads as a torso turn.
    """
    from igris_ik.geometry import Pose, UpperBodyTargets, multiply_wxyz

    angle = math.radians(yaw_deg)
    half = angle / 2.0
    spin = np.asarray([math.cos(half), 0.0, 0.0, math.sin(half)])
    cos, sin = math.cos(angle), math.sin(angle)
    turn = np.asarray([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])
    head = targets.head.position

    def moved(pose: "Pose") -> "Pose":
        return Pose(head + turn @ (pose.position - head), multiply_wxyz(spin, pose.wxyz))

    return UpperBodyTargets(
        left=moved(targets.left),
        right=moved(targets.right),
        head=moved(targets.head),
        torso=moved(targets.torso),
    )


def _hands(targets, offset_m):
    """The operator's hands moved; his head (and so his body frame) stays put.

    The mapping is body-relative: moving the whole frame -- head included -- is exactly what
    the calibration absorbs, so a hand motion has to be a hand motion.
    """
    from igris_ik.geometry import Pose, UpperBodyTargets

    def moved(pose: "Pose") -> "Pose":
        return Pose(pose.position + np.asarray(offset_m), pose.wxyz)

    return UpperBodyTargets(
        left=moved(targets.left),
        right=moved(targets.right),
        head=targets.head,
        torso=targets.torso,
    )


class _FakeVrStream:
    """PUB one fixed pose frame in the HMD schema; a new instance restarts ``seq`` at 1."""

    def __init__(self, endpoint: str, targets, hz: float = 30.0):
        self.endpoint = endpoint
        self.hz = hz
        self.sent = 0
        self._glitch = 0
        self._glitch_frame = None
        self.set_targets(targets)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="fake-vr", daemon=True)

    def _build(self, targets) -> dict:
        from igris_ik.realtime.zmq_fake_publisher import _entry
        from igris_ik.realtime.zmq_source import EE_FRAME

        return {
            "ee_frame": EE_FRAME,
            "left": _entry(targets.left),
            "right": _entry(targets.right),
            "head": _entry(targets.head),
        }

    def set_targets(self, targets) -> None:
        """Swap the published frame; the running loop sends the new poses from now on."""
        self._frame = self._build(targets)

    def glitch(self, targets, frames: int = 4) -> None:
        """Publish these poses for a few frames, then go back -- a tracking dropout.

        More than one frame because the subscriber socket is CONFLATE: a single tick can be
        thrown away before anyone reads it.
        """
        self._glitch_frame = self._build(targets)
        self._glitch = frames

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        import zmq

        context = zmq.Context()
        socket_ = context.socket(zmq.PUB)
        socket_.setsockopt(zmq.LINGER, 0)
        socket_.bind(self.endpoint)
        sequence = 0
        try:
            while not self._stop.is_set():
                sequence += 1
                frame = self._frame
                if self._glitch > 0:
                    self._glitch -= 1
                    frame = self._glitch_frame
                if frame.get("arms", {}).get("valid"):
                    frame = {**frame, "arms": {**frame["arms"], "t_capture": time.time()}}
                socket_.send_string(
                    json.dumps(
                        {
                            "seq": sequence,
                            "t_capture": time.time(),
                            "t_capture_monotonic_ns": time.monotonic_ns(),
                            **frame,
                        }
                    )
                )
                self.sent += 1
                self._stop.wait(1.0 / self.hz)
        finally:
            socket_.close(0)
            context.term()


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class VrTeleopSimTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from igris_ik import IKConfig, UpperBodyIK

        # only forward kinematics here -- the run builds and warms up its own solver
        cls.ik = UpperBodyIK(IKConfig(neck_mode="fixed", third_keypoint="torso"))

    def _await_motion(self, robot, before: np.ndarray) -> None:
        """Wait until the arms actually move: the run is armed, following and consuming."""
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if np.abs(np.asarray(robot.snapshot().q)[ARM] - before[ARM]).max() > 1e-3:
                return
            time.sleep(0.05)
        self.fail("the robot never moved: the teleop loop never reached FOLLOWING")

    def _await_armed(self, robot) -> None:
        """Wait until the run has armed -- the first command reached the fake robot.

        ``_q_cmd`` is the only observable side effect of ``arm()``; the calibration frame is
        taken a few milliseconds later, so this is the sync point for "after calibration".
        """
        deadline = time.monotonic() + 120.0
        while time.monotonic() < deadline:
            if robot._q_cmd is not None:
                return
            time.sleep(0.02)
        self.fail("the run never armed")

    def _await_file(self, path: Path) -> None:
        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            if path.exists():
                return
            time.sleep(0.02)
        self.fail(f"{path} never appeared: the run never ran ctl.sh")

    def _run(
        self,
        *,
        duration_s: float,
        restart_gap_s: float | None = None,
        track_jump_rad: float | None = None,
        slew_rad_s: float = 1.0,
        entry_jump_rad: float | None = None,
        operator_offset: bool = False,
        glitch_m: float | None = None,
        park_m: float | None = None,
        calibrate_countdown_s: float = 0.0,
        waist: bool = False,
        turn_deg: float | None = None,
    ) -> tuple[dict, np.ndarray, np.ndarray]:
        """Start a fake robot and a fake VR stream, teleop for ``duration_s``, and report.

        With ``restart_gap_s`` the publisher is killed once the arms are moving and a fresh
        one binds the same port -- sequence numbers from 1 again, like a relaunched app.
        With ``track_jump_rad`` the controller yanks the shoulders that far once the arms are
        moving: the tracking-error gate trips, and the fake body then relaxes back onto the
        frozen hold command, which is the condition the re-follow waits for.
        With ``entry_jump_rad`` the robot starts *standing* and a stub ``ctl.sh`` marks the
        mode switch; the test then does what the controller does at the WALK_LOW entry --
        move the shoulders that far and hold there against the (now stale) command.
        With ``operator_offset`` the stream speaks a frame that is 30 cm forward of and 40 deg
        about z away from the robot's, and moves 3 cm *after* the calibration.
        With ``glitch_m`` the stream teleports that far for a few frames and comes back.
        With ``park_m`` it teleports that far and *stays* -- lost tracking that re-appeared
        somewhere else -- then comes back to the robot's own pose and moves 3 cm further;
        the three joint snapshots around that are left in ``self.park_q``.
        With ``turn_deg`` the operator turns his whole body that far over 3 s after the
        calibration instead of moving his hands; the pose he started from is in ``self.turn_q``.
        """
        from igris_ik.configuration import RobotConfiguration
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim

        state_port, cmd_port, vr_port = _free_port(), _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
            # already standing in the walk mode: no ctl.sh call, unless the entry is simulated
            mode="ROBOT_STATE_WALK_LOW" if entry_jump_rad is None else "ROBOT_STATE_HIGH_MOTION_STANDBY",
            # the vendor SlowStartModule, which is what makes a stale hold command fatal
            slow_start_rad=None if entry_jump_rad is None else 0.5,
        )
        robot.start()
        marker = ctl_script = None
        if entry_jump_rad is not None:
            marker = Path(tempfile.mkdtemp()) / "switched"
            ctl_script = marker.with_name("ctl.sh")
            ctl_script.write_text(f'#!/bin/sh\ntouch "{marker}"\n')
            ctl_script.chmod(0o755)
        # The stream holds at the robot's own pose until the calibration has taken it as the
        # zero, and only then moves 3 cm -- a *constant* offset is exactly what the delta
        # calibration absorbs, so it would never drive the arms.
        measured = self.ik.forward(RobotConfiguration.from_sdk(robot.snapshot().q))
        frame_yaw_deg = 40.0 if operator_offset else 0.0
        frame_offset = [0.30, 0.0, 0.0] if operator_offset else [0.0, 0.0, 0.0]
        # forward for the aligned frame; up for the turned one, where the -40 deg mapping
        # would otherwise push the right hand past the robot's own reach
        step = [0.0, 0.0, 0.03] if operator_offset else [0.03, 0.0, 0.0]
        zero = _shifted(measured, frame_offset, frame_yaw_deg)
        targets = _hands(zero, step)
        endpoint = f"tcp://127.0.0.1:{vr_port}"
        stream = _FakeVrStream(endpoint, zero)
        stream.start()
        before = np.asarray(robot.snapshot().q).copy()
        result: dict = {}

        def _teleop() -> None:
            try:
                result["summary"] = run_vr_teleop_sim(
                    address="127.0.0.1",
                    port=vr_port,
                    state_endpoint=f"tcp://127.0.0.1:{state_port}",
                    cmd_endpoint=f"tcp://127.0.0.1:{cmd_port}",
                    viser_port=_free_port(),
                    slew_rad_s=slew_rad_s,
                    auto_mode_switch=ctl_script is not None,
                    ctl_script=ctl_script,
                    bridge_script=None,
                    duration_s=duration_s,
                    status_every_s=1.0,
                    calibrate_countdown_s=calibrate_countdown_s,
                    waist=waist,
                )
            except BaseException as exc:   # re-raised on the test thread below
                result["error"] = exc

        thread = threading.Thread(target=_teleop, name="teleop", daemon=True)
        thread.start()
        try:
            if entry_jump_rad is None:
                self._await_armed(robot)
                # the calibration frame is taken right after the countdown, which starts
                # at the arm
                time.sleep(calibrate_countdown_s + 0.5)
                if turn_deg is None:
                    stream.set_targets(targets)
                else:
                    self.turn_q = np.asarray(robot.snapshot().q).copy()
                    steps = 60
                    for index in range(steps):
                        stream.set_targets(_turned(zero, turn_deg * (index + 1) / steps))
                        time.sleep(3.0 / steps)
            if restart_gap_s is not None:
                self._await_motion(robot, before)
                stream.stop()
                time.sleep(restart_gap_s)
                stream = _FakeVrStream(endpoint, targets)
                stream.start()
            if track_jump_rad is not None:
                self._await_motion(robot, before)
                robot.jump(SHOULDERS, track_jump_rad)
            if glitch_m is not None:
                self._await_motion(robot, before)
                stream.glitch(_hands(targets, [glitch_m, 0.0, 0.0]))
            if park_m is not None:
                self._await_motion(robot, before)
                at_jump = np.asarray(robot.snapshot().q).copy()
                stream.set_targets(_hands(targets, [park_m, 0.0, 0.0]))
                time.sleep(2.0)
                away = np.asarray(robot.snapshot().q).copy()
                stream.set_targets(targets)   # hands back where the robot's are
                time.sleep(1.5)
                back = np.asarray(robot.snapshot().q).copy()
                stream.set_targets(_hands(targets, [0.03, 0.0, 0.0]))
                self.park_q = (at_jump, away, back)
            if entry_jump_rad is not None:
                self._await_file(marker)
                robot.jump(SHOULDERS, entry_jump_rad)
                entry = before.copy()
                entry[SHOULDERS] += entry_jump_rad
                # the operator's hands stayed put, so the targets are 3 cm off the entry pose
                reached = self.ik.forward(RobotConfiguration.from_sdk(entry))
                stream.set_targets(reached)   # the pose the re-arm calibrates against
                robot.mode = "ROBOT_STATE_WALK_LOW"   # only now, so the settle wait sees the jump
                # settle (0.5 s) + re-arm + calibration, then the delta that moves the arms
                time.sleep(1.5)
                stream.set_targets(_hands(reached, [0.03, 0.0, 0.0]))
            thread.join(timeout=duration_s + 180.0)
        finally:
            stream.stop()
            after = np.asarray(robot.snapshot().q).copy()
            robot.stop()
        self.assertFalse(thread.is_alive(), "run_vr_teleop_sim did not return")
        if "error" in result:
            raise result["error"]
        return result["summary"], before, after

    def test_a_vr_stream_drives_the_arms_and_ends_in_hold(self) -> None:
        summary, before, after = self._run(duration_s=3.0)

        self.assertGreaterEqual(summary["vr_frames"], 20, summary)
        self.assertTrue(summary["reached_following"], summary)
        self.assertEqual(summary["dropped_malformed"], 0, summary)
        # the 3 cm hand target actually reached the robot
        self.assertGreater(np.abs(after[ARM] - before[ARM]).max(), 0.01, summary)
        self.assertLess(summary["hand_error_mm_p50"], 15.0, summary)
        # and the run leaves it holding, not disarmed: the bridge keeps republishing
        self.assertEqual(summary["mode"], "ARMED", summary)
        self.assertEqual(summary["holds"], 0, summary)
        # ordinary receive timeouts at 30 Hz are not a restarted publisher
        self.assertEqual(summary["stream_resets"], 0, summary)

    def test_a_restarted_publisher_holds_then_follows_again(self) -> None:
        summary, _, _ = self._run(duration_s=6.0, restart_gap_s=1.5)

        self.assertEqual((summary["holds"], summary["resumes"]), (1, 1), summary)
        # the restarted stream counts from 1 again and is taken as a new stream, not as
        # 127 out-of-order frames (which used to leave the run holding forever)
        self.assertGreaterEqual(summary["stream_resets"], 1, summary)
        self.assertEqual(summary["dropped_out_of_order"], 0, summary)
        self.assertIn("manual", summary["trips"], summary)
        self.assertTrue(summary["reached_following"], summary)

    def test_the_walk_low_entry_pose_is_re_armed_before_following(self) -> None:
        summary, before, after = self._run(duration_s=3.0, entry_jump_rad=ENTRY_JUMP_RAD)

        self.assertTrue(summary["reached_following"], summary)
        self.assertGreater(summary["entry_arm_delta_rad"], 0.5, summary)
        # the hold command was re-snapshotted at the entry pose, so nothing tripped on it
        self.assertNotIn("tracking_error", summary["trips"], summary)
        entry = before.copy()
        entry[SHOULDERS] += ENTRY_JUMP_RAD
        # and the arms followed the 3 cm target *from there* instead of sitting still, and
        # nothing dragged them back towards the standby pose 0.8 rad away
        moved = np.abs(after[ARM] - entry[ARM]).max()
        self.assertGreater(moved, 0.005, summary)
        self.assertLess(moved, 0.35, summary)

    def test_a_cleared_gate_trip_follows_again(self) -> None:
        # slow slew: the arms must not be dragged so far while the gate is tripped that the
        # start gate then keeps the re-follow waiting past the end of the run
        summary, _, _ = self._run(duration_s=7.0, track_jump_rad=0.9, slew_rad_s=0.2)

        self.assertIn("tracking_error", summary["trips"], summary)
        self.assertGreaterEqual(summary["refollows"], 1, summary)
        self.assertTrue(summary["reached_following"], summary)
        self.assertEqual(summary["mode"], "ARMED", summary)

    def test_an_offset_operator_frame_is_calibrated_away(self) -> None:
        from igris_ik.configuration import RobotConfiguration

        summary, before, after = self._run(duration_s=5.0, operator_offset=True)

        self.assertTrue(summary["reached_following"], summary)
        # the frame offset the calibration absorbed, not a target the robot chased
        self.assertGreater(summary["calibration"]["left_m"], 0.25, summary)
        self.assertAlmostEqual(summary["calibration"]["head_yaw_deg"], 40.0, delta=1.0)
        self.assertGreater(np.abs(after[ARM] - before[ARM]).max(), 0.01, summary)
        self.assertLess(summary["hand_error_mm_p50"], 15.0, summary)
        # the hands went the 3 cm the operator moved after the calibration, not the 30 cm
        # his frame was offset by
        start = self.ik.forward(RobotConfiguration.from_sdk(before))
        end = self.ik.forward(RobotConfiguration.from_sdk(after))
        for side in ("left", "right"):
            travelled = float(
                np.linalg.norm(
                    getattr(end, side).position - getattr(start, side).position
                )
            )
            self.assertAlmostEqual(travelled, 0.03, delta=0.012, msg=f"{side} {summary}")

    def test_a_teleporting_frame_is_dropped_and_the_run_survives(self) -> None:
        # the only run with a real countdown: the operator gets 2 s to copy the robot
        summary, _, _ = self._run(duration_s=6.0, glitch_m=0.5, calibrate_countdown_s=2.0)

        self.assertGreaterEqual(summary["reference_jumps"], 1, summary)
        self.assertIn("reference_jump", summary["trips"], summary)
        self.assertTrue(summary["reached_following"], summary)
        # the glitch never reached the IK, so it never dragged the arms off the robot
        self.assertNotIn("tracking_error", summary["trips"], summary)

    def test_a_parked_reference_holds_until_the_hands_come_back(self) -> None:
        summary, _, after = self._run(duration_s=9.0, park_m=0.30)
        at_jump, away, back = self.park_q

        # the jump latches once and is *not* re-detected frame by frame
        self.assertEqual(summary["reference_jumps"], 1, summary)
        self.assertIn("reference_jump", summary["trips"], summary)
        # ... and it is not cleared frame by frame either: exactly one way back
        self.assertEqual(summary["refollows"], 1, summary)
        self.assertTrue(summary["reached_following"], summary)
        # the arms stayed where the jump froze them instead of chasing the parked goal
        self.assertLess(np.abs(away[ARM] - at_jump[ARM]).max(), 0.08, summary)
        # and once the hands were back near the robot's, the next 3 cm moved them again
        self.assertGreater(np.abs(after[ARM] - back[ARM]).max(), 0.005, summary)

    def test_a_torso_turn_commands_the_waist_and_leaves_the_arms_alone(self) -> None:
        """``--waist``: the operator turns his body 45 deg, the robot turns its waist."""
        summary, _, after = self._run(duration_s=10.0, waist=True, turn_deg=45.0)

        self.assertTrue(summary["reached_following"], summary)
        # SDK waist_yaw positive turns the robot right, so a +45 deg operator turn is -45 deg
        self.assertAlmostEqual(math.degrees(after[WAIST_YAW]), -45.0, delta=5.0, msg=summary)
        # the hands rode the body, so the arms came back to the pose they calibrated in
        moved_deg = math.degrees(np.abs(after[ARM] - self.turn_q[ARM]).max())
        self.assertLess(moved_deg, 1.0, summary)

    def test_ctrl_c_prints_the_summary_and_exits(self) -> None:
        """SIGINT has to end the process, not just the loop (2026-09-07: needed SIGKILL)."""
        import os
        import signal
        import subprocess
        import sys

        from igris_ik.configuration import RobotConfiguration
        from igris_ik.realtime.robot_io import FakeRobot

        state_port, cmd_port, vr_port, viser_port = (_free_port() for _ in range(4))
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            hz=100.0,
            tau_s=0.05,
            mode="ROBOT_STATE_WALK_LOW",
        )
        robot.start()
        measured = self.ik.forward(RobotConfiguration.from_sdk(robot.snapshot().q))
        stream = _FakeVrStream(f"tcp://127.0.0.1:{vr_port}", measured)
        stream.start()
        code = (
            "from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim\n"
            f"run_vr_teleop_sim('127.0.0.1', {vr_port},"
            f" state_endpoint='tcp://127.0.0.1:{state_port}',"
            f" cmd_endpoint='tcp://127.0.0.1:{cmd_port}', viser_port={viser_port},"
            " auto_mode_switch=False, bridge_script=None, duration_s=300.0,"
            " status_every_s=1.0, calibrate_countdown_s=0.0)\n"
        )
        proc = subprocess.Popen(
            [sys.executable, "-c", code],
            cwd=str(Path(__file__).resolve().parents[1]),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        lines: list[str] = []
        threading.Thread(target=lambda: lines.extend(proc.stdout), daemon=True).start()
        try:
            deadline = time.monotonic() + 180.0
            while time.monotonic() < deadline and not any("calibrated:" in l for l in lines):
                time.sleep(0.2)
            self.assertTrue(any("calibrated:" in l for l in lines), "".join(lines))
            time.sleep(1.0)
            proc.send_signal(signal.SIGINT)
            try:
                # 30 s, not 10: alone it exits in ~2 s, but under the full suite the GPU
                # teardown of a sibling test can stall this process's own for a while
                proc.wait(timeout=30.0)
            except subprocess.TimeoutExpired:
                self.fail(f"still running 30 s after SIGINT:\n{''.join(lines)}")
        finally:
            if proc.poll() is None:
                os.kill(proc.pid, signal.SIGKILL)
                proc.wait()
            stream.stop()
            robot.stop()
        self.assertEqual(proc.returncode, 0, "".join(lines))
        self.assertTrue(any("VR frames " in l for l in lines), "".join(lines))


@unittest.skipUnless(CUDA_AVAILABLE, "CUDA required")
class VrTeleopSimGateTest(unittest.TestCase):
    def test_a_robot_that_is_not_standing_is_refused(self) -> None:
        from igris_ik.realtime.robot_io import FakeRobot
        from igris_ik.realtime.vr_teleop_sim import run_vr_teleop_sim

        state_port, cmd_port = _free_port(), _free_port()
        robot = FakeRobot(
            state_bind=f"tcp://127.0.0.1:{state_port}",
            cmd_bind=f"tcp://127.0.0.1:{cmd_port}",
            mode="ROBOT_STATE_JOINT_HOLD",
        )
        robot.start()
        try:
            with self.assertRaisesRegex(RuntimeError, "JOINT_HOLD"):
                run_vr_teleop_sim(
                    address="127.0.0.1",
                    port=_free_port(),
                    state_endpoint=f"tcp://127.0.0.1:{state_port}",
                    cmd_endpoint=f"tcp://127.0.0.1:{cmd_port}",
                    viser_port=_free_port(),
                    auto_mode_switch=False,
                    bridge_script=None,
                    duration_s=1.0,
                )
        finally:
            robot.stop()


if __name__ == "__main__":
    unittest.main()
