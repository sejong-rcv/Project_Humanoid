"""Offline: uv run --no-sync python tests/robots/test_igris_act_policy.py."""
# ruff: noqa: E402 -- load the checkout's current core before importing it.

import copy
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parents[2]
sys.path.insert(0, str(PROJECT / "igris/igris_curobo/tools"))


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


runner = module(ROOT / "examples/igris/run_act_walk_low.py", "act_runner")
core_fixture = PROJECT / "igris/igris_object_qp/modules/igris_core/tests/test_robot.py"
fixture = module(core_fixture, "core_fixture") if core_fixture.is_file() else None
if fixture is not None:
    from igris_core import URDF_JOINT_NAMES
    from igris_object_qp.walk_low_authority import PolicyOwnedWalkRobot

requires_walk_low = unittest.skipUnless(
    fixture is not None, "requires the optional igris_object_qp WALK_LOW checkout and core test fixtures"
)

from lerobot.robots.igris_c.act_policy import OWNED, PolicyContract, PolicyStream
from lerobot.robots.igris_c.igris_c import joint_names


def schema(indices=OWNED):
    names = [joint_names()[i] + ".pos" for i in indices]
    features = {k: {"shape": [len(indices)], "names": names} for k in ("observation.state", "action")}
    features["observation.images.head_cam"] = {"shape": [8, 12, 3]}
    cfg = {
        "type": "act",
        "n_obs_steps": 1,
        "n_action_steps": 1,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [len(indices)]},
            "observation.images.head_cam": {"type": "VISUAL", "shape": [3, 8, 12]},
        },
        "output_features": {"action": {"type": "ACTION", "shape": [len(indices)]}},
    }
    return cfg, {"fps": 15, "features": features}


class Backend(fixture.FakeBackend if fixture is not None else object):
    def __init__(self):
        super().__init__(
            fixture.state(mode="WALK_LOW", ages_s={"lowstate": 0.001}, lowcmd_observer_available=True)
        )

    def detach_overlay(self):
        self.events.append("detach_overlay")

    def publish(self, command):
        super().publish(command)
        self.current["joint_q"] = command["q"].copy()


class Geometry:
    def __init__(self):
        self.reason = None
        self.seen = []
        self.callback = None

    def command_guard(self, previous, candidate):
        self.seen.append((previous.copy(), candidate.copy()))
        if self.callback:
            self.callback()
        return self.reason


class ContractTest(unittest.TestCase):
    def test_named_31_17_15_mapping_keeps_policy_legs_out(self):
        for axes in (tuple(range(31)), OWNED, (0, *range(15, 29)), tuple(reversed(OWNED))):
            c = PolicyContract(*schema(axes))
            output = c.action(np.asarray(axes) * 0.01)
            np.testing.assert_allclose(output, np.asarray(c.owned) * 0.01)
            self.assertTrue(set(c.owned) <= set(OWNED))
            obs = c.observation(
                np.arange(31), {"head_cam": (np.zeros((16, 24, 3), np.uint8), 1)}, now=1.02, state_at=1
            )
            np.testing.assert_array_equal(obs["observation.state"], axes)
            self.assertEqual(obs["observation.images.head_cam"].shape, (8, 12, 3))

    def test_mismatched_schema_rejected(self):
        for mutate in (
            lambda c, i: c.update(n_action_steps=5),
            lambda c, i: i["features"]["action"].update(names=["unknown"] * 17),
            lambda c, i: i["features"]["action"].update(shape=[15]),
            lambda c, i: i["features"]["observation.images.head_cam"].update(shape=[4, 4, 3]),
            lambda c, i: i.update(fps=float("nan")),
        ):
            c, i = copy.deepcopy(schema())
            mutate(c, i)
            with self.assertRaises(ValueError):
                PolicyContract(c, i)

    def test_stale_future_missing_and_nan_inputs(self):
        c = PolicyContract(*schema())
        frames = {"head_cam": (np.zeros((8, 12, 3), np.uint8), 1)}
        for now in (0.99, 1.2):
            with self.assertRaises(TimeoutError):
                c.observation(np.zeros(31), frames, now=now, state_at=1)
        with self.assertRaises(ValueError):
            c.observation(np.zeros(31), {}, now=1, state_at=1)
        with self.assertRaises(ValueError):
            c.action(np.full(17, np.nan))

    def test_stream_keeps_unowned_and_latches_fault(self):
        q = np.zeros(31)
        q[3:15] = 0.2
        s = PolicyStream(q, max_jerk=1000)
        s.submit(np.zeros(17), observed_at=1, finished_at=1.01)
        np.testing.assert_allclose(s.sample(1.02), q)
        a = np.zeros(17)
        a[3] = 0.001
        s.submit(a, observed_at=1.06, finished_at=1.07)
        s.sample(1.08)
        out = s.sample(1.12)
        self.assertGreater(out[15], 0)
        np.testing.assert_array_equal(out[3:15], q[3:15])
        with self.assertRaises(TimeoutError):
            s.sample(2)
        with self.assertRaises(RuntimeError):
            s.submit(a, observed_at=2, finished_at=2.01)

    def test_stream_rejects_jump_nonmonotonic_expired_and_derivatives(self):
        for action, observed, finished in [
            (np.ones(17), 1, 1.01),
            (np.full(17, np.nan), 1, 1.01),
            (np.zeros(17), 1, 1.3),
            (np.zeros(17), 1.1, 1.0),
        ]:
            with self.assertRaises((ValueError, TimeoutError)):
                PolicyStream(np.zeros(31)).submit(action, observed_at=observed, finished_at=finished)
        s = PolicyStream(np.zeros(31))
        s.submit(np.zeros(17), observed_at=1, finished_at=1.01)
        with self.assertRaises(ValueError):
            s.submit(np.zeros(17), observed_at=1, finished_at=1.02)
        s = PolicyStream(np.zeros(31))
        s.submit(np.full(17, 0.05), observed_at=1, finished_at=1.01)
        with self.assertRaises(ValueError):
            s.sample(1.02)

    @requires_walk_low
    def test_core_servo_ownership_shadow_and_command_free_cleanup(self):
        for execute in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                raw, geometry = Backend(), Geometry()
                raw.current["joint_q"][3] = 0.07
                raw.current["motor_q"][3] = 0.07
                raw.current["command_q"][3] = 0.07
                log = io.StringIO()
                backend = runner.RolloutBackend(
                    raw,
                    execute=execute,
                    owned=OWNED,
                    geometry=geometry,
                    stop_file=Path(tmp) / "stop",
                    log=log,
                )
                with PolicyOwnedWalkRobot(
                    backend=backend, kinematic_modes=[1] * 5, walk_low_minimum_motion_duration_s=0.01
                ) as robot:
                    robot.prepare()
                    with robot.motion(owned_joints=list(OWNED)) as motion:
                        s = PolicyStream(raw.current["joint_q"])
                        backend.stream = s
                        s.submit(np.zeros(17), observed_at=raw.now, finished_at=raw.now)
                        motion.servo({URDF_JOINT_NAMES[15]: 0.001}, duration=0.01, interpolation="linear")
                self.assertEqual(raw.holds, 0)
                self.assertEqual(backend.count, 1)
                self.assertEqual(len(raw.published), int(execute))
                self.assertEqual("acquire" in raw.events, execute)
                self.assertFalse(
                    any(e in raw.events for e in ("home", "walk", "standby", "torque_on", "stop"))
                )
                if execute:
                    cmd = raw.published[0]
                    self.assertEqual(cmd["q"][3], 0.07)
                    self.assertEqual(cmd["q"][15], 0.001)
                    self.assertEqual(tuple(cmd["kinematic_modes"]), (1,) * 5)
                    self.assertTrue(all(k > 0 for k in cmd["kp"]))
                    self.assertIn("detach_overlay", raw.events)

    @requires_walk_low
    def test_final_publish_guards_and_live_leg_collision_geometry(self):
        cases = ("stop", "worker", "stale", "writer", "mode", "collision", "tracking", "during_geometry")
        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                raw, g = Backend(), Geometry()
                stop = Path(tmp) / "stop"
                b = runner.RolloutBackend(
                    raw, execute=True, owned=OWNED, geometry=g, stop_file=stop, log=io.StringIO()
                )
                b.stream = PolicyStream(np.zeros(31))
                b.stream.submit(np.zeros(17), observed_at=raw.now, finished_at=raw.now)
                cmd = {"q": [0.0] * 31, "kinematic_modes": [1] * 5}
                if case == "stop":
                    stop.touch()
                if case == "worker":
                    b.stream.fail("worker failed")
                if case == "stale":
                    raw.current["ages_s"]["lowstate"] = 0.2
                if case == "writer":
                    raw.current["other_writer"] = True
                if case == "mode":
                    raw.current["mode"] = "LOW"
                if case == "collision":
                    g.reason = "full_body_collision"
                if case == "tracking":
                    cmd["q"][15] = 0.16
                if case == "during_geometry":
                    g.callback = lambda raw=raw: raw.current.update(other_writer=True)
                with self.assertRaises((RuntimeError, TimeoutError, ValueError)):
                    b.publish(cmd)
                self.assertEqual(raw.published, [])
                self.assertIsNotNone(b.fault)
        raw, g = Backend(), Geometry()
        with tempfile.TemporaryDirectory() as tmp:
            b = runner.RolloutBackend(
                raw, execute=False, owned=OWNED, geometry=g, stop_file=Path(tmp) / "stop", log=io.StringIO()
            )
            b.stream = PolicyStream(np.zeros(31))
            b.stream.submit(np.zeros(17), observed_at=raw.now, finished_at=raw.now)
            raw.current["joint_q"][3] = 0.3
            b.publish({"q": [0.0] * 31, "kinematic_modes": [1] * 5})
            self.assertEqual(g.seen[-1][1][3], 0.3)

    def test_sensor_schema_fails_without_connecting(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sensors.yaml"
            p.write_text("cameras: {}\ntactile: {}\n")
            with self.assertRaisesRegex(ValueError, "exactly match"):
                runner.make_sensors(p, PolicyContract(*schema()))

    @requires_walk_low
    def test_command_cadence_does_not_accumulate_servo_overhead(self):
        raw = Backend()
        b = runner.RolloutBackend(
            raw, execute=False, owned=OWNED, geometry=Geometry(), stop_file=Path("/unused"), log=io.StringIO()
        )
        b.sleep_until(100.01)
        raw.now += 0.003  # CPU work between Motion.servo calls.
        b.sleep_until(raw.now + 0.01)
        self.assertAlmostEqual(raw.now, 100.02)
        raw.now += 0.03
        with self.assertRaises(TimeoutError):
            b.sleep_until(raw.now + 0.01)

    @requires_walk_low
    def test_full_runner_with_fake_io(self):
        class Inference:
            contract = PolicyContract(*schema())
            policy = SimpleNamespace(reset=lambda: None)

            def __call__(self, observation):
                return np.zeros(17)

        for mode in ("shadow", "execute"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                raw = Backend()
                events = []
                camera = SimpleNamespace(
                    connect=lambda events=events: events.append("connect"),
                    disconnect=lambda events=events: events.append("disconnect"),
                    async_read_with_timestamp=lambda raw=raw, **kw: (
                        np.zeros((8, 12, 3), np.uint8),
                        raw.clock(),
                    ),
                )
                args = SimpleNamespace(
                    mode=mode,
                    profile=PROJECT / "igris/igris_object_qp/config/ig17.walk_low_object_qp.toml",
                    sensors=None,
                    stop_file=Path(tmp) / "stop",
                    output=Path(tmp),
                    seconds=0.03,
                    max_velocity=0.5,
                    max_acceleration=3,
                    max_jerk=100,
                )
                result = {}
                with (
                    patch("igris_core.CycloneDdsBackend", return_value=raw),
                    patch.object(runner, "make_sensors", return_value=({"head_cam": camera}, {}, None)),
                    patch.dict(
                        sys.modules, {"igris_ik.robot_geometry": SimpleNamespace(RobotGeometry=Geometry)}
                    ),
                ):
                    runner.rollout(args, Inference(), result)
                self.assertGreaterEqual(result["commands"], 3)
                self.assertEqual(bool(raw.published), mode == "execute")
                self.assertEqual(events, ["connect", "disconnect"])
                self.assertEqual(raw.holds, 0)
                self.assertTrue((Path(tmp) / "motion_trace.json").exists())

    @requires_walk_low
    def test_core_failure_detaches_without_hold_or_mode_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw, geometry = Backend(), Geometry()
            b = runner.RolloutBackend(
                raw,
                execute=True,
                owned=OWNED,
                geometry=geometry,
                stop_file=Path(tmp) / "stop",
                log=io.StringIO(),
            )
            with (
                self.assertRaisesRegex(ValueError, "collision"),
                PolicyOwnedWalkRobot(
                    backend=b, kinematic_modes=[1] * 5, walk_low_minimum_motion_duration_s=0.01
                ) as robot,
            ):
                robot.prepare()
                with robot.motion(owned_joints=list(OWNED)) as motion:
                    b.stream = PolicyStream(np.zeros(31))
                    b.stream.submit(np.zeros(17), observed_at=raw.now, finished_at=raw.now)
                    geometry.reason = "full_body_collision"
                    motion.servo({URDF_JOINT_NAMES[15]: 0.001}, duration=0.01, interpolation="linear")
            self.assertEqual(raw.published, [])
            self.assertIn("detach_overlay", raw.events)
            self.assertEqual(raw.holds, 0)
            self.assertEqual(raw.current["mode"], "WALK_LOW")

    def test_unimplemented_robot_control_fails_before_io(self):
        from lerobot.robots.igris_c import IgrisC, IgrisCConfig

        r = IgrisC(IgrisCConfig(allow_control=True, cam_channels=(), tactile_channels=()))
        with (
            patch.dict(
                sys.modules, {"igris_io": SimpleNamespace(IgrisReceiver=lambda **kw: self.fail("early I/O"))}
            ),
            self.assertRaises(NotImplementedError),
        ):
            r.connect()
        with self.assertRaises(NotImplementedError):
            r.send_action({})
        self.assertIsNone(r._rx)


if __name__ == "__main__":
    unittest.main()
