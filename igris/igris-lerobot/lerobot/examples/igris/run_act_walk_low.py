"""ACT -> PolicyOwnedWalkRobot -> Motion.servo -> CycloneDDS WALK_LOW.

Default check is offline. Shadow opens sensors/telemetry but no LowCmd writer.
Execute attaches to an already prepared WALK_LOW robot; no mode/torque/hand services.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from lerobot.robots.igris_c.act_policy import PolicyStream
from lerobot.robots.igris_c.act_runtime import ActInference, make_sensors, observe

PROJECT = Path(__file__).resolve().parents[5]
QP = PROJECT / "igris/igris_object_qp"
for path in (QP / "modules/igris_core", QP / "src", PROJECT / "igris/igris_curobo/src"):
    sys.path.insert(0, str(path))


class RolloutBackend:
    """Guard the final publish boundary; shadow never acquires the native writer."""

    def __init__(self, backend, *, execute, owned, geometry, stop_file, log):
        self.backend = backend
        self.execute, self.owned = execute, tuple(owned)
        self.geometry, self.stop_file, self.log = geometry, stop_file, log
        self.stream = None
        self.previous = None
        self.count = 0
        self.hardware_commands = 0
        self.fault = None
        self.last_publish = None
        self.next_tick = None

    def __getattr__(self, name):
        return getattr(self.backend, name)

    def command(self, name):
        raise RuntimeError(f"rollout forbids robot services: {name}")

    def sleep_until(self, deadline):
        # Each servo call has one 10 ms sample; carry the deadline across calls.
        tick = deadline if self.next_tick is None else self.next_tick
        if self.clock() - tick > 0.01:
            raise TimeoutError("100 Hz command deadline missed; no catch-up")
        self.backend.sleep_until(tick)
        self.next_tick = tick + 0.01

    def snapshot(self):
        from igris_core.core.robot import _require_safe

        state = self.backend.snapshot()
        if self.fault:
            raise RuntimeError(self.fault)
        try:
            if self.stop_file.exists():
                raise RuntimeError("operator stop file")
            if state.get("other_writer") or not state.get("lowcmd_observer_available"):
                raise RuntimeError("foreign LowCmd writer or unavailable writer observer")
            if not state.get("fresh") or state.get("mode") != "WALK_LOW":
                raise RuntimeError("fresh WALK_LOW telemetry required")
            _require_safe(state, mode="WALK_LOW")
            age = state.get("ages_s", {}).get("lowstate", float("inf"))
            if not np.isfinite(age) or not 0 <= age <= 0.15:
                raise TimeoutError("LowState older than 150 ms")
            q = np.asarray(state.get("joint_q"), float)
            if q.shape != (31,) or not np.isfinite(q).all():
                raise ValueError("finite 31D joint_q required")
        except Exception as exc:
            self.fault = str(exc)
            raise
        return state

    def acquire(self, **kwargs):
        self.snapshot()
        if self.execute:
            self.backend.acquire(allow_other_writer=False)

    def detach_overlay(self):
        if self.execute:
            self.backend.detach_overlay()

    def publish(self, command):
        try:
            state = self.snapshot()
            now = self.clock()
            if self.stream is None:
                raise RuntimeError("policy stream not armed")
            self.stream.require_fresh(now)
            if self.last_publish is not None and now - self.last_publish > 0.1:
                raise TimeoutError("LowCmd sender gap exceeded 100 ms")
            q = np.asarray(command["q"], float)
            measured = np.asarray(state["joint_q"], float)
            if q.shape != (31,) or not np.isfinite(q).all() or tuple(command["kinematic_modes"]) != (1,) * 5:
                raise ValueError("finite 31D PJS command required")
            if np.max(abs(q[list(self.owned)] - measured[list(self.owned)])) > 0.15:
                raise ValueError("owned-axis tracking error exceeds 0.15 rad")
            # Manufacturer controls gait. Collision geometry uses its CURRENT feedback.
            candidate = measured.copy()
            candidate[list(self.owned)] = q[list(self.owned)]
            previous = measured.copy()
            if self.previous is not None:
                previous[list(self.owned)] = self.previous[list(self.owned)]
            reason = self.geometry.command_guard(previous, candidate)
            if reason:
                raise ValueError(reason)
            # Geometry can take time: recheck freshness, stop and writer before sending.
            latest = self.snapshot()
            finished = self.clock()
            self.stream.require_fresh(finished)
            if self.last_publish is not None and finished - self.last_publish > 0.1:
                raise TimeoutError("LowCmd sender gap exceeded during collision check")
            if np.max(abs(q[list(self.owned)] - np.asarray(latest["joint_q"])[list(self.owned)])) > 0.15:
                raise ValueError("owned-axis tracking changed during collision check")
            if self.execute:
                self.backend.publish(command)
                self.hardware_commands += 1
            self.last_publish = self.clock()
            self.previous = candidate
            self.log.write(json.dumps(dict(command, shadow=not self.execute, at=self.last_publish)) + "\n")
            self.count += 1
        except Exception as exc:
            self.fault = str(exc)
            raise


def check(args, inference):
    from lerobot.datasets import LeRobotDataset

    train = json.loads((args.checkpoint / "train_config.json").read_text())
    dataset = LeRobotDataset(train["dataset"]["repo_id"], root=args.dataset_root, video_backend="pyav")
    sample = dataset[args.frame]
    observation = {"observation.state": sample["observation.state"].numpy()}
    for key in inference.contract.images:
        key = "observation.images." + key
        observation[key] = (sample[key].numpy().transpose(1, 2, 0) * 255).round().astype(np.uint8)
    durations = []
    for i in range(13):
        if i == 3:
            inference.policy.reset()
        start = time.monotonic()
        action = inference(observation)
        if i >= 3:
            durations.append(time.monotonic() - start)
        if i == 3:
            first_action = action.copy()
    initial = observation["observation.state"][list(inference.contract.state_columns)]
    # This checks interpolation only; unobserved axes cannot establish collision safety.
    q = np.zeros(31)
    q[list(inference.contract.state_indices)] = observation["observation.state"]
    stream = PolicyStream(
        q,
        owned=inference.contract.owned,
        fps=inference.contract.fps,
        max_velocity=args.max_velocity,
        max_acceleration=args.max_acceleration,
        max_jerk=args.max_jerk,
    )
    stream_error = None
    try:
        stream.submit(first_action, observed_at=1, finished_at=1 + durations[0])
        stream.sample(1 + durations[0])
    except (ValueError, RuntimeError, TimeoutError) as exc:
        stream_error = str(exc)
    return {
        "hardware_executed": False,
        "execution_ready": False,
        "sample_frame": args.frame,
        "action": first_action.tolist(),
        "first_target_max_error_rad": float(abs(first_action - initial).max()),
        "start_guard_passed": bool(abs(first_action - initial).max() <= 0.1),
        "first_interpolation_guard_passed": stream_error is None,
        "first_interpolation_guard_error": stream_error,
        "inference_p50_ms": float(np.median(durations) * 1000),
        "inference_max_ms": max(durations) * 1000,
        "inference_deadline_passed": max(durations) <= 1 / inference.contract.fps,
    }


def rollout(args, inference, result):
    from igris_core import URDF_JOINT_NAMES, CycloneDdsBackend
    from igris_core.core.config import load_config
    from igris_ik.robot_geometry import RobotGeometry
    from igris_object_qp.walk_low_authority import PolicyOwnedWalkRobot

    cfg = load_config(args.profile)
    transport = dict(cfg["robot"])
    transport.update(stale_after_s=0.15, lowstate_stale_policy="fault", writer_quiet_s=3.0)
    cameras, tactile, bundle = make_sensors(args.sensors, inference.contract)
    geometry = RobotGeometry()
    stop = threading.Event()
    producer = None
    backend = None
    motion = None
    with ExitStack() as resources:
        for sensor in ([bundle] if bundle is not None else [*cameras.values(), *tactile.values()]):
            resources.callback(sensor.disconnect)
            sensor.connect()
        log = resources.enter_context((args.output / "commands.jsonl").open("w"))
        backend = RolloutBackend(
            CycloneDdsBackend(**transport),
            execute=args.mode == "execute",
            owned=inference.contract.owned,
            geometry=geometry,
            stop_file=args.stop_file,
            log=log,
        )
        try:
            with PolicyOwnedWalkRobot(
                config=args.profile,
                backend=backend,
                guard_mode="strict",
                boundary_policy="reject",
                walk_low_max_velocity_rad_s=args.max_velocity,
                walk_low_minimum_motion_duration_s=0.01,
            ) as robot:
                if robot.kinematic_modes != (1, 1, 1, 1, 1):
                    raise ValueError("rollout requires a PJS [1,1,1,1,1] profile")
                backend.backend.require_quiet(3)
                robot.prepare(mode="walk_low")
                for _ in range(3):
                    observation, _ = observe(backend, cameras, tactile, inference.contract, bundle=bundle)
                    inference(observation)
                inference.policy.reset()
                q = np.asarray(backend.snapshot()["joint_q"], float)
                reason = geometry.command_guard(q, q)
                if reason:
                    raise ValueError(reason)
                with robot.motion(
                    owned_joints=list(inference.contract.owned),
                    safety="limits",
                    tracking_error_gate=True,
                    sender_gap_gate=True,
                    boundary_policy="reject",
                ) as motion:
                    stream = PolicyStream(
                        backend.snapshot()["joint_q"],
                        owned=inference.contract.owned,
                        fps=inference.contract.fps,
                        max_velocity=args.max_velocity,
                        max_acceleration=args.max_acceleration,
                        max_jerk=args.max_jerk,
                    )
                    backend.stream = stream

                    def infer_once():
                        start = backend.clock()
                        observation, stamp = observe(
                            backend, cameras, tactile, inference.contract, bundle=bundle
                        )
                        action = inference(observation)
                        finished = backend.clock()
                        if finished - start > stream.period:
                            raise TimeoutError("observation/inference missed dataset-rate deadline")
                        stream.submit(action, observed_at=stamp, finished_at=finished)

                    infer_once()  # Start mismatch or slow inference fails before the first publish.

                    def produce():
                        deadline = backend.clock() + stream.period
                        try:
                            while not stop.wait(max(0, deadline - backend.clock())):
                                if backend.clock() - deadline > stream.period:
                                    raise TimeoutError("policy scheduling deadline missed; no catch-up")
                                infer_once()
                                deadline += stream.period
                        except BaseException as exc:
                            stream.fail(f"policy worker: {type(exc).__name__}: {exc}")

                    producer = threading.Thread(target=produce, name="act-inference", daemon=True)
                    end = backend.clock() + args.seconds
                    try:
                        producer.start()
                        while backend.clock() < end:
                            q = stream.sample(backend.clock())
                            targets = {URDF_JOINT_NAMES[i]: float(q[i]) for i in inference.contract.owned}
                            motion.servo(targets, unit="rad", duration=0.01, interpolation="linear")
                    finally:
                        stop.set()
                        # Release command authority before waiting for the inference worker.
                        backend.detach_overlay()
                        producer.join(timeout=5)
                        if producer.is_alive():
                            log.flush()
                            resources.pop_all()  # Do not tear down a camera under an active reader.
                            raise RuntimeError(
                                "policy worker stuck; publisher detached, sensor cleanup skipped"
                            )
        finally:
            stop.set()
            result.update(
                hardware_executed=bool(backend.hardware_commands),
                commands=backend.count,
                hardware_commands=backend.hardware_commands,
            )
            if motion is not None:
                (args.output / "motion_trace.json").write_text(json.dumps(motion.trace, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["check", "shadow", "execute"], default="check")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--dataset-root", type=Path, required=True, help="exact training dataset (meta/info.json)"
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--profile", type=Path, help="reviewed current igris_core TOML, including transport and gains"
    )
    parser.add_argument(
        "--sensors", type=Path, help="ROS2 cameras/tactile YAML; keys match checkpoint images"
    )
    parser.add_argument("--stop-file", type=Path)
    parser.add_argument(
        "--pjs-provenance-confirmed", action="store_true", help="training action is absolute PJS radians"
    )
    parser.add_argument("--fixed-hand-geometry-confirmed", action="store_true")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--max-velocity", type=float, default=0.5)
    parser.add_argument("--max-acceleration", type=float, default=3)
    parser.add_argument("--max-jerk", type=float, default=100)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    values = [args.seconds, args.max_velocity, args.max_acceleration, args.max_jerk]
    if not np.isfinite(values).all() or min(values) <= 0 or args.frame < 0:
        parser.error("positive finite duration/limits and nonnegative frame required")
    if args.mode != "check" and not all(
        [
            args.profile,
            args.sensors,
            args.stop_file,
            args.pjs_provenance_confirmed,
            args.fixed_hand_geometry_confirmed,
        ]
    ):
        parser.error(
            "shadow/execute require profile, sensors, stop-file, PJS provenance and fixed-hand confirmation"
        )
    if args.mode != "check" and args.stop_file.exists():
        parser.error("stop-file already exists; operator must clear it")
    args.output.mkdir(parents=True, exist_ok=False)
    result = {
        "mode": args.mode,
        "hardware_executed": False,
        "execution_ready": False,
        "error": None,
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
    }
    try:
        info = json.loads((args.dataset_root / "meta/info.json").read_text())
        inference = ActInference(args.checkpoint, info, args.device)
        with (args.checkpoint / "model.safetensors").open("rb") as weights:
            model_hash = hashlib.file_digest(weights, "sha256").hexdigest()
        result.update(
            owned_axes=list(inference.contract.owned),
            image_shapes=inference.contract.images,
            fps=inference.contract.fps,
            model_sha256=model_hash,
        )
        if args.mode == "check":
            result.update(check(args, inference))
        else:
            rollout(args, inference, result)
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
