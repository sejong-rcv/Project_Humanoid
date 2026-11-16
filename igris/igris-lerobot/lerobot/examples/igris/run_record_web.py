"""Robot Record Studio. Opening the page neither connects sensors nor moves the robot."""

import argparse
import json
import logging
import queue
import signal
import threading
import time
import webbrowser
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import draccus
import numpy as np
import yaml
from run_act_direct import initial_command

from lerobot.robots.igris_c.act_direct import PERIOD, InterpolatedTarget, next_deadline, require_deadline
from lerobot.robots.igris_c.act_pregrasp import UPPER_BODY, PreGraspReset
from lerobot.robots.igris_c.direct_dds import DirectDDS, lowcmd, vector
from lerobot.robots.igris_c.record_handoff import DEFAULT_ROOT, ViserTowHandoff
from lerobot.robots.igris_c.record_poses import RecordPoses
from lerobot.robots.igris_c.record_web import DEFAULT_CUMULATIVE_REPO, DEFAULT_OUTPUT_DIR, RecordWebControl
from lerobot.scripts.lerobot_record import RecordConfig, record


class InitPose:
    """Use Policy Studio's pose, guards and trajectory without loading a policy."""

    def __init__(self, config, output, poses=None, handoff_root=None):
        self.cfg = yaml.safe_load(Path(config).read_text())
        self.output = Path(output)
        self.poses = poses
        self.handoff_root = handoff_root
        pose = json.loads(Path(self.cfg["pregrasp_pose"]).read_text())
        if pose.get("schema") != "igris-init-pose-v1":
            raise ValueError("Init Pose requires the same 17-axis waist + arms pose as Policy Studio")
        self.name = pose.get("name", self.cfg["pregrasp_pose"])

    def __call__(self, stopped, update):
        self._run(stopped, update)

    def move(self, action, stopped, update):
        if self.poses is None:
            raise ValueError("record poses are not configured")
        self._run(stopped, update, action)

    def _run(self, stopped, update, action=None):
        requested_at = time.monotonic()
        if self.handoff_root is None:
            return self._execute(stopped, update, action, requested_at=requested_at)
        if action:
            request = self.poses.motion_request(action)
        else:
            pose = json.loads(Path(self.cfg["pregrasp_pose"]).read_text())
            request = dict(
                schema="igris-record-motion-v1",
                action="init_pose",
                segments=[
                    dict(
                        targets=dict(zip(map(str, UPPER_BODY), pose["positions"], strict=True)),
                        arrival_axes=UPPER_BODY,
                    )
                ],
            )
        request.update(
            limits={name: self.cfg["max_" + name] for name in ("velocity", "acceleration", "jerk")},
            start_tolerance=min(self.cfg["start_tolerance"], 0.2),
            stop_file=str(Path(self.cfg["stop_file"]).resolve()),
        )
        with ViserTowHandoff(
            self.handoff_root,
            self.output / "_tow_handoffs",
            stopped,
            update,
            auto_resume=action in ("pre_pick", "post_grasp_place"),
        ) as handoff:
            handoff.execute(request)

    def _execute(self, stopped, update, action=None, *, requested_at):
        cfg = self.cfg
        output = (
            self.output
            / ("_pose_moves" if action else "_init_pose")
            / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        )
        output.mkdir(parents=True, exist_ok=False)
        result = {
            "hardware_executed": False,
            "dds_write_attempts": 0,
            "dds_writes": 0,
            "error": None,
            "pose_file": cfg["pregrasp_pose"],
            "collision_checked": False,
            "action": action or "init_pose",
            "requested_at": requested_at,
            "timing_s": {},
        }
        dds = DirectDDS(cfg)

        def check_stop():
            if stopped.is_set():
                raise InterruptedError("operator stopped Init Pose")
            if Path(cfg["stop_file"]).exists():
                raise RuntimeError(f"operator stop file: {cfg['stop_file']}")

        try:
            check_stop()
            params = yaml.safe_load(Path(cfg["controller_params"]).read_text())["igris_c_param_server"][
                "ros__parameters"
            ]
            limits = (
                vector(params["position_min"], "lower limits"),
                vector(params["position_max"], "upper limits"),
            )
            if np.any(limits[0] >= limits[1]):
                raise ValueError("invalid joint limits")
            dds.connect()
            until = time.monotonic() + 10
            while True:
                check_stop()
                try:
                    dds.snapshot()
                    break
                except TimeoutError:
                    if time.monotonic() >= until:
                        raise
                    stopped.wait(0.02)
            result["timing_s"]["telemetry_ready"] = time.monotonic() - requested_at
            quiet_until = time.monotonic() + 3.0
            while time.monotonic() < quiet_until:
                check_stop()
                dds.snapshot()
                stopped.wait(0.02)
            state = dds.snapshot()
            q, kp, kd = initial_command(state, cfg, UPPER_BODY)

            def target_factory(start):
                return InterpolatedTarget(
                    start, SimpleNamespace(owned=tuple(UPPER_BODY), fps=15), UPPER_BODY, limits, cfg
                )

            target = target_factory(q)
            target._positions(q)
            if action:
                resets = self.poses.prepare(action, target_factory, q, kp, kd, output, execute=True)
                result.update(
                    profile_sha256=self.poses.sha256,
                    profile_file=str(self.poses.path),
                    pose_file=str(output / "step-0.json"),
                )
                for item in resets:
                    item.events.clear()
                result["segments"] = [
                    {"pose_sha256": item.pose_sha256, "events": item.events} for item in resets
                ]
            else:
                resets = [PreGraspReset(target, cfg["pregrasp_pose"], kp, kd, execute=True)]
            reset = resets[0]
            result.update(pose_sha256=reset.pose_sha256, events=reset.events)
            lowcmd(dds.types, q, kp, kd, 0, dds.frame).serialize()
            # Validate the entire return before opening the writer, then blend READY gains.
            reset.plan(time.monotonic() + 0.5)
            reset.transition("ready_gains", time.monotonic())
            check_stop()
            result["timing_s"]["preflight_complete"] = time.monotonic() - requested_at
            dds.arm(True)
            origin = time.monotonic()
            tick, deadline = 1, origin + PERIOD
            segment = 0
            with (output / "commands.jsonl").open("x") as log:
                while True:
                    stopped.wait(max(0, deadline - time.monotonic()))
                    check_stop()
                    now = time.monotonic()
                    if now - origin > 60:
                        raise TimeoutError("Init Pose exceeded 60 seconds")
                    require_deadline(now, deadline, gate=cfg["sender_gap_gate"])
                    state = dds.snapshot()
                    q, kp, kd = reset.sample(now, state["joint_q"])
                    message = lowcmd(dds.types, q, kp, kd, tick, dds.frame)
                    result["dds_write_attempts"] += 1
                    result["hardware_executed"] = True
                    dds.writer.write(message)
                    result["dds_writes"] += 1
                    result["timing_s"].setdefault("first_command", now - requested_at)
                    if reset.phase == "moving":
                        result["timing_s"].setdefault("moving", now - requested_at)
                    log.write(
                        json.dumps({"at": now, "phase": reset.phase, "segment": segment, "q": q.tolist()})
                        + "\n"
                    )
                    update(
                        init_phase=reset.phase,
                        pose_segment=segment + 1,
                        pose_segments=len(resets),
                        **{
                            key: result[key]
                            for key in ("hardware_executed", "dds_write_attempts", "dds_writes")
                        },
                    )
                    if reset.phase == "waiting":
                        if segment + 1 == len(resets):
                            break
                        check_stop()
                        segment += 1
                        reset = resets[segment]
                        reset.plan(now)
                    tick += 1
                    deadline = next_deadline(deadline, time.monotonic(), gate=cfg["sender_gap_gate"])
        except BaseException as exc:
            result["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            try:
                dds.close()
            finally:
                result["timing_s"]["closed"] = time.monotonic() - requested_at
                (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                update(
                    **{key: result[key] for key in ("hardware_executed", "dds_write_attempts", "dds_writes")}
                )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config_path", type=Path, default=Path("examples/igris/record_robot_local.yaml"))
    parser.add_argument("--init-config", type=Path, default=Path("examples/igris/act_inference_1kg40.yaml"))
    parser.add_argument("--pose-config", type=Path, default=Path("examples/igris/record_poses.json"))
    parser.add_argument("--tow-handoff-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="read-only web layout; disable recording and robot commands",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--cumulative-repo-id",
        default=DEFAULT_CUMULATIVE_REPO,
        help="append finalized sessions to this Hub dataset; empty string enables separate session repos",
    )
    parser.add_argument("--web-host", choices=("127.0.0.1", "0.0.0.0"), default="0.0.0.0")
    parser.add_argument("--web-port", type=int, default=8129)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args(argv)
    cfg = draccus.parse(RecordConfig, config_path=args.config_path, args=[])
    poses = RecordPoses(args.pose_config)
    web = RecordWebControl(
        cfg,
        args.output_dir,
        host=args.web_host,
        port=args.web_port,
        init_pose=None
        if args.preview_only
        else InitPose(args.init_config, args.output_dir, poses, args.tow_handoff_root),
        poses=poses,
        preview_only=args.preview_only,
        cumulative_repo_id=args.cumulative_repo_id,
    )
    signal.signal(signal.SIGINT, lambda *_: web.stop())
    signal.signal(signal.SIGTERM, lambda *_: web.stop())
    print(f"Record Studio: {web.url} (bind={args.web_host}; waiting for browser Start)", flush=True)
    try:
        if args.open_browser:
            threading.Thread(target=webbrowser.open_new_tab, args=(web.url,), daemon=True).start()
        while not web.closed.is_set():
            try:
                config = web.requests.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                dataset = record(config, web_control=web)
                web.upload_dataset(dataset, config.dataset)
            except Exception as exc:
                logging.exception("Recording or Hub upload failed")
                web.finish(f"{type(exc).__name__}: {exc}")
            else:
                web.finish()
    finally:
        web.close()


if __name__ == "__main__":
    main()
