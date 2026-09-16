#!/usr/bin/env python3
"""Evaluate a fixed checkpoint through stand -> forward -> stop, without hiding resets."""

import argparse
import hashlib
import json
import faulthandler
import time
from pathlib import Path
import subprocess

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--speeds", default="0,0.03,0.05,0.1")
parser.add_argument("--duration", type=float, default=30.0)
parser.add_argument("--seed", type=int, default=123)
parser.add_argument("--video", action="store_true")
parser.add_argument("--task", default="WBC-Slow-Flat-IGRISC-CustomHand-Nominal-v1")
parser.add_argument("--commands", help="WASD/QE combinations separated by commas; one case per environment")
parser.add_argument("--command-speeds", type=float, nargs=3, default=(.06, .04, .20), metavar=('VX', 'VY', 'WZ'),
                    help="Positive WASD/QE magnitudes in m/s, m/s, rad/s")
parser.add_argument("--sequence", action="store_true", help="Play command cases in sequence: 8 s move, 2 s stop")
parser.add_argument("--keyboard", action="store_true", help="Interactive WASD/QE, SPACE stop, ESC exit; GUI and one environment required")
parser.add_argument("--keyboard-ramp", type=float, default=0., help="Seconds to ramp from zero to a keyboard speed preset; zero reproduces step commands")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
from wbc_base.omni import KeyCommand, command_for_keys, sequence_command, ramp_command
try:
    command_for_keys('STOP', args.command_speeds)
    ramp_command((0.,)*3, (0.,)*3, args.command_speeds, .02, args.keyboard_ramp)
except ValueError as error:
    parser.error(str(error))
key_cases = [s.strip().upper() for s in args.commands.split(',')] if args.commands else None
if key_cases:
    for key in key_cases:
        command_for_keys(key)
if args.sequence:
    if not key_cases or args.keyboard:
        parser.error('--sequence requires --commands and cannot combine with --keyboard')
    args.duration = 10 * len(key_cases) + 10
if args.keyboard and (args.headless or args.num_envs != 1 or key_cases):
    parser.error('--keyboard requires GUI, --num_envs 1 and no --commands')
args.enable_cameras = args.enable_cameras or args.video
app = AppLauncher(args)

import gymnasium as gym
import numpy as np
import onnxruntime as ort
import torch

from wbc_base.compat import install_action_term_cfg_alias
install_action_term_cfg_alias()
import robros_lab_public.tasks  # noqa: F401
import wbc_base.slow_tasks  # noqa: F401
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_rl.rsl_rl import handle_deprecated_rsl_rl_cfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from rsl_rl.runners import OnPolicyRunner
from wbc_base.slow_env_cfg import WBCSlowPPORunnerCfg
from wbc_base.contract import CONTRACT, POLICY_JOINT_NAMES, OBSERVATION_TERMS


def main():
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.episode_length_s = args.duration + 2
    cfg.commands.base_velocity.resampling_time_range = (1000.0, 1000.0)
    cfg.commands.base_velocity.rel_standing_envs = 1.0
    cfg.viewer.eye = (2.8, 2.8, 2.0)
    cfg.viewer.lookat = (0.3, 0.0, 0.8)
    cfg.viewer.resolution = (960, 640)
    if args.keyboard or args.sequence:
        cfg.viewer.origin_type = "asset_root"
        cfg.viewer.asset_name = "robot"
        cfg.viewer.eye = (2.8, 2.8, 1.2)
        cfg.viewer.lookat = (0., 0., -.15)
    base = gym.make(args.task, cfg=cfg, render_mode="rgb_array" if args.video else None)
    wrapped = RslRlVecEnvWrapper(base)
    env = base.unwrapped
    agent = WBCSlowPPORunnerCfg()
    from importlib.metadata import version
    agent = handle_deprecated_rsl_rl_cfg(agent, version("rsl-rl-lib"))
    torch.set_num_threads(4)
    faulthandler.dump_traceback_later(60, repeat=True)
    runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=args.device)
    faulthandler.cancel_dump_traceback_later()
    runner.load(str(args.checkpoint), map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    runner.export_policy_to_onnx(str(args.output), "policy.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(args.output / "policy.onnx"), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    robot = env.scene["robot"]
    joints, joint_names = robot.find_joints(list(POLICY_JOINT_NAMES), preserve_order=True)
    feet, foot_names = robot.find_bodies([".*Ankle_Roll_Left.*", ".*Ankle_Roll_Right.*"], preserve_order=True)
    pelvis = robot.find_bodies(CONTRACT.pelvis_body)[0][0]
    knees = robot.find_bodies(["Link_Knee_Pitch_Left", "Link_Knee_Pitch_Right"], preserve_order=True)[0]
    sensor = env.scene.sensors["contact_forces"]
    sensor_feet = sensor.find_bodies(foot_names, preserve_order=True)[0]
    command_term = env.command_manager.get_term("base_velocity")
    speed_values = [float(v) for v in args.speeds.split(",")]
    speeds = torch.tensor([speed_values[i % len(speed_values)] for i in range(args.num_envs)], device=env.device)
    cases = [key_cases[i % len(key_cases)] for i in range(args.num_envs)] if key_cases else None
    keyboard = KeyCommand(args.command_speeds)
    keyboard_velocity = (0., 0., 0.)
    quit_requested = False
    if args.keyboard:
        import carb.input
        import omni.appwindow
        input_interface = carb.input.acquire_input_interface()
        app_window = omni.appwindow.get_default_app_window()
        input_keyboard = app_window.get_keyboard()
        def on_key(event, *unused):
            nonlocal quit_requested
            if event.type not in (carb.input.KeyboardEventType.KEY_PRESS,
                                  carb.input.KeyboardEventType.KEY_RELEASE,
                                  carb.input.KeyboardEventType.KEY_REPEAT):
                return True  # CHAR events carry text, not a KeyboardInput enum.
            if event.type == carb.input.KeyboardEventType.KEY_PRESS:
                keyboard.update(event.input.name, True)
                quit_requested |= event.input.name == 'ESCAPE'
            elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
                keyboard.update(event.input.name, False)
            # Consume walking keys before Kit's SPACE play/pause shortcut.
            return event.input.name not in ('W', 'S', 'A', 'D', 'Q', 'E', 'SPACE', 'ESCAPE')
        subscription = input_interface.subscribe_to_input_events(
            lambda event: on_key(event.event), device=input_keyboard,
            order=carb.input.SUBSCRIPTION_ORDER_FIRST)
        import omni.ui as ui
        controls_window = ui.Window('Walking commands', width=360, height=130)
        with controls_window.frame:
            with ui.VStack():
                ui.Label('W/S: forward/back   A/D: left/right\nQ/E: turn left/right   SPACE: stop\nRelease keys or leave window: stop   ESC: exit')
                command_status = ui.Label('STOP')
        print('W/S forward/back | A/D left/right | Q/E turn | SPACE stop | ESC exit', flush=True)
    history_shapes = env.observation_manager.group_obs_term_dim["policy"]
    assert tuple(joint_names) == POLICY_JOINT_NAMES
    assert [tuple(x) for x in history_shapes] == [(size * 2,) for _, size in OBSERVATION_TERMS]
    deployment = {
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "onnx_sha256": hashlib.sha256((args.output / "policy.onnx").read_bytes()).hexdigest(),
        "history_layout": "term-major, oldest-to-newest within each term",
        "observation_terms": list(OBSERVATION_TERMS), "joint_names": list(joint_names),
        "all_joint_names": list(robot.joint_names), "action_scale": CONTRACT.action_scale,
        "default_joint_pos": robot.data.default_joint_pos[0].cpu().tolist(),
        "stiffness": robot.data.default_joint_stiffness[0].cpu().tolist(),
        "damping": robot.data.default_joint_damping[0].cpu().tolist(),
        "body_names": list(robot.body_names),
        "body_masses": robot.root_physx_view.get_masses()[0].cpu().tolist(),
        "actuator_initial_delay_steps": {
            name: actuator.positions_delay_buffer.time_lags.cpu().tolist()
            for name, actuator in robot.actuators.items() if hasattr(actuator, "positions_delay_buffer")
        },
        "physics_device": str(env.device),
        "physics_dt": env.physics_dt, "policy_dt": env.step_dt,
        "root_semantic": "torso", "quaternion_order": "wxyz",
    }
    (args.output / "deployment.json").write_text(json.dumps(deployment, indent=2) + "\n")
    alive = torch.ones(args.num_envs, dtype=torch.bool, device=env.device)
    first_done = np.full(args.num_envs, np.nan)
    first_failure_terms = {}
    previous_contact = sensor.data.current_contact_time[:, sensor_feet] > 0
    trace = {key: [] for key in ["t", "command", "alive", "done", "pelvis_pos", "pelvis_vel", "root_pos",
                                "root_quat", "root_ang_vel", "joint_pos", "joint_vel", "action", "observation",
                                "feet_pos", "feet_contact", "feet_quat", "knee_pos", "pelvis_quat", "command_xyz"]}
    steps = []
    video = None
    parity_max = 0.0
    observation = wrapped.get_observations()
    if args.video:
        # Warm renderer without advancing physics or adding observation history.
        base.render()  # Lazily creates the RGB annotator before warming it.
        for _ in range(20):
            env.sim.render()
    try:
        for index in range(round(args.duration / env.step_dt)):
            if quit_requested or not app.app.is_running():
                break
            wall_start = time.monotonic()
            t = index * env.step_dt
            command = torch.zeros(args.num_envs, 3, device=env.device)
            label = 'STOP'
            if args.keyboard:
                if not app_window.is_focused():
                    keyboard.pressed.clear()
                keyboard_velocity = ramp_command(keyboard_velocity, keyboard.command(), args.command_speeds,
                                                 env.step_dt, args.keyboard_ramp)
                command[:] = torch.tensor(keyboard_velocity, device=env.device)
                label = ''.join(sorted(keyboard.pressed)) or 'STOP'
                command_status.text = f'{label} | vx,vy,wz = {tuple(round(v,3) for v in keyboard_velocity)}'
            elif args.sequence:
                value, label = sequence_command(t, key_cases, args.command_speeds)
                command[:] = torch.tensor(value, device=env.device)
            elif cases and 5 <= t < 20:
                command[:] = torch.tensor([command_for_keys(key, args.command_speeds) for key in cases], device=env.device)
                label = cases[0]
            elif not cases and 5 <= t < 20:
                command[:, 0] = speeds
                label = f'vx={float(speeds[0]):.2f}'
            speed = command[:, 0]
            command_term.vel_command_b[:] = command
            command_term.is_standing_env[:] = (command[:, :2].norm(dim=-1) <= .005) & (command[:, 2].abs() <= .01)
            # Command changes are seen on the next regular physics/observation update.
            # Never append a second history sample at the same simulation time.
            with torch.inference_mode():
                action = policy(observation)
                if index in (0, 1, 250, 251, 999, 1000):
                    raw = observation["policy"].cpu().numpy()
                    predicted = np.concatenate([session.run(None, {session.get_inputs()[0].name: row[None]})[0]
                                                for row in raw])
                    parity_max = max(parity_max, float(np.max(np.abs(predicted - action.cpu().numpy()))))
                obs_before = observation["policy"].cpu().numpy()
                observation, _, done, _ = wrapped.step(action)
            new_failure = alive & done.bool()
            for env_index in new_failure.nonzero().flatten().cpu().tolist():
                first_failure_terms[str(env_index)] = [name for name in env.termination_manager.active_terms
                                                      if bool(env.termination_manager.get_term(name)[env_index])]
            first_done[new_failure.cpu().numpy()] = t + env.step_dt
            alive &= ~done.bool()
            contact = sensor.data.current_contact_time[:, sensor_feet] > 0
            touch = contact & ~previous_contact & alive[:, None]
            foot_pos = robot.data.body_pos_w[:, feet]
            for env_index, foot_index in touch.nonzero().cpu().tolist():
                delta = foot_pos[env_index, foot_index] - foot_pos[env_index, 1-foot_index]
                delta_local = quat_apply_inverse(yaw_quat(robot.data.body_quat_w[env_index, pelvis]), delta)
                steps.append([t, env_index, foot_index, float(delta_local[0]), float(delta_local[1]), float(speed[env_index])])
            previous_contact = contact.clone()
            values = {
                "t": t + env.step_dt, "command": speed, "command_xyz": command, "alive": alive, "done": done,
                "pelvis_pos": robot.data.body_pos_w[:, pelvis],
                "pelvis_vel": quat_apply_inverse(yaw_quat(robot.data.body_quat_w[:, pelvis]), robot.data.body_lin_vel_w[:, pelvis]),
                "root_pos": robot.data.root_pos_w, "root_quat": robot.data.root_quat_w,
                "root_ang_vel": robot.data.root_ang_vel_b,
                "joint_pos": robot.data.joint_pos, "joint_vel": robot.data.joint_vel,
                "action": action, "observation": obs_before, "feet_pos": foot_pos, "feet_contact": contact,
                "feet_quat": robot.data.body_quat_w[:, feet], "knee_pos": robot.data.body_pos_w[:, knees],
                "pelvis_quat": robot.data.body_quat_w[:, pelvis],
            }
            for key, value in values.items():
                trace[key].append(value.detach().cpu().numpy().copy() if isinstance(value, torch.Tensor) else value)
            if args.video and index % 2 == 0:
                frame = base.render()
                if key_cases or args.keyboard:
                    from PIL import Image, ImageDraw
                    annotated = Image.fromarray(frame)
                    draw = ImageDraw.Draw(annotated)
                    draw.rectangle((0, 0, 960, 35), fill='black')
                    draw.text((12, 10), f'{label} | t={t:.1f}s | vx,vy,wz={command[0].tolist()}', fill='white')
                    frame = np.asarray(annotated)
                if video is None:
                    from PIL import Image
                    Image.fromarray(frame).save(args.output / "first_frame.png")
                    height, width = frame.shape[:2]
                    video = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                                              "-s", f"{width}x{height}", "-r", "25", "-i", "-", "-an", "-c:v", "libx264",
                                              "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p", str(args.output / "isaac.mp4")], stdin=subprocess.PIPE)
                video.stdin.write(frame.tobytes())
            if index % 250 == 0:
                print(f"EVAL t={t:.1f}s alive={int(alive.sum())}/{args.num_envs}", flush=True)
            if args.video and args.num_envs == 1 and not bool(alive[0]):
                break
            if not bool(alive.any()):
                break
            if args.keyboard:
                time.sleep(max(0., env.step_dt - (time.monotonic() - wall_start)))
    finally:
        if args.keyboard:
            input_interface.unsubscribe_to_input_events(subscription)
        if video is not None:
            video.stdin.close()
            if video.wait() != 0:
                raise RuntimeError("ffmpeg failed")
        base.close()
    arrays = {key: np.asarray(value) for key, value in trace.items()}
    arrays["step_events"] = np.asarray(steps).reshape(-1, 6)
    arrays["first_failure_s"] = first_done
    arrays["joint_names"] = np.asarray(robot.joint_names)
    if cases:
        arrays["case_names"] = np.asarray(cases)
    np.savez_compressed(args.output / "rollout.npz", **arrays)
    summary = {"task": args.task, "checkpoint": str(args.checkpoint), "seed": args.seed, "num_envs": args.num_envs,
               "duration_s": args.duration, "observed_duration_s": float(arrays["t"][-1]),
               "schedule": "stand 0-5s, forward 5-20s, stop 20-30s",
               "ever_failed": int(np.isfinite(first_done).sum()), "onnx_max_abs_error": parity_max,
               "first_failure_terms": first_failure_terms,
               "metrics_scope": "Velocity error uses pre-failure samples only; every failed env remains in survival denominator.",
               "by_speed": {}}
    if key_cases or args.keyboard:
        summary.update(command_cases=key_cases, command_speeds=args.command_speeds, keyboard=args.keyboard,
                       keyboard_ramp_s=args.keyboard_ramp, sequence=args.sequence,
                       schedule='WASD/QE sequence' if args.sequence else 'keyboard' if args.keyboard else 'stand 0-5s, command 5-20s, stop 20-30s')
    speed_np = speeds.cpu().numpy()
    for velocity in ([] if key_cases or args.keyboard else speed_values):
        mask = np.isclose(speed_np, velocity)
        valid = arrays["alive"][:, mask]
        moving = (arrays["t"] >= 5) & (arrays["t"] < 20)
        valid_moving = valid & moving[:, None]
        error = np.abs(arrays["pelvis_vel"][:, mask, 0] - arrays["command"][:, mask])
        survivors = mask & ~np.isfinite(first_done)
        drift = (np.linalg.norm(arrays["pelvis_pos"][-1, survivors, :2]
                               - arrays["pelvis_pos"][round(20/env.step_dt), survivors, :2], axis=-1)
                 if survivors.any() and arrays["t"][-1] > 20 else np.array([]))
        events = arrays["step_events"]
        event_mask = np.isin(events[:, 1], np.flatnonzero(mask)) & (events[:, 0] >= 5) & (events[:, 0] < 20)
        lengths = np.abs(events[event_mask, 3])
        summary["by_speed"][str(velocity)] = {
            "envs": int(mask.sum()), "survived": int(survivors.sum()),
            "velocity_mae_m_s": float(error[valid_moving].mean()) if valid_moving.any() else None,
            "survivor_stop_drift_m": float(drift.mean()) if len(drift) else None,
            "step_count": int(len(lengths)), "step_length_abs_p95_m": float(np.percentile(lengths, 95)) if len(lengths) else None,
        }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if parity_max > 1e-4:
        raise RuntimeError(f"ONNX parity failed: {parity_max}")


if __name__ == "__main__":
    try:
        main()
    finally:
        app.app.close()
