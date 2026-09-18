#!/usr/bin/python3 -I
"""SIM-gated native SDK -> DDS -> vendor controller -> MuJoCo evaluation."""
import argparse
import faulthandler
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import igris_c_sdk as sdk
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from wbc_base.omni import command_for_keys, sequence_command
from slow_policy_runtime import (ObservationHistory, PhysicsLog, POLICY_SDK_INDICES,
                                 SDK_NAMES, gravity_in_body, torso_imu, map_vendor_ankle_gains)


def main():
    faulthandler.enable()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deployment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--physics", type=Path, required=True)
    parser.add_argument("--speed", type=float, default=0.05)
    parser.add_argument("--duration", type=float, default=30)
    parser.add_argument("--command", help="WASD/QE combination, or STOP, replacing --speed")
    parser.add_argument("--command-speeds", type=float, nargs=3, default=(.06, .04, .20), metavar=('VX', 'VY', 'WZ'),
                        help="Positive WASD/QE magnitudes in m/s, m/s, rad/s")
    parser.add_argument("--sequence", help="Comma-separated WASD/QE combinations: 8 s command, 2 s stop")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--startup", choices=("policy-reset", "contract", "home", "walk-crouch"), default="policy-reset",
                        help="policy-reset uses calibrated ankle motor gains and requires a GC-disabled SIM; other modes reproduce legacy trials")
    args = parser.parse_args()
    try:
        command_for_keys('STOP', args.command_speeds)
    except ValueError as error:
        parser.error(str(error))
    if args.command and args.sequence:
        parser.error('Choose --command or --sequence')
    keys = [s.strip().upper() for s in args.sequence.split(',')] if args.sequence else None
    for key in keys or ([args.command] if args.command else []):
        command_for_keys(key)
    if keys:
        args.duration = 10 * len(keys) + 10
    if os.environ.get("WBC_SIM_ISOLATED") != "1":
        raise RuntimeError("Only run in the isolated simulation container")
    policy_reset = args.startup == "policy-reset"
    if policy_reset and args.prepare_only:
        raise ValueError("policy-reset requires the active policy; prepare-only is a legacy standby check")
    if policy_reset:
        import yaml
        config = yaml.safe_load(Path("/robros/robot_docker.yaml").read_text())
        if config["igris_c"]["controller"]["GravityCompensationModule"]["enabled"] is not False:
            raise RuntimeError("policy-reset requires GravityCompensationModule.enabled=false at container startup")
    args.output.mkdir(parents=True, exist_ok=False)
    spec = json.loads((args.deployment / "deployment.json").read_text())
    assert spec["joint_names"] == [SDK_NAMES[i] for i in POLICY_SDK_INDICES]
    latest = {}
    imu_mount = None
    lock = threading.Lock()
    def low_callback(msg):
        joints = msg.joint_state()
        imu = msg.imu_state()
        sample = {"wall": time.monotonic(), "q": np.array([j.q() for j in joints]),
                  "dq": np.array([j.dq() for j in joints]), "quat": np.array(imu.quaternion()),
                  "gyro": np.array(imu.gyroscope()), "status": [j.status_bits() for j in joints]}
        with lock:
            latest["low"] = sample
    def state_callback(msg):
        with lock:
            latest["state"] = (time.monotonic(), msg.environment(), msg.state())
    def snapshot(require_low=True):
        with lock:
            state, low = latest.get("state"), latest.get("low")
        now = time.monotonic()
        if state is None or now-state[0] > 1 or state[1] != sdk.RobotEnvironment.ROBOT_ENV_SIM:
            raise RuntimeError("Missing fresh ROBOT_ENV_SIM state")
        if require_low and (low is None or now-low["wall"] > .1 or len(low["q"]) != 31):
            raise RuntimeError("Missing fresh 31-axis LowState")
        if low is not None and imu_mount is not None:
            low = low.copy()
            low["raw_quat"], low["raw_gyro"] = low["quat"], low["gyro"]
            low["quat"], low["gyro"] = torso_imu(low["quat"], low["gyro"], imu_mount)
        return state, low
    channel = sdk.ChannelFactory.Instance()
    channel.Init(0, "igris_c_001")
    time.sleep(.5)
    client = sdk.IgrisC_Client(); client.Init(); client.SetTimeout(5.)
    state_sub = sdk.RobotStateSubscriber("rt/robotstate", sdk.QosProfile.SensorData())
    low_sub = sdk.LowStateSubscriber("rt/lowstate", sdk.QosProfile.SensorData())
    state_sub.init(state_callback); low_sub.init(low_callback)
    publisher = sdk.LowCmdPublisher("rt/lowcmd", sdk.QosProfile.SensorData()); publisher.init()
    services = []
    def call(label, function, *values):
        snapshot(require_low=False)
        result = function(*values, 5000)
        entry = {"label": label, "success": result.success(), "message": result.message(), "wall": time.monotonic()}
        services.append(entry); print(entry, flush=True)
        if not entry["success"]:
            raise RuntimeError(f"Service failed: {label}")
    try:
        time.sleep(2)
        call("resume", client.SendMujocoSimCmd, sdk.MujocoSimCommandType.MUJOCO_SIM_RESUME)
        time.sleep(1)
        call("torque_on", client.SetTorque, sdk.TorqueType.TORQUE_ON)
        time.sleep(2)
        call("home", client.SendControlModeCommand, sdk.ControlModeCommandType.CONTROL_MODE_CMD_MOTION_PRESET, "HOME", False)
        time.sleep(3)
        if snapshot()[0][2] != sdk.RobotControlState.ROBOT_STATE_HIGH_MOTION_STANDBY:
            call("high_joint", client.SendControlModeCommand,
                 sdk.ControlModeCommandType.CONTROL_MODE_CMD_HIGH_LEVEL_JOINT_CONTROL, "", False)
            time.sleep(.5)
            call("home_hold", client.SendControlModeCommand,
                 sdk.ControlModeCommandType.CONTROL_MODE_CMD_MOTION_PRESET, "HOME", False)
            time.sleep(3)
        if args.startup in ("contract", "walk-crouch"):
            call("walk_standby", client.SendControlModeCommand,
                 sdk.ControlModeCommandType.CONTROL_MODE_CMD_HIGH_LEVEL_WALKMODE_ON, "", False)
            time.sleep(3)
        physics = PhysicsLog(args.physics)
        import mujoco
        mj_model = mujoco.MjModel.from_binary_path(str(args.physics)+".mjb")
        hands = []
        for name in ("l_hand_rcv", "r_hand_rcv"):
            body_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, name)
            if body_id < 0 or mj_model.body_mass[body_id] <= 0:
                raise RuntimeError(f"RCV hand model required: missing massive body {name}")
            hands.append({"name": name, "mass_kg": float(mj_model.body_mass[body_id]),
                          "mount_position_m": mj_model.body_pos[body_id].tolist(),
                          "mount_quaternion_wxyz": mj_model.body_quat[body_id].tolist(),
                          "inertia_kg_m2": mj_model.body_inertia[body_id].tolist()})
        site = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "base_link_imu_site")
        if site < 0 or mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, mj_model.site_bodyid[site]) != "torso":
            raise RuntimeError("Expected torso-mounted vendor IMU site")
        imu_mount = mj_model.site_quat[site].copy()
        policy_default = np.array([spec["default_joint_pos"][spec["all_joint_names"].index(name)]
                                   for name in spec["joint_names"]])
        for attempt in range(15):
            if policy_reset:
                # HOME without compensation is not a stable deployment standby.
                # This simulation profile resets only after the policy owns LOW.
                state, low = snapshot(); ph = physics.latest(); pose_limit = None
                break
            call("reset", client.SendMujocoSimCmd, sdk.MujocoSimCommandType.MUJOCO_SIM_RESET)
            ready_since = None
            ready_deadline = time.monotonic()+8
            previous_observed = time.monotonic()
            while time.monotonic() < ready_deadline:
                state, low = snapshot(); ph = physics.latest(); now = time.monotonic()
                ready_state = (sdk.RobotControlState.ROBOT_STATE_WALK_HIGH_MOTION_STANDBY if args.startup != "home"
                               else sdk.RobotControlState.ROBOT_STATE_HIGH_MOTION_STANDBY)
                pose_limit = {"contract": .2, "home": .4, "walk-crouch": .45}[args.startup]
                valid = (state[2] == ready_state
                         and now-previous_observed <= .04
                         and now-ph["wall"] <= .04 and now-low["wall"] <= .04
                         and ph["body_pose"][1,2] >= .84
                         and gravity_in_body(low["quat"])[2] <= -np.cos(np.deg2rad(10))
                         and np.linalg.norm(low["gyro"]) <= .2
                         and np.linalg.norm(ph["torso_velocity"][3:]) <= .3
                         and np.max(np.abs(low["dq"][POLICY_SDK_INDICES])) <= .5
                         and np.max(np.abs(low["q"][POLICY_SDK_INDICES]-policy_default)) <= pose_limit
                         and not any(low["status"]))
                previous_observed = now
                ready_since = (now if ready_since is None else ready_since) if valid else None
                if ready_since is not None and now-ready_since >= 2:
                    break
                time.sleep(.02)
            print(f"READY attempt={attempt+1} torso_z={ph['body_pose'][1,2]:.3f} state={state[2]} valid={valid} "
                  f"q_error={np.max(np.abs(low['q'][POLICY_SDK_INDICES]-policy_default)):.4f}", flush=True)
            if ready_since is not None and time.monotonic()-ready_since >= 2:
                break
        else:
            raise RuntimeError("Vendor WALK_STANDBY could not establish deployment-contract readiness")
        frame_checks = []
        for _ in range(50):
            state, low = snapshot(); ph = physics.latest()
            cosine = abs(float(np.dot(low["quat"], ph["body_pose"][1,3:])))
            frame_checks.append([time.monotonic(), abs(low["wall"]-ph["wall"]),
                                 2*np.arccos(np.clip(cosine,-1,1)),
                                 np.linalg.norm(low["gyro"]-ph["torso_velocity"][:3])])
            time.sleep(.02)
        checks = np.array(frame_checks)
        preflight = {"services": services, "environment": str(state[1]), "state": str(state[2]),
                     "rcv_hands": hands, "plant_mass_kg": float(mj_model.body_mass.sum()),
                     "plant_mjb_sha256": hashlib.sha256(Path(str(args.physics)+".mjb").read_bytes()).hexdigest(),
                     "frame_check_columns": ["wall", "sample_skew_s", "quaternion_error_rad", "gyro_error_rad_s"],
                     "frame_checks": frame_checks, "ready_physics_wall": ph["wall"],
                     "ready_pelvis_z": float(ph["body_pose"][0,2]), "ready_q": low["q"].tolist(),
                     "imu_mount_quaternion_torso_to_sensor": imu_mount.tolist(),
                     "startup": args.startup, "deployment_contract_compliant": args.startup == "contract",
                     "frame_check_scope": "before policy reset" if policy_reset else "stable standby",
                     "startup_pose_limit_rad": pose_limit,
                     "startup_max_q_error_rad": float(np.max(np.abs(low["q"][POLICY_SDK_INDICES]-policy_default)))}
        (args.output / "preflight.json").write_text(json.dumps(preflight, indent=2))
        if not policy_reset and (np.max(checks[:,2]) > .05 or np.max(checks[:,3]) > .2):
            raise RuntimeError("Native IMU does not match training torso frame")
        if args.prepare_only:
            return
        options = ort.SessionOptions(); options.intra_op_num_threads = options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        model = args.deployment / "policy.onnx"
        if hashlib.sha256(model.read_bytes()).hexdigest() != spec["onnx_sha256"]:
            raise RuntimeError("Policy hash differs from Isaac export")
        session = ort.InferenceSession(str(model), sess_options=options, providers=["CPUExecutionProvider"])
        q_default, kp, kd = low["q"].copy(), np.full(31,30.), np.full(31,3.)
        for index, name in enumerate(spec["all_joint_names"]):
            slot = SDK_NAMES.index(name)
            q_default[slot] = spec["default_joint_pos"][index]
            kp[slot], kd[slot] = spec["stiffness"][index], spec["damping"][index]
        if policy_reset:
            kp, kd = map_vendor_ankle_gains(kp, kd)
        (args.output / "applied_gains.json").write_text(json.dumps({
            "profile": "ankle_mapped_native_waist_v1" if policy_reset else "legacy_unmapped",
            "kp": kp.tolist(), "kd": kd.tolist(),
            "gravity_compensation_required_disabled": policy_reset}, indent=2))
        def publish(target):
            command = sdk.LowCmd()
            motors = []
            for i in range(31):
                motor = sdk.MotorCmd(); motor.id(i); motor.q(float(target[i])); motor.dq(0.); motor.tau(0.)
                motor.kp(float(kp[i])); motor.kd(float(kd[i])); motors.append(motor)
            command.motors(motors); command.kinematic_modes([sdk.KinematicMode.PJS]*5)
            if not publisher.write(command):
                raise RuntimeError("LowCmd publish failed")
        hold = q_default.copy() if policy_reset else low["q"].copy()
        handoff_running = threading.Event(); handoff_running.set()
        def handoff():
            while handoff_running.is_set():
                publish(hold); time.sleep(.02)
        thread = threading.Thread(target=handoff); thread.start()
        try:
            call("low", client.SendControlModeCommand,
                 sdk.ControlModeCommandType.CONTROL_MODE_CMD_LOW_LEVEL_JOINT_CONTROL, "", False)
            mode_deadline = time.monotonic()+2
            while time.monotonic() < mode_deadline:
                state, low = snapshot()
                if state[2] == sdk.RobotControlState.ROBOT_STATE_LOW:
                    break
                time.sleep(.01)
            else:
                raise RuntimeError(f"LOW not observed: {state[2]}")
        finally:
            handoff_running.clear(); thread.join()
        state, low = snapshot()
        if state[2] != sdk.RobotControlState.ROBOT_STATE_LOW:
            raise RuntimeError(f"LOW not observed: {state[2]}")
        if policy_reset:
            call("policy_reset", client.SendMujocoSimCmd, sdk.MujocoSimCommandType.MUJOCO_SIM_RESET)
            time.sleep(.02)
            state, low = snapshot(); ph = physics.latest()
            if (state[2] != sdk.RobotControlState.ROBOT_STATE_LOW or any(low["status"])
                    or time.monotonic()-ph["wall"] > .04 or ph["body_pose"][1,2] < .84
                    or gravity_in_body(low["quat"])[2] > -np.cos(np.deg2rad(10))):
                raise RuntimeError("Policy reset did not produce a fresh upright SIM state")
            preflight["policy_reset_initial_state"] = {
                "q": low["q"].tolist(), "torso_pose": ph["body_pose"][1].tolist(),
                "physics_wall": ph["wall"], "state_wall": low["wall"]}
            (args.output / "preflight.json").write_text(json.dumps(preflight, indent=2))
        rows = {key: [] for key in ("wall", "t", "obs", "action", "target", "q", "dq", "quat", "gyro",
                                   "state_age", "physics_wall", "physics_sim", "body_pose", "foot_force", "inference_ms", "imu_error", "command_xyz", "command_keys")}
        history = ObservationHistory(); previous_action = np.zeros(15, dtype=np.float32)
        start = time.monotonic(); deadline = start; stop_reason = "completed"
        while time.monotonic()-start < args.duration:
            try:
                state, low = snapshot(); ph = physics.latest()
            except RuntimeError as exc:
                stop_reason = str(exc); break
            now = time.monotonic(); t = now-start
            if state[2] != sdk.RobotControlState.ROBOT_STATE_LOW:
                stop_reason = f"vendor_state_changed:{state[2]}"; break
            if now-ph["wall"] > .1:
                stop_reason = "stale_physics"; break
            speed = args.speed if 5 <= t < 20 else 0.
            velocity, label = (speed, 0., 0.), 'forward' if speed else 'STOP'
            if keys:
                velocity, label = sequence_command(t, keys, args.command_speeds)
            elif args.command:
                label = args.command if 5 <= t < 20 else 'STOP'
                velocity = command_for_keys(label, args.command_speeds)
            frame = np.concatenate((low["gyro"], gravity_in_body(low["quat"]), [*velocity,.94,0,0,0],
                                    low["q"][POLICY_SDK_INDICES]-q_default[POLICY_SDK_INDICES],
                                    low["dq"][POLICY_SDK_INDICES], previous_action))
            obs = history.push(frame)
            infer_start = time.monotonic()
            action = session.run(None,{session.get_inputs()[0].name:obs[None]})[0][0]
            infer_ms = (time.monotonic()-infer_start)*1000
            if not np.isfinite(action).all():
                stop_reason = "nonfinite_action"; break
            target = q_default.copy()
            target[POLICY_SDK_INDICES] += .25*action
            # Only upper hold joints blend; policy action offsets remain fixed at Isaac defaults.
            for slot in set(range(31))-set(POLICY_SDK_INDICES):
                target[slot] = hold[slot]+min(1.,t/2)*(q_default[slot]-hold[slot])
            try:
                publish(target)
            except RuntimeError as exc:
                stop_reason = str(exc); break
            values = (now,t,obs,action,target,low["q"],low["dq"],low["quat"],low["gyro"],now-low["wall"],
                      ph["wall"],ph["sim"],ph["body_pose"],ph["foot_force"],infer_ms,
                      [2*np.arccos(np.clip(abs(np.dot(low["quat"],ph["body_pose"][1,3:])),0,1)),
                       np.linalg.norm(low["gyro"]-ph["torso_velocity"][:3])], velocity, label)
            for key, value in zip(rows, values): rows[key].append(value)
            previous_action = action.copy()
            if ph["body_pose"][0,2] < .65 or gravity_in_body(low["quat"])[2] > -.7:
                stop_reason = "fall"; break
            deadline += .02
            time.sleep(max(0.,deadline-time.monotonic()))
        # Stop the simulated plant promptly. No output continues after this evaluation.
        call("pause", client.SendMujocoSimCmd, sdk.MujocoSimCommandType.MUJOCO_SIM_PAUSE)
        arrays = {k:np.asarray(v) for k,v in rows.items()}
        np.savez_compressed(args.output/"rollout.npz", **arrays)
        if len(arrays["t"]) < 2:
            (args.output/"summary.json").write_text(json.dumps({"stop_reason":stop_reason,"samples":len(arrays["t"]),
                                                               "evaluation_valid":False},indent=2))
            return
        intervals = np.diff(arrays["wall"])
        result = {"stop_reason":stop_reason,"requested_duration_s":args.duration,"speed_m_s":args.speed,
                  "command_keys":args.command,"sequence":keys,"command_speeds":args.command_speeds,
                  "startup":args.startup,"deployment_contract_compliant":args.startup == "contract",
                  "observed_duration_s":float(arrays["t"][-1]),"samples":len(arrays["t"]),
                  "onnx_sha256":spec["onnx_sha256"],"policy_hz":float(1/intervals.mean()),
                  "policy_interval_p99_ms":float(np.percentile(intervals,99)*1000),
                  "max_state_age_ms":float(arrays["state_age"].max()*1000),
                  "inference_p99_ms":float(np.percentile(arrays["inference_ms"],99)),
                  "imu_error_p99_rad_rad_s":np.percentile(arrays["imu_error"],99,axis=0).tolist(),
                  "start_wall":start,"end_wall":time.monotonic(),"services":services}
        (args.output/"summary.json").write_text(json.dumps(result,indent=2))
        print(json.dumps(result,indent=2),flush=True)
    finally:
        # SIM was checked before every service; leave our isolated plant paused even on errors.
        try:
            snapshot(require_low=False)
            client.SendMujocoSimCmd(sdk.MujocoSimCommandType.MUJOCO_SIM_PAUSE, 5000)
        except Exception:
            pass
        low_sub.stop(); state_sub.stop(); publisher.stop()
        del low_sub, state_sub, publisher, client
        import gc
        gc.collect()
        channel.Release()


if __name__ == "__main__":
    main()
