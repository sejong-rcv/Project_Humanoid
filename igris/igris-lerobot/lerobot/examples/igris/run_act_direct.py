"""ACT -> temporal ensemble -> joint-space C3 interpolation -> 100 Hz LowCmd.

YAML defaults are overridden by CLI flags. Paths are relative to the working directory.
Default output is shadow (no writer); sample input can never actuate a robot.
"""

import argparse
import copy
import hashlib
import json
import multiprocessing as mp
import queue
import signal
import sys
import time
from contextlib import closing
from pathlib import Path

import numpy as np
import yaml

from lerobot.robots.igris_c.act_direct import (
    ELBOW_LOWER_BACKOFF_RAD,
    MAX_LATENESS,
    PARALLEL,
    PERIOD,
    InterpolatedTarget,
    inference_worker,
    next_deadline,
    receive_latest,
    require_deadline,
    selected_axes,
    write_feedback,
)
from lerobot.robots.igris_c.act_policy import PolicyContract
from lerobot.robots.igris_c.act_correction_log import build_correction_snapshot
from lerobot.robots.igris_c.act_sender_diagnostics import AsyncCommandLog, SenderTiming
from lerobot.robots.igris_c.direct_dds import DirectDDS, lowcmd, message_types, vector
from lerobot.robots.igris_c.episode_replay import EpisodeReplay
from lerobot.robots.igris_c.igris_c import joint_names

IGRIS = Path(__file__).resolve().parents[4]


def arguments(argv=None, *, defaults=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "--config_path", type=Path)
    parser.add_argument("--checkpoint")
    parser.add_argument("--dataset-info", help="matching training dataset meta/info.json")
    parser.add_argument("--input-mode", choices=("sample", "live", "episode"), default="sample")
    parser.add_argument("--output-mode", choices=("shadow", "dds"), default="shadow")
    parser.add_argument("--sample", help="decoded observation NPZ, offline only")
    parser.add_argument(
        "--episode-file", help="numeric episode JSON: episode, rows with action/state/timestamp"
    )
    parser.add_argument("--sensors", help="optional cameras/tactile/ros2_bundle YAML override")
    parser.add_argument("--joints", choices=("model", "arms", "waist"), default="model")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--inference-server", help="resident ACT Unix socket; omit for per-run model loading")
    parser.add_argument("--temporal-ensemble-coeff", type=float, help="default: saved checkpoint coefficient")
    parser.add_argument("--seconds", type=float, default=5)
    parser.add_argument("--pregrasp-pose", help="14-arm or 17-axis Init Pose JSON; enables p/Space controls")
    parser.add_argument("--init-pose-on-start", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--web-port", type=int, help="web controls; wait for Start before connecting sensors")
    parser.add_argument("--web-host", choices=("127.0.0.1", "0.0.0.0"), default="127.0.0.1")
    parser.add_argument("--display-data", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--record-dataset", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--head-cam-attention", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--tactile-attention", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--dataset-repo-id", default="rcv/rollout_igris_act")
    parser.add_argument("--dataset-root", help="new local dataset directory; default: output-dir/dataset")
    parser.add_argument("--dataset-task", default="box palletizing")
    parser.add_argument("--start-tolerance", type=float, default=0.1)
    parser.add_argument("--max-action-step", type=float, default=0.05)
    parser.add_argument(
        "--waist-yaw-step-gate",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="apply max-action-step to waist yaw; other motion guards are unchanged",
    )
    parser.add_argument(
        "--interpolation-delay", type=float, default=0.35, help="source-time endpoint offset, seconds"
    )
    parser.add_argument(
        "--endpoint-velocity",
        choices=("difference", "zero"),
        default="difference",
        help="endpoint velocity from successive targets, or rest at each endpoint",
    )
    parser.add_argument("--max-velocity", type=float, default=0.5)
    parser.add_argument("--velocity-limit-gate", action=argparse.BooleanOptionalAction, default=True,
                        help="enforce velocity bound on ACT connection curves; initial-pose approach remains bounded")
    parser.add_argument("--max-acceleration", type=float, default=3.0)
    parser.add_argument("--acceleration-limit-gate", action=argparse.BooleanOptionalAction, default=True,
                        help="enforce acceleration bound on ACT connection curves")
    parser.add_argument("--max-jerk", type=float, default=100.0)
    parser.add_argument("--jerk-limit-gate", action=argparse.BooleanOptionalAction, default=True,
                        help="enforce jerk bound on ACT connection curves")
    parser.add_argument("--max-tracking-error", type=float, default=0.15)
    parser.add_argument("--tracking-error-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sender-gap-gate", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--boundary-policy", choices=("reject", "project"), default="reject")
    parser.add_argument(
        "--max-projection-correction-rad", type=float, default=0.01,
        help="per-axis correction warning threshold, not a stop limit; lower-bound elbows add 0.02 rad backoff",
    )
    parser.add_argument(
        "--policy-stale-behavior",
        choices=("stop", "hold"),
        default="stop",
        help="on expired policy input, stop or repeat the last command until fresh inference returns",
    )
    parser.add_argument("--namespace", default="igris_c_IG17")
    parser.add_argument("--domain", type=int, default=0)
    parser.add_argument("--cyclonedds-xml")
    parser.add_argument("--status-url", default="ws://192.168.50.247:18765")
    parser.add_argument("--controller-params", default=str(IGRIS / "configs/controller/params.yaml"))
    parser.add_argument("--stop-file", default="/tmp/igris-act-direct.stop")
    parser.add_argument("--pjs-provenance-confirmed", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", help="new directory; never overwrite an experiment")
    parser.set_defaults(cameras={}, tactile={}, ros2_bundle=None, gains={})
    if defaults is not None:
        allowed = {a.dest for a in parser._actions} | {"cameras", "tactile", "ros2_bundle", "gains"}
        if not isinstance(defaults, dict) or set(defaults) - allowed:
            parser.error("unknown default config keys")
        parser.set_defaults(**defaults)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        data = yaml.safe_load(preliminary.config.read_text())
        allowed = {a.dest for a in parser._actions} | {"cameras", "tactile", "ros2_bundle", "gains"}
        if not isinstance(data, dict) or set(data) - allowed:
            parser.error("unknown YAML keys; use the same underscore names as CLI options")
        parser.set_defaults(**data)
    cfg = vars(parser.parse_args(argv))
    for key, choices in (
        ("input_mode", ("sample", "live", "episode")),
        ("output_mode", ("shadow", "dds")),
        ("joints", ("model", "arms", "waist")),
        ("endpoint_velocity", ("difference", "zero")),
        ("boundary_policy", ("reject", "project")),
        ("policy_stale_behavior", ("stop", "hold")),
    ):
        if cfg[key] not in choices:
            parser.error(f"invalid {key}")
    for key in (
        "seconds",
        "start_tolerance",
        "max_action_step",
        "max_projection_correction_rad",
        "max_tracking_error",
        "interpolation_delay",
        "max_velocity",
        "max_acceleration",
        "max_jerk",
    ):
        if (
            isinstance(cfg[key], bool)
            or not isinstance(cfg[key], int | float)
            or not np.isfinite(cfg[key])
            or cfg[key] <= 0
        ):
            parser.error(f"{key} must be positive and finite")
    if type(cfg["domain"]) is not int or not 0 <= cfg["domain"] <= 232:
        parser.error("domain must be an integer in 0..232")
    for key in (
        "init_pose_on_start",
        "pjs_provenance_confirmed",
        "tracking_error_gate",
        "velocity_limit_gate",
        "acceleration_limit_gate",
        "jerk_limit_gate",
        "sender_gap_gate",
        "waist_yaw_step_gate",
        "display_data",
        "record_dataset",
        "head_cam_attention",
        "tactile_attention",
    ):
        if type(cfg[key]) is not bool:
            parser.error(f"{key} must be a YAML boolean")
    coefficient = cfg["temporal_ensemble_coeff"]
    if cfg["inference_server"] is not None and (
        not isinstance(cfg["inference_server"], str) or not Path(cfg["inference_server"]).is_absolute()
    ):
        parser.error("inference-server must be an absolute Unix socket path or YAML null")
    if coefficient is not None and (
        type(coefficient) not in (int, float) or not np.isfinite(coefficient) or coefficient < 0
    ):
        parser.error("temporal-ensemble-coeff must be finite and nonnegative")
    if not cfg["checkpoint"] or not cfg["dataset_info"] or not cfg["output_dir"]:
        parser.error("checkpoint, dataset-info and output-dir are required")
    if cfg["input_mode"] == "sample" and (cfg["output_mode"] != "shadow" or not cfg["sample"]):
        parser.error(
            "sample input requires --sample and shadow output; static observation-to-hardware is forbidden"
        )
    if cfg["input_mode"] == "episode" and not cfg["episode_file"]:
        parser.error("episode input requires --episode-file")
    if cfg["pregrasp_pose"] is not None and (
        not isinstance(cfg["pregrasp_pose"], str) or not cfg["pregrasp_pose"].strip()
    ):
        parser.error("pregrasp-pose requires a pose path")
    if cfg["input_mode"] == "episode":
        cfg["pregrasp_pose"] = None  # Preparatory replay shares the inference YAML but has no ACT worker.
        cfg["init_pose_on_start"] = False
        cfg["head_cam_attention"] = False
        cfg["tactile_attention"] = False
    if cfg["init_pose_on_start"] and not cfg["pregrasp_pose"]:
        parser.error("init-pose-on-start requires pregrasp-pose")
    if cfg["web_host"] not in ("127.0.0.1", "0.0.0.0"):
        parser.error("web-host must be 127.0.0.1 or 0.0.0.0")
    if cfg["web_port"] is not None:
        if type(cfg["web_port"]) is not int or not 1 <= cfg["web_port"] <= 65535:
            parser.error("web-port must be an integer in 1..65535")
        if not cfg["pregrasp_pose"] or not cfg["inference_server"] or cfg["input_mode"] == "episode":
            parser.error("web controls require pregrasp-pose, inference-server and sample/live input")
    if (cfg["head_cam_attention"] or cfg["tactile_attention"]) and not (
        cfg["display_data"] or cfg["record_dataset"]
    ):
        parser.error("image attention requires display-data or record-dataset")
    if cfg["input_mode"] == "episode" and (cfg["record_dataset"] or cfg["display_data"]):
        parser.error("recording/display requires live or sample observations; episode JSON has no images")
    if not isinstance(cfg["dataset_task"], str) or not cfg["dataset_task"].strip():
        parser.error("dataset-task must be nonempty text")
    if not isinstance(cfg["dataset_repo_id"], str) or len(cfg["dataset_repo_id"].split("/")) != 2:
        parser.error("dataset-repo-id must be owner/name (local only; no upload)")
    if cfg["dataset_root"] is not None and (
        not isinstance(cfg["dataset_root"], str) or not cfg["dataset_root"].strip()
    ):
        parser.error("dataset-root must be a path or null")
    if (cfg["input_mode"] == "live" or cfg["output_mode"] == "dds") and (
        not cfg["cyclonedds_xml"] or not cfg["pjs_provenance_confirmed"]
    ):
        parser.error("robot connection requires cyclonedds-xml and confirmed absolute PJS actions")
    if not cfg["namespace"] or "/" in cfg["namespace"]:
        parser.error("namespace must be a single nonempty topic prefix")
    for key in ("cameras", "tactile", "gains"):
        if not isinstance(cfg[key], dict):
            parser.error(f"{key} must be a mapping")
    if cfg["ros2_bundle"] is not None and not isinstance(cfg["ros2_bundle"], dict):
        parser.error("ros2_bundle must be a mapping or null")
    return cfg


def load_contract(cfg):
    checkpoint = Path(cfg["checkpoint"])
    policy_config = json.loads((checkpoint / "config.json").read_text())
    coefficient = cfg["temporal_ensemble_coeff"]
    if coefficient is None:
        coefficient = policy_config.get("temporal_ensemble_coeff")
    if policy_config.get("type") in ("pi05", "groot"):
        if coefficient is not None or cfg.get("head_cam_attention") or cfg.get("tactile_attention"):
            raise ValueError("ACT ensemble/attention options do not apply to VLA policies")
        if not isinstance(cfg.get("dataset_task"), str) or not cfg["dataset_task"].strip():
            raise ValueError("VLA requires the training task text in dataset_task")
    elif cfg["input_mode"] != "episode" and (
        type(coefficient) not in (int, float) or not np.isfinite(coefficient) or coefficient < 0
    ):
        raise ValueError(
            "temporal ensemble required: set --temporal-ensemble-coeff or use a configured checkpoint"
        )
    cfg["temporal_ensemble_coeff"] = coefficient
    contract = PolicyContract(
        policy_config,
        json.loads(Path(cfg["dataset_info"]).read_text()),
    )
    from lerobot.robots.igris_c.act_attention import attention_image_names

    attention_image_names(
        contract.images,
        head_cam_attention=cfg.get("head_cam_attention", False),
        tactile_attention=cfg.get("tactile_attention", False),
    )
    axes = selected_axes(contract, cfg["joints"])
    params = yaml.safe_load(Path(cfg["controller_params"]).read_text())["igris_c_param_server"][
        "ros__parameters"
    ]
    limits = (vector(params["position_min"], "limits lower"), vector(params["position_max"], "limits upper"))
    if np.any(limits[0] >= limits[1]):
        raise ValueError("invalid joint limits")
    return contract, axes, params, limits


def initial_command(state, cfg, axes):
    command = state["web"]["command"]
    q = vector(command["position"], "controller position").copy()
    # Parallel PJS groups use measured joint space; serial/neck keep controller targets.
    q[list(PARALLEL)] = np.asarray(state["joint_q"])[list(PARALLEL)]
    q[list(axes)] = np.asarray(state["joint_q"])[list(axes)]
    kp, kd = (vector(command[k], k, True).copy() for k in ("kp", "kd"))
    names = joint_names()
    for name, gains in cfg["gains"].items():
        if name not in names or names.index(name) not in axes or set(gains) != {"kp", "kd"}:
            raise ValueError("gain overrides must name selected joints and contain kp/kd")
        kp[names.index(name)], kd[names.index(name)] = gains["kp"], gains["kd"]
    return q, vector(kp, "kp", True), vector(kd, "kd", True)


def target_factory_for_config(cfg):
    return InterpolatedTarget


def run(cfg, result, output, web=None):
    contract, axes, params, limits = load_contract(cfg)
    episode = EpisodeReplay(cfg["episode_file"], contract) if cfg["input_mode"] == "episode" else None
    result.update(
        owned_axes=list(axes),
        dataset_fps=contract.fps,
        command_hz=100,
        inference_server=cfg.get("inference_server"),
        image_shapes=contract.images,
        collision_checked=False,
        interpolation="core_C3_septic",
        endpoint_velocity=cfg["endpoint_velocity"],
        temporal_ensemble_coeff=None if episode else cfg["temporal_ensemble_coeff"],
        tracking_error_gate=cfg["tracking_error_gate"],
        velocity_limit_gate=cfg.get("velocity_limit_gate", True),
        acceleration_limit_gate=cfg.get("acceleration_limit_gate", True),
        jerk_limit_gate=cfg.get("jerk_limit_gate", True),
        sender_gap_gate=cfg["sender_gap_gate"],
        boundary_policy=cfg["boundary_policy"],
        projection_mode="axis_group_minimum" if cfg["boundary_policy"] == "project" else "reject",
        projection_correction_behavior="warn_and_project" if cfg["boundary_policy"] == "project" else "reject",
        max_projection_correction_rad=cfg["max_projection_correction_rad"],
        elbow_lower_backoff_rad=ELBOW_LOWER_BACKOFF_RAD,
        max_elbow_lower_projection_correction_rad=cfg["max_projection_correction_rad"] + ELBOW_LOWER_BACKOFF_RAD,
        max_tracking_error=cfg["max_tracking_error"],
        max_velocity=cfg["max_velocity"],
        peak_tracking_error_rad=0.0,
        tracking_error_exceeded_commands=0,
        late_commands=0,
        projected_commands=0,
        correction_warning_commands=0,
        policy_stale_behavior=cfg["policy_stale_behavior"],
        policy_hold_commands=0,
        policy_hold_events=0,
        stale_policy_results_dropped=0,
        replan_rejections=0,
        last_replan_error=None,
    )
    if episode:
        result.update(
            episode=episode.episode,
            episode_frames=len(episode.timestamps),
            episode_duration_s=float(episode.timestamps[-1]),
            episode_sha256=hashlib.sha256(Path(cfg["episode_file"]).read_bytes()).hexdigest(),
            feedback_source="robot" if cfg["output_mode"] == "dds" else "ideal_command_following",
        )
    else:
        with (Path(cfg["checkpoint"]) / "model.safetensors").open("rb") as weights:
            result["model_sha256"] = hashlib.file_digest(weights, "sha256").hexdigest()
    if web:
        from lerobot.robots.igris_c.act_server import RemoteActInference

        # Verify resident identity without keeping a session or opening robot transport.
        with closing(RemoteActInference(cfg)) as inference:
            result["server_pid"] = inference.server_pid
        web.update("starting" if web.started.is_set() else "idle", server_pid=result["server_pid"])
        while not web.started.wait(0.05):
            if web.stopped.is_set() or Path(cfg["stop_file"]).exists():
                raise KeyboardInterrupt("operator stop before start")
    ctx = mp.get_context("spawn")
    shared = ctx.Array("d", 63)  # 31 positions, receive timestamp, 31 joint torque estimates.
    stop = ctx.Event()
    starting_at_pose = cfg.get("init_pose_on_start", False)
    generation = ctx.Value("i", int(starting_at_pose)) if cfg.get("pregrasp_pose") else None
    rx, tx = ctx.Pipe(duplex=False)
    worker = None
    target = None
    retired_targets = []
    active_target_type = InterpolatedTarget
    active_base_target = None
    switch_reset_type = None
    active_policy_id = result.get("policy_id")
    last_sent = None
    last_web_policy_key = None
    inflight_switch = None
    switch_enabled = (web is not None and callable(getattr(web, "complete_policy_switch", None))
                      and isinstance(getattr(web, "policy_configs", None), dict))
    policy_switches = ctx.Queue() if switch_enabled else None
    switch_events = result.setdefault("policy_switches", [])
    dds = None
    recorder = None
    reset = None
    listener = None
    preview = None
    keys = queue.SimpleQueue()
    if web:
        web.keys = keys
    samples, durations = [], []
    command_log = None
    sender_timing = SenderTiming()
    types = message_types()
    stop_path = Path(cfg["stop_file"])

    def check_stop():
        if web and web.stopped.is_set():
            raise KeyboardInterrupt("operator web stop")
        if stop_path.exists():
            raise RuntimeError(f"operator stop file: {stop_path}")

    def status():
        check_stop()
        if command_log is not None:
            command_log.check()
        if recorder:
            recorder.check()
        state = dds.snapshot() if dds else offline_state
        write_feedback(
            shared, state["joint_q"], state["low_at"], state.get("joint_tau_est", [float("nan")] * 31)
        )
        return state

    def prepare_policy_switch(policy_id):
        from lerobot.robots.igris_c.act_live_switch import prepare_switch

        if (not switch_enabled or reset is None or reset.phase not in ("paused", "waiting")
                or web.stopped.is_set() or last_sent is None):
            raise RuntimeError("model switch requires an active stationary command hold")
        source_reset = reset
        reference, held_kp, held_kd = (value.copy() for value in last_sent)
        candidate = copy.deepcopy(web.policy_configs[policy_id])
        candidate["output_dir"] = cfg["output_dir"]
        prepared = prepare_switch(policy_id, cfg, candidate, contract, axes, limits,
                                  reference, held_kp, held_kd, switch_reset_type, load_contract,
                                  target_factory_for_config)
        if (reset is not source_reset or reset.phase not in ("paused", "waiting")
                or web.stopped.is_set() or web.shutdown_requested.is_set()):
            raise RuntimeError("control session ended while preparing model switch")
        prepared.source_reset = source_reset
        keys.put(("switch_policy", prepared))

    def switched(message):
        nonlocal inflight_switch, cfg, contract, target, reset, active_base_target, active_policy_id
        if inflight_switch is None or message[1] != inflight_switch.policy_id:
            return
        prepared = inflight_switch
        inflight_switch = None
        error = message[2] if message[0] == "switch_error" else None
        if not web.complete_policy_switch(prepared.policy_id, error=error):
            return
        if error:
            switch_events.append({"event": "switch_failed", "policy_id": prepared.policy_id,
                                  "at": time.monotonic(), "error": error})
            return
        retired_targets.append(target)
        previous = active_policy_id
        cfg, contract = prepared.config, prepared.contract
        target, reset = prepared.target, prepared.reset
        active_base_target = prepared.base_target
        active_policy_id = prepared.policy_id
        reset.entered_at = time.monotonic()
        result["final_policy_id"] = active_policy_id
        switch_events.append({"event": "switched_while_holding", "from": previous,
                              "to": active_policy_id, "at": reset.entered_at,
                              "reference_q": reset.q.tolist(), "writer_frame": frame,
                              "generation": generation.value, "pregrasp_events": reset.events})

    def update_source(state):
        if episode:
            episode.update(target, time.monotonic(), state["joint_q"])
        else:
            accepted_generation = None
            if reset:
                accepted_generation = generation.value if reset.phase in ("policy", "resuming") else -1
            receive_latest(
                rx,
                worker,
                target,
                state["joint_q"],
                durations,
                generation=accepted_generation,
                **({"on_control": switched} if switch_enabled else {}),
            )

    try:
        check_stop()
        if cfg.get("record_dataset") or cfg.get("display_data"):
            from lerobot.robots.igris_c.act_recording import RolloutRecorder

            recorder = RolloutRecorder(ctx, cfg, contract, output)
            recorder.wait_ready()
        if cfg["input_mode"] == "live" or cfg["output_mode"] == "dds":
            dds = DirectDDS(cfg)
            dds.connect()
            until = time.monotonic() + 10
            while True:
                check_stop()
                try:
                    state = status()
                    break
                except TimeoutError:
                    if time.monotonic() >= until:
                        raise
                    time.sleep(0.02)
            quiet_until = time.monotonic() + 3
            while time.monotonic() < quiet_until:
                status()
                time.sleep(0.02)
        else:
            if episode:
                q = episode.initial.copy()
            else:
                with np.load(cfg["sample"], allow_pickle=False) as archive:
                    q = np.zeros(31)
                    q[list(contract.state_indices)] = archive["observation.state"]
            offline_state = {
                "joint_q": q,
                "low_at": time.monotonic(),
                "web": {
                    "command": {"position": q, "kp": params["kp_stiff_real"], "kd": params["kd_stiff_real"]}
                },
            }
            state = status()
        initial, kp, kd = initial_command(state, cfg, axes)
        target = InterpolatedTarget(initial, contract, axes, limits, cfg)
        if cfg.get("pregrasp_pose"):
            from lerobot.robots.igris_c.act_pregrasp import PreGraspReset

            reset = PreGraspReset(target, cfg["pregrasp_pose"], kp, kd, execute=cfg["output_mode"] == "dds")
            result["pregrasp"] = {
                "pose_file": cfg["pregrasp_pose"],
                "pose_sha256": reset.pose_sha256,
                "events": reset.events,
                "arrival_feedback": "robot" if reset.execute else "command_preview",
            }
        frame = dds.frame if dds else "act-direct-offline"
        lowcmd(types, initial, kp, kd, 0, frame).serialize()  # Warm IDL before timing/arming.
        result.update(kp=kp.tolist(), kd=kd.tolist())
        if not episode:
            if web and getattr(web, "preview_enabled", False):
                preview = web.start_preview(ctx, contract.images, checkpoint=cfg["checkpoint"])
            worker = ctx.Process(
                target=inference_worker,
                args=(
                    cfg,
                    shared,
                    tx,
                    stop,
                    recorder.frames if recorder else None,
                    recorder.command if recorder else None,
                    generation,
                ),
                kwargs={"preview": preview, "diagnostics_path": str(output / "inference_diagnostics.jsonl"),
                        **({"policy_switches": policy_switches} if switch_enabled else {})},
                name="act-inference",
            )
            worker.start()
            tx.close()
        timeout = time.monotonic() + 120
        while starting_at_pose:
            status()
            if rx.poll():
                message = rx.recv()
                if message[0] == "error":
                    raise RuntimeError(message[1])
                if message[0] == "ready":
                    break
            if not worker.is_alive():
                raise RuntimeError(f"inference worker exited before Init Pose: {worker.exitcode}")
            if time.monotonic() > timeout:
                raise TimeoutError("sensors startup before Init Pose timed out")
            time.sleep(0.005)
        while not starting_at_pose and target.seq < 0:
            state = status()
            update_source(state)
            if time.monotonic() > timeout:
                raise TimeoutError("ACT/sensors startup timed out")
            time.sleep(0.005)
        state = status()
        if not starting_at_pose:
            target.check_start(target.requested_goal, state["joint_q"])
        initial, kp, kd = initial_command(state, cfg, axes)
        target.rebase_before_arm(initial)
        if starting_at_pose:
            target._positions(initial)
        else:
            target.sample(time.monotonic(), state["joint_q"])
        result.update(kp=kp.tolist(), kd=kd.tolist())
        if reset:
            # Startup may have refreshed controller gains and held coordinates.
            reset = PreGraspReset(target, cfg["pregrasp_pose"], kp, kd, execute=cfg["output_mode"] == "dds")
            result["pregrasp"]["events"] = reset.events
            result["pregrasp"]["pose_sha256"] = reset.pose_sha256
            if sys.stdin.isatty():
                from lerobot.utils.keyboard_input import TerminalKeyListener

                listener = TerminalKeyListener(lambda key: keys.put((key.lower(), time.monotonic())))
                listener.start()
                print("Terminal controls: p=pre-grasp, Space=resume after arrival, q/Esc=stop.", flush=True)
            else:
                print("No terminal input: pre-grasp hotkeys unavailable.", flush=True)
        if dds:
            dds.arm(cfg["output_mode"] == "dds")
        if starting_at_pose:
            reset.transition("ready_gains", time.monotonic())
        if web:
            web.update(reset.phase)
        if switch_enabled:
            switch_reset_type = type(reset)
            web.prepare_policy_switch = prepare_policy_switch
        command_log = AsyncCommandLog(output / "commands.jsonl")
        origin = time.monotonic()
        end = origin + cfg["seconds"]
        if episode:
            end = min(end, episode.origin + episode.timestamps[-1] + 2 * cfg["interpolation_delay"])
        tick = 1
        deadline = origin + PERIOD
        while deadline <= end or (reset and reset.phase != "policy"):
            sender_timing.begin(deadline, tick, reset.phase if reset else "policy")
            time.sleep(max(0, deadline - time.monotonic()))
            sender_timing.check("wake", require_deadline, gate=cfg["sender_gap_gate"])
            state = status()
            sender_timing.mark("state_read")
            while not keys.empty():
                key, pressed_at = keys.get_nowait()
                if key == "switch_policy":
                    prepared = pressed_at
                    if (inflight_switch is not None or reset is not prepared.source_reset
                            or reset.phase not in ("paused", "waiting")
                            or not generation.value % 2
                            or not np.array_equal(reset.q, prepared.reference)
                            or not np.array_equal(kp, prepared.kp)
                            or not np.array_equal(kd, prepared.kd)):
                        web.complete_policy_switch(prepared.policy_id, error="held command changed during preparation")
                    else:
                        inflight_switch = prepared
                        policy_switches.put((prepared.policy_id, prepared.config))
                    continue
                if key in ("q", "esc"):
                    raise KeyboardInterrupt("operator key")
                if reset.key(key, pressed_at, time.monotonic()):
                    generation.value += 1  # Odd epochs pause and invalidate in-flight predictions.
                    if recorder:
                        write_feedback(recorder.command, np.zeros(31), 0)
            sender_timing.mark("operator_keys")
            update_source(state)
            sender_timing.mark("policy_receive")
            if reset and reset.phase == "resuming" and target.seq >= 0:
                if reset.execute:
                    target.check_start(reset.q, state["joint_q"])
                target.check_start(target.requested_goal, state["joint_q"])
                reset.transition("policy", time.monotonic())
                end = time.monotonic() + cfg["seconds"]
            if reset and reset.phase != "policy":
                q, kp, kd = reset.sample(time.monotonic(), state["joint_q"])
                if starting_at_pose and reset.phase == "waiting":
                    # Only the initial approach auto-resumes; later pauses still wait for a click.
                    now = time.monotonic()
                    reset.key("space", now, now)
                    starting_at_pose = False
                if reset.phase == "resuming" and generation.value % 2:
                    target_type = active_target_type
                    if active_base_target is not None:
                        from lerobot.robots.igris_c.act_handoff import handoff_target_class
                        target_type = handoff_target_class(active_base_target, q)
                    next_target = target_type(q, contract, axes, limits, cfg)
                    if reset.execute:
                        next_target.check_start(q, state["joint_q"])
                    retired_targets.append(target)
                    target = next_target
                    reset.target = target
                    generation.value += 1  # Worker resets ensemble before producing this epoch.
            else:
                q = target.sample(time.monotonic(), state["joint_q"])
            sender_timing.mark("trajectory")
            message = lowcmd(types, q, kp, kd, tick, frame)
            if cfg["output_mode"] == "shadow":
                message.serialize()
            sender_timing.mark("message_build")
            # Recheck all IO-dependent gates at the final write boundary.
            state = status()
            sender_timing.mark("final_state_read")
            if reset and reset.phase != "policy":
                target.check_tracking(state["joint_q"], q)
            else:
                target.check(time.monotonic(), state["joint_q"], q)
            command_log.check()
            lateness = sender_timing.check("final_validation", require_deadline, gate=cfg["sender_gap_gate"])
            if dds and dds.writer:
                result["dds_write_attempts"] += 1
                dds.writer.write(message)
                result["dds_writes"] += 1
            last_sent = (q.copy(), kp.copy(), kd.copy())
            sender_timing.mark("dds_write")
            now = time.monotonic()
            if recorder:
                write_feedback(recorder.command, q, now if not reset or reset.phase == "policy" else 0)
            samples.append(now)
            web_policy_key = (active_policy_id, generation.value if generation else 0, target.seq) if web else None
            if web and (tick % 5 == 0 or web.state["phase"] != reset.phase
                        or web_policy_key != last_web_policy_key):
                web.update(
                    reset.phase,
                    correction=build_correction_snapshot(
                        target, q, at=now, policy_id=active_policy_id, generation=web_policy_key[1],
                    ) if reset.phase == "policy" else None,
                    command_count=len(samples),
                    policy_seq=target.seq,
                    sender_diagnostics=target.diagnostics(),
                    dds_writes=result["dds_writes"],
                    hardware_executed=result["dds_write_attempts"] > 0,
                )
                last_web_policy_key = web_policy_key
            sender_timing.mark("web_update")
            tracking_exceeded = target.tracking_error_rad > cfg["max_tracking_error"]
            result["peak_tracking_error_rad"] = max(
                result["peak_tracking_error_rad"], target.tracking_error_rad
            )
            result["tracking_error_exceeded_commands"] += int(tracking_exceeded)
            result["late_commands"] += int(lateness > MAX_LATENESS)
            result["projected_commands"] += int(target.target_projected)
            result["correction_warning_commands"] += int(bool(target.correction_warnings))
            result["policy_hold_commands"] += int(target.holding)
            command_log.write(
                {
                    "at": now,
                    "deadline": deadline,
                    "deadline_lateness_s": lateness,
                    "policy_seq": target.seq,
                    "control_phase": reset.phase if reset else "policy",
                    "policy_id": active_policy_id,
                    "policy_generation": generation.value if generation else 0,
                    "policy_age": now - target.observed if target.seq >= 0 else None,
                    "policy_holding": target.holding,
                    "interpolation_duration": target.last_duration,
                    "policy_target": target.goal.tolist(),
                    "requested_policy_target": target.requested_goal.tolist(),
                    "target_projection_fraction": None,
                    "projection_mode": target.diagnostics()["projection_mode"],
                    "target_projected": target.target_projected,
                    "correction_axes": list(target.correction_axes),
                    "max_correction_rad": target.max_correction_rad,
                    "correction_warnings": [dict(warning) for warning in target.correction_warnings],
                    "trajectory_target": target.planned_endpoint[0].tolist()
                    if target.planned_endpoint is not None
                    else q.tolist(),
                    "replan_rejections": target.replan_rejections,
                    "trajectory_applied_seq": target.applied_seq,
                    "trajectory_applied_at": target.applied_at,
                    "replan_status": target.replan_status,
                    "q": q.tolist(),
                    "kp": kp.tolist(),
                    "kd": kd.tolist(),
                    "measured_q": list(state["joint_q"]),
                    "tracking_error_rad": target.tracking_error_rad,
                    "tracking_error_axis": target.tracking_error_axis,
                    "tracking_error_exceeded": tracking_exceeded,
                    "lowstate_age": now - state["low_at"],
                    "dds": cfg["output_mode"] == "dds",
                    "sender_stage_ms": dict(sender_timing.current["stages_ms"]),
                }
            )
            sender_timing.mark("log_enqueue")
            if episode and not dds:
                offline_state["joint_q"] = q.copy()
                offline_state["low_at"] = now
            tick += 1
            deadline = next_deadline(deadline, time.monotonic(), gate=cfg["sender_gap_gate"])
            sender_timing.finish()
    finally:
        failure_in_flight = sys.exc_info()[0] is not None
        if switch_enabled:
            web.prepare_policy_switch = None
        result["sender_timing"] = sender_timing.snapshot()
        if recorder:
            write_feedback(recorder.command, np.zeros(31), 0)
        try:
            if dds:
                dds.close()
        finally:
            if command_log is not None:
                result["command_log"] = command_log.close()
            if listener:
                listener.stop()
            stop.set()
            if worker and worker.pid is not None:
                # Allow the resident client's 10 s timeout and queued video frames to drain on Ctrl+C.
                worker.join(timeout=30 if recorder else 5)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=5)
                    if recorder:
                        # A killed queue producer can leave a partial pickle: do not wait on that queue.
                        recorder.process.kill()
                        recorder.process.join(timeout=5)
            if policy_switches is not None:
                policy_switches.cancel_join_thread()
                policy_switches.close()
            rx.close()
            tx.close()
            if preview is not None:
                web.stop_preview()
            result.update(
                command_count=len(samples),
                hardware_executed=result["dds_write_attempts"] > 0,
                intervals_ms=(np.diff(samples) * 1000).tolist(),
                inference_ms=(np.asarray(durations) * 1000).tolist(),
            )
            if episode:
                result["episode_frames_consumed"] = min(episode.next_index, len(episode.timestamps))
            if target is not None:
                targets = [*retired_targets, target]
                result["policy_hold_events"] = sum(t.hold_events for t in targets)
                result["stale_policy_results_dropped"] = sum(t.stale_results_dropped for t in targets)
                result["replan_rejections"] = sum(t.replan_rejections for t in targets)
                result["last_replan_error"] = next(
                    (t.last_replan_error for t in reversed(targets) if t.last_replan_error), None
                )
            if recorder:
                result["recording"] = recorder.close()
                if result["recording"]["error"]:
                    raise RuntimeError(result["recording"]["error"])
            if not failure_in_flight and command_log is not None:
                command_log.check()


def main(argv=None):
    cfg = arguments(argv)
    output = Path(cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(cfg, default=str, indent=2) + "\n")
    result = {
        "input_mode": cfg["input_mode"],
        "output_mode": cfg["output_mode"],
        "hardware_executed": False,
        "dds_write_attempts": 0,
        "dds_writes": 0,
        "execution_ready": False,
        "error": None,
    }

    def interrupted(*_):
        raise KeyboardInterrupt("operator interrupt")

    signal.signal(signal.SIGTERM, interrupted)
    web = None
    failure = None
    try:
        if cfg.get("web_port"):
            from lerobot.robots.igris_c.act_web import ActWebControl

            web = ActWebControl(cfg, output)
        run(cfg, result, output, web=web)
    except KeyboardInterrupt:
        result["termination_reason"] = "operator_interrupt"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        failure = exc
    finally:
        (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            json.dumps(
                {k: v for k, v in result.items() if k not in {"intervals_ms", "inference_ms", "kp", "kd"}},
                indent=2,
            )
        )
    if web:
        web.update(
            "error" if result["error"] else "finished",
            error=result["error"],
            hardware_executed=result["hardware_executed"],
            dds_writes=result["dds_writes"],
        )
        print(f"Run ended; result remains at {web.url}. Ctrl+C closes the web server.", flush=True)
        try:
            while True:
                time.sleep(0.2)
        except KeyboardInterrupt:
            pass
        finally:
            web.close()
    if failure:
        raise failure
    return result


if __name__ == "__main__":
    main()
