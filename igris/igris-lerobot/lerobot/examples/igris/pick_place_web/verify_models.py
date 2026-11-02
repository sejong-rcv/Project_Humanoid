"""Verify resident ACT models through local Unix IPC without robot or sensor I/O.

This utility never sends /command to the web UI and never starts model servers.
The optional web check only selects already resident models while the UI is idle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request

import numpy as np


MODELS = ("pick_60", "place_60", "pick_200", "place_200")


def digest(path):
    """Hash an actual file without loading the checkpoint into RAM."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def gpu_snapshot():
    """Record driver telemetry; this does not initialize a CUDA context."""
    commands = {
        "gpu": ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
        "processes": ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
    }
    return {name: subprocess.run(command, capture_output=True, text=True, check=True,
                                 timeout=15).stdout.strip() for name, command in commands.items()}


def read_status(base):
    """Read current UI state without causing a run or a transport connection."""
    with urllib.request.urlopen(base + "/status", timeout=10) as response:
        return json.load(response)


def require_idle(status):
    """Refuse to interfere with an active operator session."""
    if status.get("phase") not in ("idle", "finished", "error") or not status.get("can_select"):
        raise RuntimeError("Web UI must be idle and allow model selection")
    if status.get("hardware_executed") or status.get("dds_writes", 0):
        raise RuntimeError("This verification requires a fresh web session with no hardware writes")


def select_without_start(base, model_ids):
    """Exercise web policy selection only, retaining the original selection."""
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
        raise ValueError("Web smoke checks must target the local loopback service")
    original = read_status(base)
    require_idle(original)
    with urllib.request.urlopen(base + "/", timeout=10) as response:
        page = response.read().decode()
    match = re.search(r"const token=['\"]([^'\"]+)['\"]", page)
    if match is None:
        raise ValueError("The same-origin page token was not found")
    token = match.group(1)
    selection_results = []
    restore = original.get("policy_id")
    selected = list(model_ids)
    if restore in model_ids:
        selected.append(restore)
    for model_id in selected:
        require_idle(read_status(base))
        request = urllib.request.Request(
            base + "/policy", data=json.dumps({"policy_id": model_id}).encode(), method="POST",
            headers={"Content-Type": "application/json", "Origin": base, "X-ACT-Token": token},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            status = json.load(response)
        require_idle(status)
        if status.get("policy_id") != model_id or status.get("command_count", 0):
            raise RuntimeError("Selection unexpectedly started a command run")
        selection_results.append({"selected": model_id, "phase": status["phase"],
                                  "dds_writes": status.get("dds_writes", 0),
                                  "hardware_executed": status.get("hardware_executed", False),
                                  "pose_file": status.get("pose_file"), "server_pid": status.get("server_pid")})
    return selection_results


def verify_inputs(bundle, metadata, config):
    """Bind the runtime config and saved first frame to their portable receipts."""
    if not str(config.get("device", "")).startswith("cuda"):
        raise ValueError("This deployed-model check requires CUDA inference")
    checkpoint = (bundle / metadata["checkpoint"]).resolve(strict=True)
    if Path(config["checkpoint"]).resolve(strict=True) != checkpoint:
        raise ValueError("Resident config checkpoint differs from bundle")
    receipt = json.loads((bundle / metadata["source_receipt"]).read_text())
    for name, expected in metadata["checkpoint_files_sha256"].items():
        if digest(checkpoint / name) != expected:
            raise ValueError(f"Checkpoint hash mismatch: {metadata['id']}/{name}")
    original_sample = (bundle / metadata["default_first_frame_npz"]).resolve(strict=True)
    sample = Path(config["sample"]).resolve(strict=True)
    if digest(original_sample) != receipt["sample"]["sha256"]:
        raise ValueError("First frame sample hash mismatch")
    if digest(config["dataset_info"]) != receipt["dataset_info_sha256"]:
        raise ValueError("Dataset feature metadata hash mismatch")
    training = json.loads((checkpoint / "train_config.json").read_text())["dataset"]
    first = (training.get("episodes") or [0])[0]
    if receipt["sample"]["episode"] != first or receipt["sample"]["frame"] != 0:
        raise ValueError("Sample is not the first frame of the first training episode")
    with np.load(original_sample, allow_pickle=False) as archive:
        original = {key: archive[key].copy() for key in archive.files
                    if key == "observation.state" or key.startswith("observation.images.")}
        recorded_action = archive["action"].copy()
    with np.load(sample, allow_pickle=False) as archive:
        if set(archive.files) != set(original):
            raise ValueError("Runtime sample must contain exactly the six observation features")
        observation = {key: archive[key].copy() for key in archive.files}
    for key in original:
        if observation[key].dtype != original[key].dtype or not np.array_equal(observation[key], original[key]):
            raise ValueError(f"Runtime sample changed the original training pixels/state: {key}")
    if sample != original_sample:
        derived_receipt = json.loads(sample.with_name("source_receipt.json").read_text())
        if digest(sample) != derived_receipt["sample"]["sha256"]:
            raise ValueError("Derived runtime sample hash differs from its receipt")
        if (derived_receipt["original_bundle_sample_sha256"] != receipt["sample"]["sha256"]
                or derived_receipt["dataset_info_sha256"] != receipt["dataset_info_sha256"]
                or derived_receipt["checkpoint_sha256"]["train_config.json"] != receipt["checkpoint_sha256"]["train_config.json"]
                or derived_receipt["sample"]["episode"] != first or derived_receipt["sample"]["frame"] != 0):
            raise ValueError("Derived sample provenance differs from the verified first training frame")
    frame = json.loads((bundle / metadata["default_first_frame"]).read_text())
    if not np.array_equal(recorded_action, np.asarray(frame["action17"])):
        raise ValueError("Original recorded action differs from frame metadata")
    if observation["observation.state"].shape != (17,) or recorded_action.shape != (17,):
        raise ValueError("Expected exact 17D state and saved action")
    if not np.array_equal(observation["observation.state"], np.asarray(frame["q_observation17"])):
        raise ValueError("First-frame numeric metadata and inference observation differ")
    for name, chw in metadata["camera_shapes_chw"].items():
        image = observation[name]
        if image.shape != (chw[1], chw[2], chw[0]) or image.dtype != np.uint8:
            raise ValueError(f"Expected exact first-frame RGB HWC uint8: {name}")
    receipt = dict(receipt, runtime_sample=str(sample), runtime_sample_sha256=digest(sample),
                   runtime_pixels_and_state_equal_original=True)
    return observation, recorded_action, receipt


def verify_one(bundle, metadata, config, inference_class, repeat):
    """Exercise inference and session reset, retaining the already resident process."""
    observation, recorded_action, source = verify_inputs(bundle, metadata, config)
    started = time.monotonic()
    client = inference_class(config)
    pid = client.server_pid
    timing = []
    outputs = []
    try:
        for _ in range(repeat):
            stamp = time.perf_counter()
            action = client(observation)
            timing.append(time.perf_counter() - stamp)
            if action.shape != (17,) or not np.isfinite(action).all():
                raise ValueError("Resident inference did not produce finite 17D action")
            outputs.append(action.copy())
        perturbation = {key: value.copy() for key, value in observation.items()}
        perturbation["observation.state"][3:] += np.float32(0.05)
        for _ in range(3):
            client(perturbation)
        client.reset()
        after_reset = client(observation)
        reset_error = float(np.max(np.abs(after_reset - outputs[0])))
        if not np.allclose(after_reset, outputs[0], rtol=1e-5, atol=1e-6):
            raise AssertionError(f"Reset did not reproduce fresh-session output: {reset_error}")
    finally:
        client.close()
    os.kill(pid, 0)
    # Reopen with the same model identity; a new session must reuse the same process.
    reopened = inference_class(config)
    try:
        if reopened.server_pid != pid:
            raise AssertionError("Resident process was replaced between sessions")
        after_reopen = reopened(observation)
    finally:
        reopened.close()
    if not np.allclose(after_reopen, outputs[0], rtol=1e-5, atol=1e-6):
        raise AssertionError("Reopened session retained inference history")
    first = outputs[0]
    state = observation["observation.state"]
    return {
        "model_id": metadata["id"], "checkpoint_epoch": metadata["checkpoint_epoch"],
        "provisional": metadata["provisional"], "training_complete": metadata["training_complete"],
        "model_sha256": metadata["checkpoint_files_sha256"]["model.safetensors"],
        "sample_sha256": source["sample"]["sha256"], "sample_episode": source["sample"]["episode"],
        "runtime_sample_sha256": source["runtime_sample_sha256"],
        "runtime_sample": source["runtime_sample"], "runtime_pixels_and_state_equal_original": True,
        "sample_frame": 0, "server_pid": pid, "same_resident_pid_after_reopen": True,
        "calls": repeat + 5, "first_action17": first.tolist(), "first_state17": state.tolist(),
        "first_recorded_action17": recorded_action.tolist(),
        "maximum_action_delta_from_q_rad": float(np.max(np.abs(first - state))),
        "action_delta_from_q_rad": (first - state).tolist(),
        "first_action_vs_recorded_action_mae_rad": float(np.mean(np.abs(first - recorded_action))),
        "reset_reproduction_max_abs_rad": reset_error,
        "ipc_inference_seconds": timing, "median_ipc_inference_seconds": float(np.median(timing)),
        "elapsed_wall_seconds": time.monotonic() - started,
        "hardware_commands": 0, "passed": True,
    }


def main():
    """Check deployed models and optionally their idle UI selection contract."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--server-config-dir", type=Path, required=True)
    parser.add_argument("--lerobot-root", type=Path, required=True)
    parser.add_argument("--web-url")
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeat < 1 or args.output.exists():
        parser.error("repeat must be positive and output must be a new path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    bundle = args.bundle.resolve(strict=True)
    metadata = json.loads((bundle / "bundle.json").read_text())
    if set(metadata["models"]) != set(MODELS):
        raise ValueError("Expected exactly four pick/place 60/200 models")
    sys.path.insert(0, str(args.lerobot_root.resolve(strict=True) / "src"))
    from lerobot.robots.igris_c.act_server import RemoteActInference

    result = {"status": "running", "hardware_commands": 0, "sensor_connections": 0,
              "verification": "Actual CUDA ACT via Unix IPC and saved training frames; no task-success claim",
              "timing_scope": "Per-call IPC plus inference; warm resident worker, not worst-case realtime latency",
              "bundle_manifest_sha256": digest(bundle / "bundle.json"),
              "gpu_before": gpu_snapshot(), "models": [], "ui_selection": []}
    try:
        if args.web_url:
            require_idle(read_status(args.web_url))
        for key in MODELS:
            if args.web_url:
                require_idle(read_status(args.web_url))
            config = json.loads((args.server_config_dir / f"{key}.json").read_text())
            result["models"].append(verify_one(bundle, metadata["models"][key], config,
                                                RemoteActInference, args.repeat))
            print(json.dumps({name: result["models"][-1][name] for name in (
                "model_id", "passed", "server_pid", "median_ipc_inference_seconds", "maximum_action_delta_from_q_rad")}), flush=True)
        if args.web_url:
            result["ui_selection"] = select_without_start(args.web_url, MODELS)
        result["gpu_after"] = gpu_snapshot()
        cuda_pids = {int(row.partition(",")[0].strip()) for row in result["gpu_after"]["processes"].splitlines() if row.strip()}
        model_pids = {item["server_pid"] for item in result["models"]}
        if len(model_pids) != 4 or not model_pids <= cuda_pids:
            raise AssertionError("All four independent resident model PIDs must appear in CUDA telemetry")
        result["all_four_models_resident_on_cuda"] = True
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output), "models": len(result["models"])}))


if __name__ == "__main__":
    main()
