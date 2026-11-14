"""Exercise the entire web control sequence only on an explicit sample/shadow UI.

Every mutation rechecks both input and output modes. This verifier never accepts
live input or DDS output and never connects a robot or camera transport itself.
"""

import argparse
import json
from pathlib import Path
import re
import time
import urllib.parse
import urllib.request

import numpy as np


MODELS = ("pick_60", "place_60", "pick_200", "place_200")
OWNED = [0, 1, 2, *range(15, 29)]


class ShadowUI:
    """Allow control mutations only after fresh sample/shadow checks."""

    def __init__(self, url):
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme != "http" or parsed.hostname not in ("127.0.0.1", "localhost"):
            raise ValueError("Use a loopback shadow-test web URL")
        self.url = url.rstrip("/")
        self.trace = []
        self.status()
        with urllib.request.urlopen(self.url + "/", timeout=10) as response:
            page = response.read().decode()
        match = re.search(r"const token=['\"]([^'\"]+)['\"]", page)
        if match is None:
            raise ValueError("Missing same-origin page token")
        self.token = match.group(1)

    def status(self):
        with urllib.request.urlopen(self.url + "/status", timeout=10) as response:
            status = json.load(response)
        if status.get("input_mode") != "sample" or status.get("output_mode") != "shadow":
            raise RuntimeError("REFUSED: controls are permitted only on sample input + shadow output")
        if status.get("hardware_executed") or status.get("dds_writes", 0):
            raise RuntimeError("REFUSED: test service reports physical commands")
        row = {key: status.get(key) for key in ("phase", "policy_id", "policy_seq", "command_count", "dds_writes", "output_dir")}
        if not self.trace or row != self.trace[-1]:
            self.trace.append(row)
        return status

    def post(self, path, data):
        self.status()  # No mutation is sent before this current-mode check.
        if path not in ("/policy", "/command"):
            raise ValueError("Unsupported test route")
        request = urllib.request.Request(
            self.url + path, data=json.dumps(data).encode(), method="POST",
            headers={"Content-Type": "application/json", "Origin": self.url, "X-ACT-Token": self.token},
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            reply = json.load(response)
        self.status()
        return reply

    def wait(self, phase, *, timeout=30, predicate=None):
        wanted = {phase} if isinstance(phase, str) else set(phase)
        deadline = time.monotonic() + timeout
        while True:
            status = self.status()
            if status["phase"] == "error":
                raise RuntimeError(status.get("error") or "Shadow runner failed")
            if status["phase"] in wanted and (predicate is None or predicate(status)):
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Expected {wanted}, observed {status['phase']}: {status.get('error')}")
            time.sleep(0.05)


def verify_entry(result, config, pose, key):
    """Check the verified training offset and analytic command-curve limits."""
    entry = result["first_frame_entry"]
    if (entry.get("profile_verified") is not True
            or entry["original_sample_sha256"] != pose["dataset_source"]["original_sample_sha256"]):
        raise AssertionError("First-command profile did not match the verified training sample")
    curves = [event for event in entry["events"] if event["event"] == "first_command_curve"]
    offsets = [event for event in entry["events"] if event["event"] == "verified_recorded_offset"]
    if len(curves) != 2:
        raise AssertionError("Both explicit resumes must report their first command curve")
    for event in curves:
        bounds = np.asarray(event["derivative_bounds"])
        limits = np.asarray(event["derivative_limits"])
        if (bounds.shape != (3,) or limits.shape != (3,) or not np.isfinite(bounds).all()
                or not np.isfinite(limits).all() or np.any(bounds < 0) or np.any(bounds > limits + 1e-8)
                or not np.array_equal(limits[:2], [config["max_velocity"], config["max_acceleration"]])
                or event["planned_start_duration_s"] <= 0):
            raise AssertionError("First-command curve exceeded configured derivative limits")
    for event in offsets:
        if (event["measured_q0_max_error_rad"] > 0.05
                or event["predicted_action0_max_error_rad"] > 0.05
                or event["frame_index"] != 0):
            raise AssertionError("Recorded offset was accepted beyond its verified first-frame neighborhood")
    if key.startswith("place_") and (not offsets or not curves[0]["fixed_entry_bridge"]):
        raise AssertionError("Known place observation/action offset did not receive its bounded entry bridge")
    if any(event["event"] == "first_command_interrupted_by_stale_policy" for event in entry["events"]):
        raise AssertionError("Inference unexpectedly went stale during the first-command bridge")
    return entry


def verify_one(ui, key, original_pid):
    """Move/wait/resume/pause/resume/stop using real ACT and memory-only commands."""
    ui.post("/policy", {"policy_id": key})
    selected = ui.status()
    if selected["server_pid"] != original_pid:
        raise AssertionError("Model selection changed its resident server PID")
    ui.post("/command", {"action": "move_first"})
    arrived = ui.wait("waiting", timeout=60)
    run_output = Path(arrived["output_dir"])
    if arrived.get("policy_seq", -1) not in (-1, None):
        raise AssertionError("ACT command was admitted before explicit resume")
    time.sleep(0.6)
    if ui.status()["phase"] != "waiting":
        raise AssertionError("First-frame arrival automatically resumed inference")
    ui.post("/command", {"action": "resume"})
    first_policy = ui.wait("policy", predicate=lambda s: (s.get("policy_seq") or 0) >= 1)
    ui.post("/command", {"action": "pause"})
    ui.wait("paused", timeout=20)
    time.sleep(0.6)
    if ui.status()["phase"] != "paused":
        raise AssertionError("Pause did not remain in current-pose hold")
    ui.post("/command", {"action": "resume"})
    ui.wait("policy", predicate=lambda s: (s.get("policy_seq") or 0) >= 1)
    ui.post("/command", {"action": "stop"})
    finished = ui.wait(("finished", "idle"), timeout=20,
                       predicate=lambda s: s.get("can_select") and next(p for p in s["policies"] if p["id"] == key)["status"] == "ready")
    result = json.loads((run_output / "result.json").read_text())
    if result.get("error"):
        raise AssertionError(result["error"])
    if result.get("input_mode") != "sample" or result.get("output_mode") != "shadow":
        raise AssertionError("Saved run differs from verified shadow mode")
    if result.get("dds_write_attempts", 0) or result.get("dds_writes", 0) or result.get("hardware_executed"):
        raise AssertionError("Shadow run attempted or sent hardware commands")
    if result["server_pid"] != original_pid or finished["server_pid"] != original_pid:
        raise AssertionError("Run did not reuse its resident model")
    config = json.loads((run_output / "config.json").read_text())
    if config.get("tracking_error_gate") is not True or config.get("sender_gap_gate") is not True:
        raise AssertionError("Shadow validation requires tracking-error and sender-deadline gates enabled")
    pose = json.loads(Path(config["pregrasp_pose"]).read_text())
    entry = verify_entry(result, config, pose, key)
    rows = [json.loads(line) for line in (run_output / "commands.jsonl").read_text().splitlines()]
    waiting = [row for row in rows if row["control_phase"] == "waiting"]
    paused = [row for row in rows if row["control_phase"] == "paused"]
    if not waiting or len(paused) < 2:
        raise AssertionError("Missing held first-pose or paused command samples")
    first_pose_error = float(np.max(np.abs(np.asarray(waiting[-1]["q"])[OWNED] - pose["positions"])))
    paused_q = np.asarray([row["q"] for row in paused])
    hold_variation = float(np.max(np.ptp(paused_q, axis=0)))
    if first_pose_error > 1e-8 or hold_variation > 1e-8:
        raise AssertionError("First pose mismatch or motion during paused hold")
    events = result["pregrasp"]["events"]
    phases = [event["phase"] for event in events]
    pause_index = phases.index("paused")
    if any(phase in ("ready_gains", "moving", "settling", "waiting") for phase in phases[pause_index:]):
        raise AssertionError("Pause/resume unexpectedly returned to the initial pose")
    policy_generations = sorted({row["policy_generation"] for row in rows if row["control_phase"] == "policy"})
    if len(policy_generations) != 2 or any(g % 2 for g in policy_generations):
        raise AssertionError("Resume did not create a fresh active policy generation")
    return {"model_id": key, "passed": True, "server_pid": original_pid,
            "run_output": str(run_output), "phase_events": phases,
            "policy_generations": policy_generations, "command_samples": len(rows),
            "first_pose_max_error_rad": first_pose_error, "paused_pose_variation_rad": hold_variation,
            "paused_pose_delta_from_first_frame_rad": float(np.max(np.abs(paused_q[-1, OWNED] - pose["positions"]))),
            "first_active_policy_seq": first_policy["policy_seq"],
            "first_frame_entry": entry,
            "tracking_error_gate": True, "sender_gap_gate": True,
            "dds_write_attempts": 0, "dds_writes": 0, "hardware_executed": False,
            "observation_mode": "fixed first-frame sample; no closed-loop task validation"}


def main():
    """Verify all four resident models through the separate shadow-test UI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output must be a new path")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ui = ShadowUI(args.url)
    status = ui.status()
    if status["phase"] != "idle" or not status.get("can_select"):
        raise RuntimeError("Dedicated shadow-test service must be idle")
    policies = {p["id"]: p for p in status["policies"]}
    if set(policies) != set(MODELS) or any(p["status"] != "ready" for p in policies.values()):
        raise RuntimeError("The four models must already be resident")
    result = {"status": "running", "url": args.url, "input_mode": "sample", "output_mode": "shadow",
              "hardware_commands": 0, "models": [], "trace": ui.trace}
    try:
        for key in MODELS:
            result["models"].append(verify_one(ui, key, policies[key]["pid"]))
            print(json.dumps(result["models"][-1]), flush=True)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        # Only the dedicated sample/shadow run may be stopped on failure.
        try:
            current = ui.status()
            if "stop" in current.get("actions", []):
                ui.post("/command", {"action": "stop"})
        except Exception:
            pass
        raise
    finally:
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "models": len(result["models"]), "output": str(args.output)}))


if __name__ == "__main__":
    main()
