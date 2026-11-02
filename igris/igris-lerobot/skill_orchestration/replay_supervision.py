#!/usr/bin/env python3
"""Replay recorded joints through supervision, with no model or robot connection.

Missing raw tactile/scene measurements remain UNKNOWN. The separate assumed
mode supplies declared success fixtures after the frozen pose gate completes.
The current recorded action stands in for ACT only; it never labels a transition.
Commands do not cause the next recorded observation: this is shadow execution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from skill_orchestration.contracts import SensorFrame
from skill_orchestration.evidence import EvidenceObserver, SceneSignals, TactileCalibration, TactileReading
from skill_orchestration.progress import ProgressModel, causal_velocity
from skill_orchestration.realtime import CommandExecutor, MemorySink
from skill_orchestration.supervisor import SupervisedExecutor

BASE = Path("/DATA/ykkim/lerobot/experiments/skill_orchestration_20261101")
MODES = ("missing_evidence", "assumed_success")


def digest(path):
    """Record the exact input or implementation used for replay."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    """Write strict JSON so unavailable values cannot hide as NaN."""
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class CurrentRecordedAction:
    """An explicitly assumed skill, exposed only to the present replay action."""

    def __init__(self):
        """Start without an active policy or a recorded frame."""
        self.now = None
        self.action = None
        self.active = None
        self.invocations = []
        self.calls = Counter()

    def set_frame(self, now, action):
        """Expose only the action belonging to the present source frame."""
        self.now, self.action = now, np.asarray(action, dtype=float).copy()

    def activate(self, skill):
        """Record a supervisor invocation, independent of source phase labels."""
        self.active = skill
        self.invocations.append({"time": self.now, "skill": skill})

    def deactivate(self):
        """Stop allowing action calls for the previous skill."""
        self.active = None

    def act(self, skill, q, images):
        """Return the current recorded command under the declared ACT premise."""
        if skill != self.active or self.action is None:
            raise RuntimeError("A current recorded action and active skill are required")
        self.calls[skill] += 1
        return self.action.copy()


class OutcomeFixtures:
    """Declare task outcomes only after the supervisor's causal pose gate.

    These are not annotations of the source video. They test the user's explicit
    ACT-success premise while keeping the frozen progress gates unchanged.
    """

    def __init__(self, mode):
        """Select missing measurements or explicitly calibrated test fixtures."""
        self.mode = mode
        self.attached = self.released = False
        if mode == "assumed_success":
            calibration = TactileCalibration.fit(np.zeros((20, 4, 4)), contact_delta=0.05)
            self.observer = EvidenceObserver(calibration, calibration)
        elif mode == "missing_evidence":
            self.observer = EvidenceObserver()
        else:
            raise ValueError(mode)
        self.transitions = []

    def update(self, now, scope, state):
        """Produce evidence from present supervisor phase, never offline labels."""
        if self.mode == "missing_evidence":
            return self.observer.update(now, scope, None, None, None)
        if state == "VERIFY_GRASP" and not self.attached:
            self.attached = True
            self.transitions.append({"time": now, "assumption": "successful grasp after causal pose gate"})
        if state == "VERIFY_RELEASE" and not self.released:
            self.attached, self.released = False, True
            self.transitions.append({"time": now, "assumption": "supported release after causal pose gate"})
        raw = np.full((4, 4), 0.25 if self.attached else 0.0)
        signals = SceneSignals(
            now, object_id=scope.object_id, slot_id=scope.slot_id,
            visible_source=True, visible_space=True, visible_object=True,
            source_present=not self.attached and not self.released,
            source_in_region=True, slot_free=not self.released, slot_in_region=True,
            between_hands=self.attached, comoving=self.attached,
            supported=self.released, hands_separated=not self.attached,
            hands_empty=not self.attached,
        )
        return self.observer.update(now, scope, TactileReading(now, raw), TactileReading(now, raw.copy()), signals)


def compare_boundaries(events, timestamps, boundaries):
    """Compare to offline labels after dispatch; labels are never runtime inputs."""
    result = {}
    for name, boundary, state in zip(("pick_start", "pick_end", "place_start", "place_end"), boundaries,
                                     ("PICK_ACT", "VERIFY_GRASP", "PLACE_ACT", "VERIFY_RELEASE"), strict=True):
        reference = float(timestamps[boundary]) if 0 <= boundary < len(timestamps) else None
        found = next((event["time"] for event in events if event["to"] == state), None)
        result[name] = {"recorded_time_s": reference, "supervisor_time_s": found,
                        "difference_s": None if reference is None or found is None else found - reference}
    return result


def replay_episode(index, split, mode, data, output, progress, anchors, limits, save_trajectory):
    """Run one original recording and return a shadow-only validation receipt."""
    started = time.monotonic()
    source = data / "episodes" / f"episode_{index:03d}.npz"
    with np.load(source, allow_pickle=False) as archive:
        q, actions, timestamps = (archive[key].astype(float) for key in ("q", "action", "timestamp"))
        # Kept only for the comparison after the full dispatch loop below.
        boundaries = archive["boundaries"].copy()
    if q.shape != actions.shape or q.shape != (len(timestamps), 17) or not np.isfinite(q).all():
        raise ValueError("Expected finite matching 17D recorded observations/actions")
    if not np.isfinite(actions).all() or not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
        raise ValueError("Expected finite actions and strictly increasing recorded times")
    policies = CurrentRecordedAction()
    supervisor = SupervisedExecutor(policies, progress, anchors, limits,
                                    object_id=f"assumed-source-{index}", slot_id=f"assumed-slot-{index}")
    sink = MemorySink(max_samples=int((timestamps[-1] - timestamps[0]) * 100) + 5)
    executor = CommandExecutor(limits, q[0], start_time=float(timestamps[0]), rate_hz=100, sink=sink)
    fixtures = OutcomeFixtures(mode)
    next_command_tick = 1
    commands, states, reasons, custody, evidence, joint_plans = [], [], [], [], [], []
    previous_move = None
    for frame_index, stamp in enumerate(timestamps):
        now = float(stamp)
        while float(timestamps[0]) + next_command_tick / 100.0 <= now:
            executor.step(float(timestamps[0]) + next_command_tick / 100.0)
            next_command_tick += 1
        policies.set_frame(now, actions[frame_index])
        semantic = fixtures.update(now, supervisor.scope, str(supervisor.state))
        frame = SensorFrame(now, q[frame_index], semantics=semantic,
                            command_q=executor.q, execution_stopped=executor.stopped)
        result = supervisor.tick(frame, now=now)
        if supervisor.move is not None and supervisor.move is not previous_move:
            joint_plans.append({"state": result.state, "started_at": supervisor.move.started_at,
                                "planned_end": supervisor.move.started_at + supervisor.move.duration,
                                "duration_s": supervisor.move.duration})
            previous_move = supervisor.move
        executor.submit(result.goal, now)
        commands.append(executor.q)
        states.append(result.state)
        reasons.append(result.reason)
        custody.append(str(semantic.custody))
        evidence.append([str(semantic.verdict(kind, now, result.scope)) for kind in EvidenceObserver.KINDS])
    fast_time = np.asarray([float(timestamps[0]), *[item[0] for item in sink.samples]])
    fast_command = np.asarray([q[0], *[item[1] for item in sink.samples]])
    velocity = np.diff(fast_command, axis=0) / np.diff(fast_time)[:, None]
    acceleration = np.diff(np.vstack([np.zeros(17), velocity]), axis=0) / 0.01
    commands = np.asarray(commands)
    dq = causal_velocity(q, timestamps)
    entry_intervals = {}
    for skill in ("pick", "place"):
        ready = np.asarray([progress.entry_ready(skill, row, speed) for row, speed in zip(q, dq, strict=True)])
        edges = np.diff(np.r_[False, ready, False].astype(int))
        entry_intervals[skill] = [{"start_s": float(timestamps[start]), "end_s": float(timestamps[end - 1]),
                                   "frames": int(end - start)}
                                  for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True)]
    within_limits = bool(np.all(fast_command >= limits[:, 0] - 1e-9)
                         and np.all(fast_command <= limits[:, 1] + 1e-9))
    maximum_velocity = float(np.max(np.abs(velocity))) if len(velocity) else 0.0
    maximum_acceleration = float(np.max(np.abs(acceleration))) if len(acceleration) else 0.0
    trajectory = None
    if save_trajectory:
        trajectory = output / f"episode_{index:03d}.npz"
        np.savez_compressed(trajectory, time=timestamps, q_command=commands, q_reference=q,
                            skill=np.asarray(states), reason=np.asarray(reasons), custody=np.asarray(custody),
                            evidence_kinds=np.asarray(EvidenceObserver.KINDS), evidence=np.asarray(evidence))
        np.savez_compressed(output / f"episode_{index:03d}_100hz.npz", time=fast_time, q_command=fast_command)
    summary = {
        "episode": index, "split": split, "mode": mode, "source": str(source),
        "source_sha256": digest(source), "frames": len(q), "recorded_duration_s": float(timestamps[-1]),
        "final_state": str(supervisor.state), "reason": supervisor.reason,
        "completed_cycles": supervisor.completed_cycles, "state_path": list(dict.fromkeys(states)),
        "policy_invocations": policies.invocations, "assumed_policy_calls": dict(policies.calls),
        "fixture_transitions": fixtures.transitions, "events": supervisor.events,
        "joint_skill_plans": joint_plans,
        "posthoc_recorded_entry_gate_windows": entry_intervals,
        "posthoc_macro_comparison": compare_boundaries(supervisor.events, timestamps, boundaries),
        "command_samples": len(fast_time), "command_rate_hz": 100,
        "maximum_command_velocity_rad_s": maximum_velocity,
        "maximum_command_acceleration_rad_s2": maximum_acceleration,
        "within_joint_limits": within_limits,
        "bounded_commands": within_limits and maximum_velocity <= 0.5 + 1e-7 and maximum_acceleration <= 1.0 + 1e-6,
        "rejected_goals": dict(executor.rejected_goals), "executor_stopped": executor.stopped,
        "missing_evidence_blocked_all_act": not policies.invocations if mode == "missing_evidence" else None,
        "trajectory": None if trajectory is None else str(trajectory),
        "synthetic_tail_seconds": 0, "elapsed_wall_seconds": time.monotonic() - started,
    }
    write(output / f"episode_{index:03d}.json", summary)
    return summary


def main():
    """Evaluate existing validation and optional external/neutral recordings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=BASE / "analysis_data")
    parser.add_argument("--progress", type=Path, default=BASE / "progress/selected.json")
    parser.add_argument("--limits", type=Path, default=BASE / "analysis_render/joint_limits.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--group", choices=("validation", "all"), default="validation")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument("--save-episodes", nargs="+", type=int, default=[4, 14, 60, 68, 92, 119])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    partition = json.loads((args.data / "partition.json").read_text())
    progress = ProgressModel.load(args.progress)
    anchor_path = args.data / "anchors_train48.json"
    anchors = json.loads(anchor_path.read_text())
    limits = np.asarray([item["range_rad"] for item in json.loads(args.limits.read_text())])
    groups = ["validation"] if args.group == "validation" else ["validation", "external", "neutral_negative"]
    summaries = []
    report = {
        "status": "running", "mode_descriptions": {
            "missing_evidence": "Recorded raw tactile and scene success labels unavailable; UNKNOWN blocks ACT",
            "assumed_success": "Synthetic calibrated raw contact and SceneSignals assume successful skills only after frozen pose completion",
        },
        "act_assumption": "Current recorded action stands in for ACT; no ACT checkpoint loaded or inferred",
        "observation_source": "Original recorded q17 and timestamps; no command feedback into observations",
        "camera_inference_evaluated": False,
        "macro_or_future_action_inputs_to_dispatcher": False,
        "physical_task_success_evaluated": False,
        "synthetic_tail_seconds": 0, "hardware_commands": 0, "gpu_policy_loads": 0,
        "progress": str(args.progress), "progress_sha256": digest(args.progress),
        "anchors": str(anchor_path), "anchors_sha256": digest(anchor_path),
        "limits": str(args.limits), "limits_sha256": digest(args.limits),
        "supervisor_config": asdict(SupervisedExecutor(CurrentRecordedAction(), progress, anchors, limits).config),
        "source_sha256": {name: digest(Path(__file__).with_name(name))
                          for name in ("replay_supervision.py", "supervisor.py", "evidence.py", "realtime.py", "progress.py")},
        "episodes": summaries,
    }
    for mode in (args.mode or MODES):
        mode_output = args.output / mode
        mode_output.mkdir()
        for group in groups:
            for index in partition[group]:
                summary = replay_episode(index, group, mode, args.data, mode_output, progress, anchors, limits,
                                         index in args.save_episodes)
                summaries.append(summary)
                print(json.dumps({key: summary[key] for key in ("episode", "split", "mode", "final_state", "completed_cycles", "bounded_commands")}), flush=True)
            write(args.output / "replay_report.json", report)
    report["status"] = "completed_shadow_evaluation"
    report["implementation_unchanged_during_run"] = all(
        digest(Path(__file__).with_name(name)) == original for name, original in report["source_sha256"].items()
    )
    report["elapsed_wall_seconds"] = time.monotonic() - started
    report["summary"] = {}
    for mode in (args.mode or MODES):
        for group in groups:
            rows = [row for row in summaries if row["mode"] == mode and row["split"] == group]
            report["summary"][f"{mode}/{group}"] = {
                "episodes": len(rows), "completed_cycles": sum(row["completed_cycles"] for row in rows),
                "final_states": dict(Counter(row["final_state"] for row in rows)),
                "episodes_invoking_pick": sum(any(call["skill"] == "pick" for call in row["policy_invocations"]) for row in rows),
                "episodes_invoking_place": sum(any(call["skill"] == "place" for call in row["policy_invocations"]) for row in rows),
                "all_commands_bounded": all(row["bounded_commands"] for row in rows),
            }
    write(args.output / "replay_report.json", report)
    print(json.dumps(report["summary"]), flush=True)


if __name__ == "__main__":
    main()
