"""Fit completion candidates and evaluate causal handoff timing on whole episodes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

try:
    from .progress import ProgressModel, causal_velocity, feature_vector, sigmoid
except ImportError:
    from progress import ProgressModel, causal_velocity, feature_vector, sigmoid


METHODS = ("pose_rule", "logistic", "mlp")
SKILLS = ("pick", "place")
THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.995)
DWELLS = (2 / 15, 3 / 15, 5 / 15, 0.5)
TIMING_TOLERANCE_S = 1.0
MAX_LATE_S = 2.0


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def skill_interval(ep: dict, skill: str) -> tuple[int, int]:
    offset = 0 if skill == "pick" else 2
    return tuple(int(x) for x in ep["boundaries"][offset:offset + 2])


def load_episodes(source: Path) -> dict[int, dict]:
    result = {}
    for path in sorted((source / "episodes").glob("episode_*.npz")):
        with np.load(path, allow_pickle=False) as raw:
            ep = {k: raw[k].copy() for k in ("q", "timestamp", "boundaries")}
            eid = int(raw["source_episode_index"])
        ep["dq"] = causal_velocity(ep["q"], ep["timestamp"])
        result[eid] = ep
    if len(result) != 200:
        raise ValueError("Expected all 200 original source episodes")
    return result


def fit_candidate(method: str, skill: str, episodes: dict, fit_ids: list[int]) -> dict:
    features, labels, entries, ends, end_velocities = [], [], [], [], []
    for eid in fit_ids:
        ep = episodes[eid]
        start, end = skill_interval(ep, skill)
        t = ep["timestamp"]
        features.append(feature_vector(ep["q"][start:end], ep["dq"][start:end], t[start:end] - t[start]))
        # Offline weak labels identify the last second before demonstrator handoff.
        labels.append((t[end - 1] - t[start:end] <= 1.0).astype(float))
        entries.append(ep["q"][start])
        ends.append(ep["q"][end - 1])
        end_velocities.append(ep["dq"][end - 3:end, 3:])
    x, y = np.concatenate(features), np.concatenate(labels)
    entries, ends = np.asarray(entries), np.asarray(ends)
    tolerance = np.maximum(np.max(np.abs(entries - np.median(entries, axis=0)), axis=0) + 0.02, 0.05)
    tolerance[0] = max(tolerance[0], 0.07)
    cfg = {
        "method": method, "min_elapsed_s": 2.0,
        "entry_target": np.median(entries, axis=0).tolist(),
        "entry_tolerance": tolerance.tolist(),
        "terminal_target": np.median(ends, axis=0).tolist(),
        "fit_source_ids": fit_ids, "fit_frames": len(y), "positive_frames": int(y.sum()),
        "threshold": 0.5, "dwell_s": 0.2,
    }
    if method == "pose_rule":
        cfg["pose_scale"] = np.maximum(np.std(ends[:, 3:], axis=0) * 3, 0.035).tolist()
        cfg["speed_scale"] = max(float(np.percentile(np.abs(np.concatenate(end_velocities)), 95)), 0.10)
        return cfg
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 0.02)
    x = (x - mean) / scale
    cfg.update(mean=mean.tolist(), scale=scale.tolist())
    sample_weight = np.where(y == 1, len(y) / (2 * y.sum()), len(y) / (2 * (len(y) - y.sum())))
    if method == "logistic":
        regularization = 1e-3

        def objective(theta):
            z = x @ theta[:-1] + theta[-1]
            loss = np.mean(sample_weight * (np.logaddexp(0, z) - y * z)) + regularization * np.sum(theta[:-1]**2) / 2
            error = sample_weight * (sigmoid(z) - y) / len(y)
            gradient = np.r_[x.T @ error + regularization * theta[:-1], error.sum()]
            return loss, gradient

        result = minimize(objective, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B", options={"maxiter": 400})
        if not result.success:
            raise RuntimeError(f"Logistic fit failed: {result.message}")
        cfg.update(weight=result.x[:-1].tolist(), bias=float(result.x[-1]), training_loss=float(result.fun))
        return cfg
    import torch

    torch.set_num_threads(4)
    torch.manual_seed(1000)
    model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 32), torch.nn.Tanh(), torch.nn.Linear(32, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    inputs, targets, weights = [torch.tensor(a, dtype=torch.float32) for a in (x, y[:, None], sample_weight[:, None])]
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    for _ in range(100):
        optimizer.zero_grad()
        logits = model(inputs)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets, weight=weights)
        loss.backward()
        optimizer.step()
    cfg["layers"] = [{"weight": layer.weight.detach().numpy().tolist(), "bias": layer.bias.detach().numpy().tolist()} for layer in model if isinstance(layer, torch.nn.Linear)]
    cfg["training_loss"] = float(loss.detach())
    return cfg


def first_trigger(scores: np.ndarray, timestamps: np.ndarray, threshold: float, dwell: float) -> int | None:
    since = None
    for index, (score, timestamp) in enumerate(zip(scores, timestamps)):
        if score >= threshold:
            since = timestamp if since is None else since
            if timestamp - since >= dwell - 1e-6:
                return index
        else:
            since = None
    return None


def sequence_event(model: ProgressModel, skill: str, ep: dict, eid: int) -> dict:
    start, end = skill_interval(ep, skill)
    t = ep["timestamp"]
    stop = min(len(t), end + round(MAX_LATE_S * 15))
    if skill == "pick":
        stop = min(stop, int(ep["boundaries"][2]))
    times = t[start:stop]
    scores = model.scores(skill, ep["q"][start:stop], ep["dq"][start:stop], times - t[start])
    hit = first_trigger(scores, times, model.threshold(skill), model.dwell_s(skill))
    frame = None if hit is None else start + hit
    delay = None if frame is None else float(t[frame] - t[end - 1])
    return {
        "source_episode": eid, "skill": skill, "start_frame": start, "reference_end_frame": end - 1,
        "trigger_frame": frame, "signed_delay_s": delay,
        "outcome": "miss" if hit is None else "early" if delay < -TIMING_TOLERANCE_S else "late" if delay > TIMING_TOLERANCE_S else "within_tolerance",
        "score_at_trigger": None if hit is None else float(scores[hit]),
        "maximum_score": float(scores.max()),
    }


def summarize(events: list[dict]) -> dict:
    delays = [e["signed_delay_s"] for e in events if e["signed_delay_s"] is not None]
    counts = {key: sum(e["outcome"] == key for e in events) for key in ("within_tolerance", "early", "late", "miss")}
    detected = len(delays)
    return {
        "episodes": len(events), **counts, "detected": detected,
        "trigger_precision_within_1s": counts["within_tolerance"] / detected if detected else 0.0,
        "timely_recall": counts["within_tolerance"] / len(events) if events else 0.0,
        "signed_delay_median_s": float(np.median(delays)) if delays else None,
        "signed_delay_p10_s": float(np.percentile(delays, 10)) if delays else None,
        "signed_delay_p90_s": float(np.percentile(delays, 90)) if delays else None,
        "mean_absolute_delay_s": float(np.mean(np.abs(delays))) if delays else None,
        "failure_source_ids": {key: [e["source_episode"] for e in events if e["outcome"] == key] for key in ("early", "late", "miss")},
    }


def calibration_cost(summary: dict) -> float:
    return 20 * summary["early"] + 10 * summary["miss"] + 5 * summary["late"] + (summary["mean_absolute_delay_s"] or 0)


def causal_sequence(model: ProgressModel, q: np.ndarray, dq: np.ndarray, t: np.ndarray) -> dict:
    """Run legal pick-before-place dispatch using observations alone.

    This function receives neither macro boundaries nor source ID. Recorded
    observations remain externally supplied: this is a causal shadow execution.
    """
    skill_index = 0
    active = False
    since = None
    entered_at = None
    events = {}
    for frame, (position, velocity, now) in enumerate(zip(q, dq, t)):
        skill = SKILLS[skill_index]
        if frame and now - t[frame - 1] > 0.25:
            since = None
        if not active:
            ready = model.entry_ready(skill, position, velocity)
            since = (now if since is None else since) if ready else None
            if since is not None and now - since >= 0.2 - 1e-6:
                active, entered_at, since = True, now, None
                events[skill] = {"entry_frame": frame, "trigger_frame": None}
        else:
            score = model.score(skill, position, velocity, float(now - entered_at))
            since = (now if since is None else since) if score >= model.threshold(skill) else None
            if since is not None and now - since >= model.dwell_s(skill) - 1e-6:
                events[skill]["trigger_frame"] = frame
                events[skill]["score_at_trigger"] = score
                active, since = False, None
                if skill == "place":
                    break
                skill_index += 1
    return events


def score_causal_sequence(model: ProgressModel, ep: dict, eid: int) -> tuple[list[dict], dict]:
    dispatched = causal_sequence(model, ep["q"], ep["dq"], ep["timestamp"])
    events = []
    for skill in SKILLS:
        start, end = skill_interval(ep, skill)
        actual = dispatched.get(skill, {})
        trigger, entry = actual.get("trigger_frame"), actual.get("entry_frame")
        delay = None if trigger is None else float(ep["timestamp"][trigger] - ep["timestamp"][end - 1])
        events.append({
            "source_episode": eid, "skill": skill, "start_frame": start,
            "reference_end_frame": end - 1, "entry_frame": entry,
            "entry_delay_s": None if entry is None else float(ep["timestamp"][entry] - ep["timestamp"][start]),
            "trigger_frame": trigger, "signed_delay_s": delay,
            "outcome": "miss" if trigger is None else "early" if delay < -TIMING_TOLERANCE_S else "late" if delay > TIMING_TOLERANCE_S else "within_tolerance",
            "score_at_trigger": actual.get("score_at_trigger"),
        })
    return events, {"source_episode": eid, "both_skills_dispatched": all(e["trigger_frame"] is not None for e in events), "both_handoffs_within_1s": all(e["outcome"] == "within_tolerance" for e in events)}


def diagnose_entries(model: ProgressModel, episodes: dict, ids: list[int], names: list[str]) -> list[dict]:
    """Describe rejected observations after evaluation; never alters fitted gates."""
    diagnostics = []
    for eid in ids:
        ep = episodes[eid]
        events, _ = score_causal_sequence(model, ep, eid)
        for event in events:
            if event["outcome"] != "miss":
                continue
            skill = event["skill"]
            start, end = skill_interval(ep, skill)
            ratios = np.abs(ep["q"][start:end] - model.entry_target(skill)) / model.entry_tolerance(skill)
            index = int(np.argmin(np.max(ratios, axis=1)))
            frame = start + index
            diagnostics.append({
                "source_episode": eid, "skill": skill, "entry_frame": event["entry_frame"],
                "blocked_by_missing_pick": skill == "place" and events[0]["trigger_frame"] is None,
                "best_observed_entry_distance": float(ratios[index].max()),
                "failed_axes": {names[j]: float(ratios[index, j]) for j in range(17) if ratios[index, j] > 1},
                "yaw_speed_at_best_pose": float(abs(ep["dq"][frame, 0])),
                "arm_rms_speed_at_best_pose": float(np.sqrt(np.mean(ep["dq"][frame, 3:]**2))),
                "diagnostic_window_uses_labels": True,
            })
    return diagnostics


def calibrate(cfg: dict, skill: str, episodes: dict, ids: list[int]) -> tuple[dict, dict]:
    model = ProgressModel({"schema": "pick_place_progress_v1", "skills": {skill: cfg}})
    best = None
    for threshold in THRESHOLDS:
        for dwell in DWELLS:
            cfg.update(threshold=threshold, dwell_s=dwell)
            events = [sequence_event(model, skill, episodes[eid], eid) for eid in ids]
            summary = summarize(events)
            candidate = (calibration_cost(summary), threshold, dwell)
            if best is None or candidate < best[0]:
                best = (candidate, summary)
    cfg.update(threshold=best[0][1], dwell_s=best[0][2], calibration_cost=best[0][0], calibration_source_ids=ids)
    return cfg, best[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    partition = json.loads((args.data / "partition.json").read_text())
    fit_ids, calibration_ids = partition["train"], partition["calibration"]
    assert fit_ids == [i for i in range(60) if i % 10 not in (4, 9)]
    assert calibration_ids == [9, 19, 29, 39, 49, 59]
    assert partition["validation"] == [4, 14, 24, 34, 44, 54]
    sets = [set(partition[k]) for k in ("train", "calibration", "validation", "external", "neutral_negative")]
    assert sum(map(len, sets)) == len(set.union(*sets)) == 200
    episodes = load_episodes(args.data)
    ep = episodes[fit_ids[0]]
    changed = ep["q"].copy()
    changed[100:] += 1
    assert np.array_equal(causal_velocity(changed, ep["timestamp"])[:100], ep["dq"][:100])
    artifacts, summaries, all_events = {}, {}, []
    for method in METHODS:
        artifact = {"schema": "pick_place_progress_v1", "skills": {}, "partition": partition,
                    "feature_contract": "arm q[3:17], backward arm dq[3:17], log1p(elapsed_s); no action, future, yaw, source ID or macro labels as inputs",
                    "completion_semantics": "last-second weak demonstrator handoff; does not confirm grasp/release success"}
        summaries[method] = {}
        for skill in SKILLS:
            cfg = fit_candidate(method, skill, episodes, fit_ids)
            cfg, calibration = calibrate(cfg, skill, episodes, calibration_ids)
            artifact["skills"][skill] = cfg
            summaries[method][skill] = {"calibration": calibration, "threshold": cfg["threshold"], "dwell_s": cfg["dwell_s"], "calibration_cost": cfg["calibration_cost"]}
            print(method, skill, json.dumps(summaries[method][skill]), flush=True)
        artifacts[method] = artifact
        write_json(args.output / f"{method}.json", artifact)
    selected = {skill: min(METHODS, key=lambda method: (summaries[method][skill]["calibration_cost"], METHODS.index(method))) for skill in SKILLS}
    chosen = {**artifacts["pose_rule"], "skills": {skill: artifacts[selected[skill]]["skills"][skill] for skill in SKILLS}, "selected_methods": selected}
    write_json(args.output / "selected.json", chosen)
    # Only now expose validation/external performance; selections are already frozen.
    for method, artifact in {**artifacts, "selected": chosen}.items():
        model = ProgressModel(artifact)
        summaries.setdefault(method, {})
        for skill in SKILLS:
            summaries[method].setdefault(skill, {})
            for split in ("train", "calibration", "validation", "external"):
                events = [sequence_event(model, skill, episodes[eid], eid) for eid in partition[split]]
                summaries[method][skill][split] = summarize(events)
                all_events.extend({"method": method, "split": split, **e} for e in events)
    selected_model = ProgressModel(chosen)
    legal_cycles, causal_events = {}, []
    for method, artifact in {**artifacts, "selected": chosen}.items():
        model = ProgressModel(artifact)
        legal_cycles[method] = {}
        for split in ("calibration", "validation", "external"):
            rows, events = [], []
            for eid in partition[split]:
                event, row = score_causal_sequence(model, episodes[eid], eid)
                rows.append(row)
                events.extend(event)
                causal_events.extend({"method": method, "split": split, **e} for e in event)
            legal_cycles[method][split] = {
                "episodes": len(rows), "both_skills_dispatched": sum(row["both_skills_dispatched"] for row in rows),
                "both_handoffs_within_1s": sum(row["both_handoffs_within_1s"] for row in rows),
                "skills": {skill: summarize([e for e in events if e["skill"] == skill]) for skill in SKILLS},
                "failures": [row for row in rows if not row["both_handoffs_within_1s"]],
            }
    neutral = episodes[119]
    neutral_false = {}
    for skill in SKILLS:
        neutral_false[skill] = bool(np.any(selected_model.scores(skill, neutral["q"], neutral["dq"], neutral["timestamp"] - neutral["timestamp"][0]) >= selected_model.threshold(skill)))
    neutral_sequence = causal_sequence(selected_model, neutral["q"], neutral["dq"], neutral["timestamp"])
    names = json.loads((args.data / "analysis.json").read_text())["joint_names"]
    diagnostics = diagnose_entries(selected_model, episodes, partition["external"], names)
    write_json(args.output / "entry_failure_diagnosis.json", diagnostics)
    # Runtime scores must be independent of waist departure and suffix changes.
    q_test, dq_test = ep["q"][10].copy(), ep["dq"][10].copy()
    old_score = selected_model.score("pick", q_test, dq_test, 5.0)
    q_test[:3] += 3.0
    dq_test[:3] += 10.0
    assert old_score == selected_model.score("pick", q_test, dq_test, 5.0)
    report = {
        "selected_methods": selected, "selection_uses": "calibration only; never validation/external",
        "selection_objective": "20*early + 10*miss + 5*late + mean absolute delay; thresholds/dwell searched on calibration only",
        "timing_reference": "last frame in merged macro skill before operator yaw departure",
        "tolerance_s": TIMING_TOLERANCE_S, "maximum_late_window_s": MAX_LATE_S,
        "partition": partition, "candidate_results": summaries, "legal_sequence_results": legal_cycles,
        "legal_sequence_contract": "Full recorded episode replay; entry detected from train48 pose envelopes plus q/dq dwell; only legal pick then place. No macro boundaries, source ID or recorded actions enter the dispatcher. This is shadow execution, not feedback from generated commands.",
        "entry_guard": {"dwell_s": 0.2, "yaw_speed_limit_rad_s": 0.10, "arm_rms_speed_limit_rad_s": 0.10},
        "neutral_episode_119_raw_score_crossings_without_entry_gate": neutral_false,
        "neutral_episode_119_dispatched_events": neutral_sequence,
        "validation_checks": {"whole_source_disjoint": True, "fit48_calibration6_validation6_external139_neutral1": True, "causal_velocity_suffix_invariance": True, "waist_departure_cannot_change_completion_score": True, "no_future_or_recorded_action_in_feature_vector": True},
        "limitations": ["Weak labels measure agreement with demonstrator handoff timing, not physical grasp/release success.", "Candidate completion timing is conditioned on annotated macro entry; separately reported legal_sequence_results use causal observed entry gates.", "Shadow replay supplies recorded observations; commands do not generate the next observation.", "Source 92 has a truncated return; pick/place handoff scores do not claim a completed neutral-return cycle.", "The six validation sources also selected best ACT checkpoints, so they are validation, not an untouched ACT test.", "External recordings are unseen by the 60-source ACT policies, not by the separate 200-source training run.", "No dynamics, collision, or object-retention claim follows from this evaluation."],
        "selected_artifact_sha256": hashlib.sha256((args.output / "selected.json").read_bytes()).hexdigest(),
    }
    write_json(args.output / "report.json", report)
    with (args.output / "events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(all_events[0]))
        writer.writeheader()
        writer.writerows(all_events)
    with (args.output / "causal_events.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(causal_events[0]))
        writer.writeheader()
        writer.writerows(causal_events)
    print("SELECTED", json.dumps(selected), flush=True)
    print("VALIDATION", json.dumps(summaries["selected"]), flush=True)


if __name__ == "__main__":
    main()
