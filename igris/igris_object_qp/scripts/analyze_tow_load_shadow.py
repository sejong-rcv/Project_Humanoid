#!/usr/bin/env python3
"""Offline, independent LowCmd interval review; never publishes commands."""

import argparse
from bisect import bisect_left
from collections import Counter
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


# Direct loading avoids package/control dependencies, regardless of __init__.
MODULE_PATH = Path(__file__).resolve().parents[1] / "src/igris_object_qp/tow_load_shadow.py"
_spec = importlib.util.spec_from_file_location("tow_load_shadow_offline", MODULE_PATH)
shadow = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = shadow
_spec.loader.exec_module(shadow)


class ReplayInputError(ValueError):
    pass


def at(values, index):
    return values[index] if isinstance(values, list) and len(values) > index else None


def clean(value):
    """JSON null denotes unknown/nonfinite, not invented zero."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not shadow.finite(value):
        return None
    return value


def write_json(target, value):
    target.write(json.dumps(clean(value), sort_keys=True, allow_nan=False) + "\n")


def load_recording(path, indices, max_records=None):
    """Stream raw JSONL; retain only selected axes, wrists and timing metadata.

    Cross-stream file interleaving is allowed. Nonincreasing reception times
    within a relevant stream abort the review rather than inventing an order.
    """
    states, commands, robotstates, health_records = [], [], [], []
    streams, last = Counter(), {}
    digest = hashlib.sha256()
    axes = sorted(set(indices) | shadow.COUPLED_INDICES)
    loads = {str(i): {channel: dict(finite_samples=0, invalid_samples=0,
                                  max_abs_tau_est=None)
                     for channel in ("joint", "motor")} for i in axes}
    lines = byte_count = 0
    exhausted = False
    with path.open("rb") as source:
        while max_records is None or lines < max_records:
            raw = source.readline()
            if not raw:
                exhausted = True
                break
            lines += 1
            byte_count += len(raw)
            digest.update(raw)
            try:
                record = json.loads(raw)
            except (ValueError, UnicodeError) as exc:
                raise ReplayInputError(f"line {lines}: invalid JSON: {exc}") from exc
            if (not isinstance(record, dict)
                    or record.get("schema") != "igris-observation-jsonl"
                    or type(record.get("schema_version")) is not int
                    or record["schema_version"] != 1):
                raise ReplayInputError(f"line {lines}: unknown input schema/version")
            kind = record.get("record_type")
            if kind == "health":
                if not isinstance(record.get("health"), dict):
                    raise ReplayInputError(f"line {lines}: unknown health structure")
                streams["health"] += 1
                # Recorder diagnostics are not command/state samples. Keep the
                # complete record, including nonzero loss/error counters.
                health_records.append(dict(line=lines, record=record))
                continue
            if kind == "metadata":
                streams["metadata"] += 1
                metadata = record.get("metadata", {})
                if not isinstance(metadata, dict):
                    raise ReplayInputError(f"line {lines}: unknown metadata structure")
                units = metadata.get("units", {})
                if not isinstance(units, dict):
                    raise ReplayInputError(f"line {lines}: unknown units structure")
                if units and any(units.get(k) != v for k, v in
                                 (("position", "rad"), ("torque", "Nm"))):
                    raise ReplayInputError(f"line {lines}: unsupported units")
                continue
            if kind != "sample" or not isinstance(record.get("stream"), str):
                raise ReplayInputError(f"line {lines}: unknown record structure")
            stream = record["stream"]
            streams[stream] += 1
            if stream not in ("lowstate", "lowcmd_in", "robotstate"):
                continue
            stamp = record.get("host_receive_monotonic_ns")
            written = record.get("host_write_monotonic_ns")
            if type(stamp) is not int or stamp < 0:
                raise ReplayInputError(f"line {lines}: missing/invalid host reception timestamp")
            if stream in last and stamp <= last[stream]:
                raise ReplayInputError(f"line {lines}: nonincreasing {stream} reception timestamp")
            if written is not None and (type(written) is not int or written < stamp):
                raise ReplayInputError(f"line {lines}: inconsistent host write/reception timestamps")
            last[stream] = stamp
            data = record.get("data")
            if not isinstance(data, dict):
                raise ReplayInputError(f"line {lines}: unknown data structure")
            item = dict(t=stamp, line=lines)
            if stream == "lowstate":
                extracted = {}
                for name in ("joint_states", "motor_states"):
                    entries = data.get(name)
                    if not isinstance(entries, list):
                        raise ReplayInputError(f"line {lines}: missing {name} array")
                    mapping = {}
                    for entry in entries:
                        if not isinstance(entry, dict) or type(entry.get("index")) is not int:
                            raise ReplayInputError(f"line {lines}: unknown {name} entry")
                        index = entry["index"]
                        if index in mapping:
                            raise ReplayInputError(f"line {lines}: duplicate {name} index {index}")
                        mapping[index] = entry
                    extracted[name] = {i: {k: mapping.get(i, {}).get(k)
                                          for k in ("q", "tau_est", "status_bits")}
                                       for i in axes}
                    channel = "joint" if name == "joint_states" else "motor"
                    for i in axes:
                        tau = extracted[name][i]["tau_est"]
                        stats = loads[str(i)][channel]
                        if shadow.finite(tau):
                            stats["finite_samples"] += 1
                            previous = stats["max_abs_tau_est"]
                            stats["max_abs_tau_est"] = max(abs(tau), previous or 0)
                        else:
                            stats["invalid_samples"] += 1
                item.update(joints=extracted["joint_states"], motors=extracted["motor_states"])
                states.append(item)
            elif stream == "lowcmd_in":
                command = data.get("command")
                if not isinstance(command, dict):
                    raise ReplayInputError(f"line {lines}: missing command object")
                for key in ("q", "kp", "kd", "dq", "tau", "motor_ids", "kinematic_modes"):
                    if key in command and not isinstance(command[key], list):
                        raise ReplayInputError(f"line {lines}: command {key} must be an array")
                header = record.get("source_header") or {}
                if not isinstance(header, dict):
                    raise ReplayInputError(f"line {lines}: unknown source_header structure")
                item.update(axes={i: {k: at(command.get(k), i)
                                     for k in ("q", "kp", "kd", "dq", "tau", "motor_ids")}
                                  for i in indices},
                            kinematic_modes=command.get("kinematic_modes"),
                            frame_id=header.get("frame_id"),
                            source_sequence=header.get("sequence"),
                            is_local_frame=record.get("is_local_frame"))
                commands.append(item)
            else:
                item.update(state=data.get("state"), environment=data.get("environment"))
                robotstates.append(item)
        if not exhausted:
            exhausted = source.peek(1) == b""
    if lines == 0:
        raise ReplayInputError("empty input: no schema or recorded commands")
    return dict(states=states, commands=commands, robotstates=robotstates,
                observed_loads=loads, recorder_health_records=health_records,
                provenance=dict(input=str(path.resolve()), input_sha256=digest.hexdigest(),
                                hash_scope="entire_file" if exhausted else "consumed_prefix",
                                bytes_hashed=byte_count, records_read=lines,
                                bounded_prefix=not exhausted, stream_counts=dict(streams)))


def interval_exclusion(previous, current, state, index):
    if previous is None:
        return "no_previous_recorded_command"
    if state is None:
        return "no_state_before_previous_command"
    if not previous["frame_id"] or not current["frame_id"]:
        return "command_source_unknown"
    if previous["frame_id"] != current["frame_id"]:
        return "command_source_changed"
    arm = 3 if index < 22 else 4
    if (at(previous["kinematic_modes"], arm) != 1
            or at(current["kinematic_modes"], arm) != 1):
        return "command_coordinate_mode_unassessed"
    prev, curr = previous["axes"][index], current["axes"][index]
    if prev["motor_ids"] != index or curr["motor_ids"] != index:
        return "command_index_mapping_unassessed"
    if any(not shadow.finite(c[field]) for c in (prev, curr)
           for field in ("kp", "kd", "dq", "tau")):
        return "invalid_command_fields"
    if any(prev[field] != curr[field] for field in ("kp", "kd", "dq", "tau")):
        return "other_command_fields_changed"
    if any(type(state[channel][index]["status_bits"]) is not int
           or state[channel][index]["status_bits"] != 0 for channel in ("joints", "motors")):
        return "state_status_invalid_or_unknown"
    return None


def replay(recording, indices, band, max_state_age_s, mode, output):
    """Evaluate recorded pairs, never feeding shadow results into later pairs."""
    states, commands = recording["states"], recording["commands"]
    state_times = [s["t"] for s in states]
    robotstates = recording["robotstates"]
    robot_times = [s["t"] for s in robotstates]
    reasons, exclusions, counts, timings, robot_modes = (Counter() for _ in range(5))
    gaps = {name: dict(count=0, min_s=None, max_s=None) for name in
            ("state_to_previous_command", "state_to_current_command", "command_interval")}

    def add_gap(name, seconds):
        if seconds is not None:
            stats = gaps[name]
            stats["count"] += 1
            stats["min_s"] = seconds if stats["min_s"] is None else min(stats["min_s"], seconds)
            stats["max_s"] = seconds if stats["max_s"] is None else max(stats["max_s"], seconds)

    previous = None
    for current in commands:
        chosen = bisect_left(state_times, previous["t"]) - 1 if previous else -1
        state = states[chosen] if chosen >= 0 else None
        latest = bisect_left(state_times, current["t"]) - 1
        age = (current["t"] - state["t"]) / 1e9 if state else None
        previous_gap = (previous["t"] - state["t"]) / 1e9 if state else None
        interval = (current["t"] - previous["t"]) / 1e9 if previous else None
        add_gap("state_to_previous_command", previous_gap)
        add_gap("state_to_current_command", age)
        add_gap("command_interval", interval)
        timing = ("no_previous_recorded_command" if previous is None else
                  "no_state_before_previous_command" if state is None else
                  "stale_state" if age > max_state_age_s else "causal_fresh_interval")
        timings[timing] += 1
        robot_index = bisect_left(robot_times, current["t"]) - 1
        robot = robotstates[robot_index] if robot_index >= 0 else None
        robot_modes[str(robot["state"] if robot else "unknown")] += 1
        decisions = []
        for index in indices:
            curr = current["axes"][index]
            prev = previous["axes"][index] if previous else {}
            joint = state["joints"][index] if state else {}
            result = shadow.assess_increment(
                prev.get("q"), curr.get("q"), joint.get("q"), joint.get("tau_est"), curr.get("kp"),
                band=band, state_age_s=age, max_state_age_s=max_state_age_s,
                coupling="serial_provisional", axis_index=index, mode=mode,
                invalid_reason=interval_exclusion(previous, current, state, index),
            )
            reasons[result.reason] += 1
            if not result.eligible:
                exclusions[result.reason] += 1
            counts["selected_axis_decisions"] += 1
            counts["assessed" if result.eligible else "unassessed"] += 1
            counts["unknown"] += int(result.unknown)
            counts["attenuated"] += int(result.eligible and result.scale < 1)
            decisions.append(dict(index=index, q_previous_recorded=prev.get("q"),
                                  q_candidate_recorded=curr.get("q"), q_measured=joint.get("q"),
                                  tau_est=joint.get("tau_est"), kp=curr.get("kp"), **asdict(result)))
        wrists = [dict(index=i, reason="coupled_pjs_unassessed", eligible=False, unknown=True,
                       joint_tau_est=state["joints"][i]["tau_est"] if state else None,
                       motor_tau_est=state["motors"][i]["tau_est"] if state else None)
                  for i in sorted(shadow.COUPLED_INDICES)]
        write_json(output, dict(
            command_line=current["line"], previous_command_line=previous["line"] if previous else None,
            command_receive_ns=current["t"], previous_command_receive_ns=previous["t"] if previous else None,
            selected_state_line=state["line"] if state else None,
            selected_state_receive_ns=state["t"] if state else None,
            latest_state_before_current_ns=states[latest]["t"] if latest >= 0 else None,
            state_to_previous_command_s=previous_gap, state_to_current_command_s=age,
            command_interval_s=interval, timing=timing, mode_review=mode,
            robotstate_observation=robot, ownership="unverified_lowcmd_in_request",
            source_frame_id=current["frame_id"], source_sequence=current["source_sequence"],
            is_local_frame=current["is_local_frame"], decisions=decisions,
            coupled_wrist_load_observations=wrists,
        ))
        previous = current
    return dict(
        counts={key: counts[key] for key in ("selected_axis_decisions", "assessed", "unassessed", "unknown", "attenuated")},
        command_count=len(commands), recorded_interval_count=max(0, len(commands) - 1),
        timing_counts={key: timings[key] for key in ("no_previous_recorded_command",
                       "no_state_before_previous_command", "stale_state", "causal_fresh_interval")},
        reason_counts=dict(reasons), exclusion_reason_counts=dict(exclusions), timing_gaps=gaps,
        observed_robotstate_counts=dict(robot_modes), observed_loads=recording["observed_loads"],
        recorder_health_records=recording["recorder_health_records"],
        coupled_indices_unassessed=sorted(shadow.COUPLED_INDICES),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True, help="must not already exist")
    parser.add_argument("--indices", type=int, nargs="+", required=True, help="selected serial arm indices")
    parser.add_argument("--exploratory-onset-nm", type=float, required=True)
    parser.add_argument("--exploratory-full-nm", type=float, required=True)
    parser.add_argument("--max-state-age-ms", type=float, required=True, help="exploratory freshness exclusion")
    parser.add_argument("--mode-review", choices=("unknown", "assumed_tow3_command_review", "non_tow3"), default="unknown")
    parser.add_argument("--max-records", type=int, help="optional positive raw-line bound, including metadata")
    args = parser.parse_args(argv)
    try:
        band = shadow.ExploratoryBand(args.exploratory_onset_nm, args.exploratory_full_nm)
        if (not args.indices or len(set(args.indices)) != len(args.indices)
                or not set(args.indices) <= shadow.SERIAL_INDICES):
            raise ValueError("indices must be unique serial indices 15..19 or 22..26; PJS wrists are observations only")
        if not shadow.finite(args.max_state_age_ms) or args.max_state_age_ms <= 0:
            raise ValueError("max-state-age-ms must be finite and positive")
        if args.max_records is not None and args.max_records <= 0:
            raise ValueError("max-records must be positive")
    except ValueError as exc:
        parser.error(str(exc))
    # Exclusive creation prevents overwriting prior evidence or input data.
    try:
        args.output_dir.mkdir(parents=False, exist_ok=False)
    except OSError as exc:
        parser.error(f"cannot create new output directory: {exc}")
    summary = dict(
        status="complete", options={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        implementation=dict(module=str(MODULE_PATH), module_sha256=hashlib.sha256(MODULE_PATH.read_bytes()).hexdigest(),
                            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),
        limitations=[
            "OFFLINE SHADOW ONLY: no actuator output, QP or live integration.",
            "All load bands and freshness thresholds are exploratory, not certified safe ratings.",
            "LowCmd source is lowcmd_in reception: no publish/apply time or command authority proof.",
            "Join is recorder-observer reception-order causal only; causality to producer publication or hardware application is not proven.",
            "Recorder health records retain all reported counters; completion of review does not establish loss-free recording.",
            "Mode review is unknown or an explicit assumption; robotstate is not proof of TOW3 ownership.",
            "Serial kp*delta is a provisional direction proxy, not physical torque prediction or reduction evidence.",
            "PJS wrist joint and motor loads are separate observations, with no coupling direction claim.",
            "Each interval uses previous RECORDED reference; shadow outputs are never accumulated.",
            "High-load constant references retain their support error and are not relieved.",
        ],
        timing_policy="recorder-observer reception order only: latest LowState reception strictly before PREVIOUS LowCmd reception; no fallback; age measured at current reception",
        source_timestamps="not used to infer hardware apply time",
        denominator="one selected-axis decision per recorded lowcmd_in, including first/unmatched/invalid cases",
        observed_load_units="Nm as declared by input schema; raw finite observations include unassessed/stale/status-invalid samples",
    )
    exit_code = 0
    try:
        recording = load_recording(args.recording, args.indices, args.max_records)
        summary["provenance"] = recording["provenance"]
        with (args.output_dir / "decisions.jsonl").open("x") as output:
            summary.update(replay(recording, args.indices, band, args.max_state_age_ms / 1000,
                                  args.mode_review, output))
    except (ReplayInputError, OSError) as exc:
        summary.update(status="aborted", error=str(exc))
        exit_code = 2
    with (args.output_dir / "summary.json").open("x") as output:
        write_json(output, summary)
    print(json.dumps(clean(summary), sort_keys=True, allow_nan=False))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
