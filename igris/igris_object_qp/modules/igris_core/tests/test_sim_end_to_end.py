"""Deterministic, SDK-neutral simulator smoke evidence."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tomllib

from igris_core import DeterministicMitTransport, ManufacturerSimBackend, Robot
from igris_core.core.config import load_config
from igris_core.io.recording import JsonlRecorder, recording_identity_metadata


CONFIG_DIR = Path(__file__).resolve().parents[1] / "profiles"
SIM_CONFIG = CONFIG_DIR / "ig17.sim.toml"
SIMULATED_EVIDENCE = "deterministic_in_memory_simulation"


@dataclass(frozen=True)
class SimulationRunSummary:
    final_q: tuple[float, ...]
    lowcmd_count: int
    manifest_sha256: str


def _manifest_sha256_status(config_path: Path) -> str:
    lock_path = config_path.with_name("manufacturer_sim.lock.toml")
    with lock_path.open("rb") as stream:
        lock = tomllib.load(stream)
    status = lock.get("local", {}).get("sha256_status")
    if not isinstance(status, str) or not status:
        raise RuntimeError("manufacturer simulator lock has no SHA256 status")
    return status


def _read_records(record_path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in record_path.read_text(encoding="utf-8").splitlines()
    ]


def _finite_axis_vector(value: object) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 31
        and all(
            type(item) in (int, float) and math.isfinite(float(item))
            for item in value
        )
    )


def execute_sim_shoulder(
    config_path: Path, record_path: Path, seed: int
) -> SimulationRunSummary:
    """Run and record a small shoulder round trip using only in-memory dynamics."""

    config_path = Path(config_path)
    record_path = Path(record_path)
    loaded = load_config(config_path)
    if loaded["execution"] != {
        "profile": "sim",
        "backend": "manufacturer_sim",
    }:
        raise ValueError("smoke test requires the manufacturer simulator profile")

    simulator = loaded["simulator"]
    timestep = simulator["fixed_timestep_s"]
    manifest_sha256 = _manifest_sha256_status(config_path)
    metadata = recording_identity_metadata(
        loaded,
        manifest_sha256=manifest_sha256,
    )
    metadata.update(
        seed=seed,
        evidence_scope=SIMULATED_EVIDENCE,
        simulated=True,
        manufacturer_runtime=False,
        physical_validation=False,
    )

    transport = DeterministicMitTransport(
        fixed_timestep_s=timestep,
        seed=seed,
    )
    backend = ManufacturerSimBackend(
        transport=transport,
        config={**simulator, "seed": seed},
    )
    recorder = JsonlRecorder(record_path, metadata=metadata)
    original_publish = backend.publish
    lowcmd_count = 0
    final_state: dict | None = None

    def publish_and_record(command) -> None:
        nonlocal lowcmd_count
        original_publish(command)
        state = backend.snapshot()
        accepted = recorder.record(
            {
                "record_type": "sample",
                "stream": "simulated_lowcmd_lowstate",
                "sequence": lowcmd_count,
                "data": {
                    "lowcmd": {
                        name: list(command[name])
                        for name in ("q", "dq", "tau")
                    },
                    "lowstate": {
                        name: list(state[name])
                        for name in ("q", "dq", "tau")
                    },
                },
            }
        )
        if not accepted:
            raise RuntimeError("deterministic smoke record lost a sample")
        lowcmd_count += 1

    # Instrument only this explicitly injected backend instance. The simulator
    # runtime remains unchanged and no DDS/vendor constructor is reachable.
    backend.publish = publish_and_record  # type: ignore[method-assign]
    try:
        with Robot(
            config=config_path,
            backend=backend,
            minimum_motion_duration_s=0.05,
        ) as robot:
            robot.initialize()
            robot.prepare(mode="low")
            with robot.motion(
                safety="none",
                tracking_error_gate=False,
            ) as motion:
                motion.move_by(
                    {"left_shoulder_pitch": -0.01},
                    duration=0.05,
                )
                motion.return_to_start(duration=0.05)
        final_state = backend.snapshot()
        accepted = recorder.record(
            {
                "record_type": "summary",
                "evidence_scope": SIMULATED_EVIDENCE,
                "lowcmd_count": lowcmd_count,
                "final_q": list(final_state["q"]),
                "hold_mode": final_state["mode"],
            }
        )
        if not accepted:
            raise RuntimeError("deterministic smoke record lost its summary")
    finally:
        recorder.close()

    assert final_state is not None
    if final_state["mode"] != "STOP" or final_state["other_writer"]:
        raise RuntimeError("simulator smoke did not finish in Hold/STOP")

    records = _read_records(record_path)
    metadata_records = [
        record for record in records if record.get("record_type") == "metadata"
    ]
    samples = [
        record for record in records if record.get("record_type") == "sample"
    ]
    if len(metadata_records) != 1 or metadata_records[0].get("metadata") != metadata:
        raise RuntimeError("simulator smoke identity metadata is incomplete")
    if len(samples) != lowcmd_count or lowcmd_count <= 0:
        raise RuntimeError("simulator smoke has no complete LowCmd sequence")
    if [record.get("sequence") for record in samples] != list(range(lowcmd_count)):
        raise RuntimeError("simulator smoke LowCmd sequence is not contiguous")
    for sample in samples:
        data = sample.get("data", {})
        for stream in ("lowcmd", "lowstate"):
            values = data.get(stream, {})
            if any(
                not _finite_axis_vector(values.get(name))
                for name in ("q", "dq", "tau")
            ):
                raise RuntimeError(
                    f"simulator smoke {stream} must contain finite q/dq/tau"
                )

    final_q = tuple(float(value) for value in final_state["q"])
    if len(final_q) != 31 or any(not math.isfinite(value) for value in final_q):
        raise RuntimeError("simulator smoke final_q must contain 31 finite values")
    if samples[-1]["data"]["lowstate"]["q"] != list(final_q):
        raise RuntimeError("recorded final LowState does not match the simulator")
    return SimulationRunSummary(
        final_q=final_q,
        lowcmd_count=lowcmd_count,
        manifest_sha256=manifest_sha256,
    )


def _deterministic_samples(record_path: Path) -> list[dict]:
    return [
        {
            "sequence": record["sequence"],
            "lowcmd": record["data"]["lowcmd"],
            "lowstate": record["data"]["lowstate"],
        }
        for record in _read_records(record_path)
        if record.get("record_type") == "sample"
    ]


def test_same_seed_reproduces_command_and_lowstate_sequences(tmp_path: Path) -> None:
    first_path = tmp_path / "first.jsonl"
    second_path = tmp_path / "second.jsonl"

    first = execute_sim_shoulder(SIM_CONFIG, first_path, seed=17)
    second = execute_sim_shoulder(SIM_CONFIG, second_path, seed=17)

    assert first == second
    assert len(first.final_q) == 31
    assert all(math.isfinite(value) for value in first.final_q)
    assert first.lowcmd_count > 0
    assert first.manifest_sha256 == "unavailable"
    assert _deterministic_samples(first_path) == _deterministic_samples(second_path)

    metadata = _read_records(first_path)[0]["metadata"]
    assert metadata["profile"] == "sim"
    assert metadata["backend"] == "manufacturer_sim"
    assert metadata["seed"] == 17
    assert metadata["fixed_timestep_s"] == 0.001
    assert metadata["evidence_scope"] == SIMULATED_EVIDENCE
    assert metadata["simulated"] is True
    assert metadata["manufacturer_runtime"] is False
    assert metadata["physical_validation"] is False
