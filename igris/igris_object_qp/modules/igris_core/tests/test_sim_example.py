import json
from pathlib import Path

import pytest

from examples import shoulder
from igris_core.io.recording import JsonlRecorder, SCHEMA_NAME, SCHEMA_VERSION


CONFIG_DIR = Path(__file__).resolve().parents[1] / "profiles"


class FakeMotion:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        self.events.append("motion_enter")
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.events.append("motion_exit")
        return False

    def move_by(self, changes, **kwargs):
        self.events.append(("move_by", changes, kwargs))

    def wait(self, duration):
        self.events.append(("wait", duration))

    def return_to_start(self, **kwargs):
        self.events.append(("return_to_start", kwargs))


def fake_robot_type(events, captured):
    class FakeRobot:
        def __init__(self, **kwargs):
            captured.update(kwargs)
            events.append("construct")

        def __enter__(self):
            events.append("enter")
            return self

        def __exit__(self, exc_type, exc, traceback):
            events.append("exit")
            return False

        def status(self):
            events.append("status")
            return {"profile": "sim", "backend_kind": "manufacturer_sim"}

        def initialize(self):
            events.append("initialize")

        def prepare(self, **kwargs):
            events.append(("prepare", kwargs))

        def motion(self):
            events.append("motion")
            return FakeMotion(events)

    return FakeRobot


def test_main_argv_defaults_to_read_only(monkeypatch, capsys):
    events = []
    captured = {}
    monkeypatch.setattr(shoulder, "Robot", fake_robot_type(events, captured))
    config = str(CONFIG_DIR / "ig17.sim.toml")

    assert shoulder.main(["--config", config]) == 0

    assert events == ["construct", "enter", "status", "exit"]
    assert captured["config"] == config
    assert captured["record_path"] is None
    assert captured["record_metadata"]["profile"] == "sim"
    assert captured["record_metadata"]["backend"] == "manufacturer_sim"
    assert captured["record_metadata"]["read_only"] is True
    assert json.loads(capsys.readouterr().out)["profile"] == "sim"


def test_execute_runs_existing_bounded_left_shoulder_path(monkeypatch):
    events = []
    captured = {}
    monkeypatch.setattr(shoulder, "Robot", fake_robot_type(events, captured))

    assert shoulder.main(
        ["--config", str(CONFIG_DIR / "ig17.sim.toml"), "--execute"]
    ) == 0

    assert events[:5] == [
        "construct",
        "enter",
        "status",
        "initialize",
        ("prepare", {"mode": "low"}),
    ]
    move = next(event for event in events if isinstance(event, tuple) and event[0] == "move_by")
    assert move == (
        "move_by",
        {"left_shoulder_pitch": -10.0},
        {"unit": "deg", "duration": 3},
    )
    assert ("wait", 1) in events
    assert ("return_to_start", {"duration": 3}) in events
    assert captured["record_metadata"]["read_only"] is False


def test_both_arms_adds_right_shoulder_without_changing_bound(monkeypatch):
    events = []
    monkeypatch.setattr(shoulder, "Robot", fake_robot_type(events, {}))

    assert shoulder.main(
        [
            "--config",
            str(CONFIG_DIR / "ig17.sim.toml"),
            "--execute",
            "--both-arms",
            "--delta-deg",
            "-4.5",
        ]
    ) == 0

    move = next(event for event in events if isinstance(event, tuple) and event[0] == "move_by")
    assert move[1] == {
        "left_shoulder_pitch": -4.5,
        "right_shoulder_pitch": -4.5,
    }
    assert move[2] == {"unit": "deg", "duration": 3}


@pytest.mark.parametrize(
    ("config_name", "requested_profile"),
    [("ig17.hardware.toml", "sim"), ("ig17.sim.toml", "real")],
)
def test_profile_mismatch_is_rejected_before_robot_construction(
    monkeypatch, config_name, requested_profile
):
    def unexpected_robot(**kwargs):
        raise AssertionError("Robot must not be constructed for a profile mismatch")

    monkeypatch.setattr(shoulder, "Robot", unexpected_robot)
    with pytest.raises(SystemExit) as exc_info:
        shoulder.main(
            [
                "--config",
                str(CONFIG_DIR / config_name),
                "--profile",
                requested_profile,
            ]
        )
    assert exc_info.value.code == 2


def test_recording_keeps_plain_simulator_identity_metadata(
    monkeypatch, tmp_path
):
    events = []
    captured = {}

    class RecordingRobot(fake_robot_type(events, captured)):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.recorder = JsonlRecorder(
                kwargs["record_path"], metadata=kwargs["record_metadata"]
            )

        def __exit__(self, exc_type, exc, traceback):
            self.recorder.close()
            return super().__exit__(exc_type, exc, traceback)

    sim_config = (CONFIG_DIR / "ig17.sim.toml").read_text(encoding="utf-8")
    sim_config = sim_config.replace(
        "seed = 0", 'seed = 0\nsimulator_version = "sim-test-1"', 1
    )
    config_path = tmp_path / "profile.sim.toml"
    config_path.write_text(sim_config, encoding="utf-8")
    record_path = tmp_path / "shoulder.jsonl"
    manifest_sha256 = "a" * 64
    monkeypatch.setattr(shoulder, "Robot", RecordingRobot)

    assert shoulder.main(
        [
            "--config",
            str(config_path),
            "--profile",
            "sim",
            "--record-path",
            str(record_path),
            "--manifest-sha256",
            manifest_sha256,
        ]
    ) == 0

    first = json.loads(record_path.read_text(encoding="utf-8").splitlines()[0])
    assert first["schema"] == SCHEMA_NAME
    assert first["schema_version"] == SCHEMA_VERSION
    assert first["metadata"] == {
        "profile": "sim",
        "backend": "manufacturer_sim",
        "simulator_version": "sim-test-1",
        "fixed_timestep_s": 0.001,
        "seed": 0,
        "manifest_sha256": manifest_sha256,
        "example": "shoulder",
        "read_only": True,
    }
    json.dumps(first["metadata"], allow_nan=False)
