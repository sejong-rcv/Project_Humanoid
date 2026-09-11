import os
from pathlib import Path
import signal
import subprocess
import time

import pytest


def test_single_sim_script_waits_for_pyroki_and_uses_relay_mode(tmp_path):
    calls = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    fake.write_text(
        """#!/usr/bin/env bash
set -u
if [[ "$1" == "watch-gui" ]]; then
  until grep -q '^relay relay' "$CALL_LOG" 2>/dev/null; do sleep 0.01; done
  printf '%s\\n' "$*" >> "$CALL_LOG"
  exit 17
fi
printf '%s\\n' "$*" >> "$CALL_LOG"
if [[ "$1" == "relay" ]]; then
  trap 'exit 0' TERM INT
  while true; do sleep 0.05; done
fi
if [[ "$1" == "wait" && "$2" == "pyroki" ]]; then
  until grep -q '^pyroki-up' "$CALL_LOG" 2>/dev/null; do sleep 0.01; done
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "start_single_sim.sh"
    env = os.environ.copy()
    env["SIMCTL_BIN"] = str(fake)
    env["CALL_LOG"] = str(calls)

    result = subprocess.run(
        [str(script), "192.168.99.25"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5.0,
    )

    observed = calls.read_text(encoding="utf-8").splitlines()
    assert result.returncode == 17
    assert observed[:7] == [
        "up target --tow3-ip 192.168.99.25",
        "wait target",
        "mode target low-walk",
        "runtime-up --tow3-ip 192.168.99.25",
        "pyroki-up",
        "wait pyroki",
        "relay relay --tow3-ip 192.168.99.25",
    ]
    assert "pyroki-worker" not in observed
    assert "wait relay" not in observed
    assert observed[-2:] == ["down target", "down validation"]


def test_single_sim_script_stops_everything_when_mujoco_gui_closes(tmp_path):
    calls = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    fake.write_text(
        """#!/usr/bin/env bash
set -u
printf '%s\n' "$*" >> "$CALL_LOG"
if [[ "$1" == "relay" ]]; then
  trap 'exit 0' TERM INT
  while true; do sleep 0.05; done
fi
if [[ "$1" == "wait" ]]; then
  exit 0
fi
if [[ "$1" == "watch-gui" ]]; then
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "start_single_sim.sh"
    env = os.environ.copy()
    env["SIMCTL_BIN"] = str(fake)
    env["CALL_LOG"] = str(calls)

    result = subprocess.run(
        [str(script), "192.168.99.25"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5.0,
    )

    observed = calls.read_text(encoding="utf-8").splitlines()
    assert result.returncode == 0
    assert "mode target low-walk" in observed
    assert "watch-gui" in observed
    assert observed[-2:] == ["down target", "down validation"]


def test_single_sim_script_never_launches_a_host_pyroki_worker(tmp_path):
    calls = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    fake.write_text(
        """#!/usr/bin/env bash
set -u
printf '%s\n' "$*" >> "$CALL_LOG"
if [[ "$1" == "relay" ]]; then
  trap 'exit 0' TERM INT
  while true; do sleep 0.05; done
fi
if [[ "$1" == "wait" || "$1" == "watch-gui" ]]; then
  exit 0
fi
exit 0
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "start_single_sim.sh"
    env = os.environ.copy()
    env.update({"SIMCTL_BIN": str(fake), "CALL_LOG": str(calls)})

    result = subprocess.run(
        [str(script), "192.168.99.25"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5.0,
    )

    assert result.returncode == 0
    assert "pyroki-worker" not in calls.read_text(encoding="utf-8").splitlines()
