import os
from pathlib import Path
import subprocess


def test_start_script_launches_and_cleans_pyroki_worker(tmp_path):
    calls = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    fake.write_text(
        """#!/usr/bin/env bash
set -u
printf '%s\\n' "$*" >> "$CALL_LOG"
if [[ "$1" == "pyroki-worker" || "$1" == "relay" ]]; then
  trap 'exit 0' TERM INT
  while true; do sleep 0.05; done
fi
if [[ "$1" == "wait" && "$2" == "relay" ]]; then
  until grep -q '^relay dual-sim' "$CALL_LOG" 2>/dev/null; do sleep 0.01; done
  exit 17
fi
exit 0
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "start_dual_sim.sh"
    env = os.environ.copy()
    env["SIMCTL_BIN"] = str(fake)
    env["CALL_LOG"] = str(calls)

    result = subprocess.run(
        [str(script), "192.168.99.31"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5.0,
    )

    observed = calls.read_text(encoding="utf-8").splitlines()
    assert result.returncode == 17
    assert observed[:4] == [
        "up validation",
        "up target",
        "wait validation",
        "wait target",
    ]
    assert "pyroki-worker" in observed
    assert "relay dual-sim --tow3-ip 192.168.99.31" in observed
    assert observed[-2:] == ["down target", "down validation"]
