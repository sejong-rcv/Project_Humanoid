import os
from pathlib import Path
import signal
import subprocess
import time


SCRIPT = Path(__file__).resolve().parents[2] / "start_dual_sim.sh"


def _fake_simctl(tmp_path: Path, *, fail_low_walk: bool = False) -> tuple[Path, Path]:
    log = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    low_walk_result = "exit 1" if fail_low_walk else ":"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == 'wait relay' ]]; then "
        "until grep -q '^relay dual-sim' \"$SIMCTL_TEST_LOG\" 2>/dev/null; do sleep 0.01; done; fi\n"
        "printf '%s\\n' \"$*\" >> \"$SIMCTL_TEST_LOG\"\n"
        "if [[ \"$*\" == 'mode target low-walk' ]]; then " + low_walk_result + "; fi\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    return fake, log


def _run(script: Path, fake: Path, log: Path):
    env = os.environ.copy()
    env["SIMCTL_BIN"] = str(fake)
    env["SIMCTL_TEST_LOG"] = str(log)
    return subprocess.run(
        ["bash", str(script), "192.168.99.31"],
        check=False,
        capture_output=True,
        text=True,
        env=env,
        timeout=5,
    )


def test_one_command_starts_in_order_and_always_stops_all(tmp_path):
    fake, log = _fake_simctl(tmp_path)

    result = _run(SCRIPT, fake, log)

    assert result.returncode == 0
    observed = log.read_text(encoding="utf-8").splitlines()
    assert observed[:4] == [
        "up validation",
        "up target",
        "wait validation",
        "wait target",
    ]
    assert set(observed[4:6]) == {
        "pyroki-worker",
        "relay dual-sim --tow3-ip 192.168.99.31",
    }
    assert observed[6:] == [
        "wait relay",
        "mode target low-walk",
        "down target",
        "down validation",
    ]


def test_low_walk_rejection_stops_everything_without_fallback(tmp_path):
    fake, log = _fake_simctl(tmp_path, fail_low_walk=True)

    result = _run(SCRIPT, fake, log)

    assert result.returncode != 0
    observed = log.read_text(encoding="utf-8").splitlines()
    assert observed[:4] == [
        "up validation",
        "up target",
        "wait validation",
        "wait target",
    ]
    assert set(observed[4:6]) == {
        "pyroki-worker",
        "relay dual-sim --tow3-ip 192.168.99.31",
    }
    assert observed[6:] == [
        "wait relay",
        "mode target low-walk",
        "down target",
        "down validation",
    ]


def test_interrupt_stops_relay_target_and_validation(tmp_path):
    log = tmp_path / "calls.log"
    fake = tmp_path / "simctl-fake"
    fake.write_text(
        "#!/usr/bin/env bash\n"
        "printf '%s\\n' \"$*\" >> \"$SIMCTL_TEST_LOG\"\n"
        "if [[ \"$1\" == 'relay' ]]; then trap 'exit 0' TERM; while :; do sleep 0.1; done; fi\n",
        encoding="utf-8",
    )
    fake.chmod(0o755)
    env = os.environ.copy()
    env["SIMCTL_BIN"] = str(fake)
    env["SIMCTL_TEST_LOG"] = str(log)
    process = subprocess.Popen(
        ["bash", str(SCRIPT), "192.168.99.31"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if log.exists() and "relay dual-sim" in log.read_text(encoding="utf-8"):
            break
        time.sleep(0.02)
    else:
        process.kill()
        raise AssertionError("relay did not start")

    process.send_signal(signal.SIGINT)
    process.communicate(timeout=3)

    assert process.returncode == 130
    assert log.read_text(encoding="utf-8").splitlines()[-2:] == [
        "down target",
        "down validation",
    ]
