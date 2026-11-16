from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from sensor_stack import ROOT, acquire_lock, commands_for, supervise


def make_child(tmp_path):
    script = tmp_path / "child.py"
    script.write_text('''
from pathlib import Path
import signal, sys, time
root, name, mode = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
def finish(signum, frame):
    (root / (name + '.stopped')).write_text(str(signum))
    raise SystemExit(0)
signal.signal(signal.SIGINT, signal.SIG_IGN if mode == 'ignore_int' else finish)
signal.signal(signal.SIGTERM, finish)
(root / (name + '.started')).write_text(str(__import__('os').getpid()))
if mode == 'fail':
    while not (root / 'peer.started').exists():
        time.sleep(.01)
    raise SystemExit(7)
while True:
    time.sleep(.01)
''')
    return lambda name, mode="wait": (name, [sys.executable, str(script), str(tmp_path), name, mode])


def wait_for(path, timeout=4):
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(.01)
    assert path.exists(), path


def test_child_failure_stops_peer_and_returns_failure_for_systemd_restart(tmp_path):
    child = make_child(tmp_path)
    assert supervise([child("broken", "fail"), child("peer")], threading.Event(),
                     duration=3, grace_seconds=1) == 1
    assert (tmp_path / "peer.stopped").read_text() == str(signal.SIGINT)


def test_duration_stops_both_children_and_allows_graceful_cleanup(tmp_path):
    child = make_child(tmp_path)
    assert supervise([child("capture"), child("sync")], threading.Event(),
                     duration=.3, grace_seconds=1) == 0
    for name in ("capture", "sync"):
        assert (tmp_path / (name + ".stopped")).read_text() == str(signal.SIGINT)


def test_unresponsive_child_escalates_after_grace_period(tmp_path):
    child = make_child(tmp_path)
    assert supervise([child("blocked", "ignore_int")], threading.Event(),
                     duration=.3, grace_seconds=.1) == 0
    assert (tmp_path / "blocked.stopped").read_text() == str(signal.SIGTERM)


def test_real_parent_sigterm_shuts_down_both_process_groups(tmp_path):
    child = make_child(tmp_path)
    commands = [child("capture"), child("sync")]
    # Use the actual CLI and its signal handlers, substituting only the child
    # executables and lock path so no physical sensor or DDS socket is opened.
    script = (
        "import sensor_stack as s, sensor_transport, pathlib; "
        "sensor_transport.configure_sender_transport = lambda: None; "
        f"s.commands_for = lambda args: {commands!r}; "
        "real_lock = s.acquire_lock; "
        f"s.acquire_lock = lambda path: real_lock(pathlib.Path({str(tmp_path / 'lock')!r})); "
        "raise SystemExit(s.main([]))"
    )
    parent = subprocess.Popen([sys.executable, "-c", script], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for(tmp_path / "capture.started")
        wait_for(tmp_path / "sync.started")
        parent.send_signal(signal.SIGTERM)
        output, errors = parent.communicate(timeout=4)
        assert parent.returncode == 0, output + errors
        for name in ("capture", "sync"):
            assert (tmp_path / (name + ".stopped")).read_text() == str(signal.SIGINT)
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()


def test_stack_lock_prevents_duplicate_launch_and_releases_on_close(tmp_path):
    path = tmp_path / "stack.lock"
    first = acquire_lock(path)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            acquire_lock(path)
    finally:
        first.close()
    acquire_lock(path).close()


def test_both_nodes_share_config_domain_and_recording_uses_unique_directories(tmp_path):
    args = SimpleNamespace(config=ROOT / "sensors.yaml", domain_id=17,
                           record_root=tmp_path / "bags", report=tmp_path / "timing.json", web=False)
    first, second = dict(commands_for(args)), dict(commands_for(args))
    assert set(first) == {"capture", "sync"}
    for command in first.values():
        assert command[command.index("--config") + 1] == str(args.config)
        assert command[command.index("--domain-id") + 1] == "17"
    assert first["sync"][-2] == "--record"
    assert first["sync"][-1] != second["sync"][-1]
    assert Path(first["sync"][-1]).parent == args.record_root
    assert not args.record_root.exists()  # The recorder owns directory creation.
    args.web = True
    args.record_root = None
    commands = dict(commands_for(args))
    assert "web" in commands and "--record" not in commands["sync"]
