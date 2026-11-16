from __future__ import annotations

import json
from queue import Queue

from igris_core import HandConnectionError, HandTransportError, SshHandTransport


class _Pipe:
    _END = object()

    def __init__(self):
        self._queue: Queue[object] = Queue()

    def put(self, value: str):
        self._queue.put(value)

    def close(self):
        self._queue.put(self._END)

    def __iter__(self):
        while True:
            value = self._queue.get()
            if value is self._END:
                return
            yield value


class _FakeProcess:
    def __init__(self):
        self.stdout = _Pipe()
        self.stderr = _Pipe()
        self.stdin = self._Stdin(self)
        self.returncode = None

    class _Stdin:
        def __init__(self, process):
            self.process = process
            self.closed = False

        def write(self, text: str):
            request = json.loads(text)
            method = request["method"]
            if method == "state":
                result = {
                    "connected": True,
                    "motor_ids": [1, 2],
                    "motors": {
                        "1": {"id": 1, "torque_enabled": False},
                        "2": {"id": 2, "torque_enabled": False},
                    },
                    "hardware_error_ids": [],
                }
            elif method == "torque":
                ids = request["params"]["ids"] or [1, 2]
                result = {str(motor_id): request["params"]["enabled"] for motor_id in ids}
            else:
                result = request["params"]
            self.process.stdout.put(
                json.dumps({"id": request["id"], "ok": True, "result": result}) + "\n"
            )
            return len(text)

        def flush(self):
            return None

        def close(self):
            self.closed = True

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = 0
        self.stdout.close()
        self.stderr.close()

    def wait(self, timeout=None):
        return self.returncode

    def kill(self):
        self.returncode = -9
        self.stdout.close()
        self.stderr.close()


def test_ssh_transport_handshake_and_integer_key_normalisation():
    processes = []

    def popen(command, **kwargs):
        process = _FakeProcess()
        processes.append((command, kwargs, process))
        return process

    transport = SshHandTransport(
        host="igrisc@192.168.99.17",
        socket_path="/tmp/test-hand.sock",
        popen=popen,
    )
    transport.connect()

    assert processes[0][0] == [
        "ssh",
        "-T",
        "igrisc@192.168.99.17",
        "env",
        "PYTHONPATH=/home/igrisc/igris_core",
        "/usr/bin/python3",
        "-m",
        "igris_core.hand.agent",
        "--stdio",
        "--socket",
        "/tmp/test-hand.sock",
    ]
    assert transport.state["motors"][1]["id"] == 1
    assert transport.torque(True, ids=[1, 2]) == {1: True, 2: True}

    transport.close()
    assert processes[0][2].returncode == 0


def test_ssh_transport_surfaces_start_failure():
    def popen(*args, **kwargs):
        raise OSError("ssh missing")

    transport = SshHandTransport(popen=popen)

    try:
        transport.connect()
    except HandConnectionError as exc:
        assert "start SSH" in str(exc)
    else:  # pragma: no cover - assertion makes the failure explicit
        raise AssertionError("connect() unexpectedly succeeded")


def test_ssh_transport_reports_remote_eof():
    process = _FakeProcess()

    def popen(*args, **kwargs):
        process.stdout.close()
        return process

    transport = SshHandTransport(popen=popen, request_timeout_s=0.2)
    try:
        transport.connect()
    except HandTransportError as exc:
        assert "stopped" in str(exc) or "closed stdout" in str(exc)
    else:  # pragma: no cover - assertion makes the failure explicit
        raise AssertionError("connect() unexpectedly succeeded")
