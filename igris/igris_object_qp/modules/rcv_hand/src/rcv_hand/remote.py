"""SSH transport for the robot-PC hand agent.

The external controller never opens ``/dev/igris_c_hand``.  It starts one
persistent ``ssh -T`` process and exchanges newline-delimited JSON-RPC
requests with ``rcv_hand.agent --stdio`` on the robot PC.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import math
import queue
import subprocess
import threading
from typing import Any, Sequence

from .device import (
    HandConnectionError,
    HandDeviceError,
    HandParameterError,
    HandReadbackError,
    HandRebootError,
    HandSafetyError,
    HandTransportError,
)


class HandRpcError(HandTransportError):
    """The robot-side hand agent rejected an RPC request."""


_ERROR_TYPES = {
    "HandConnectionError": HandConnectionError,
    "HandDeviceError": HandDeviceError,
    "HandParameterError": HandParameterError,
    "HandReadbackError": HandReadbackError,
    "HandRebootError": HandRebootError,
    "HandSafetyError": HandSafetyError,
    "HandTransportError": HandTransportError,
}

DEFAULT_REMOTE_PYTHONPATH = "/home/igrisc/rcv_hand/src"


def _as_ids(ids: Iterable[int] | int | None) -> list[int] | None:
    if ids is None:
        return None
    if isinstance(ids, int):
        return [ids]
    return [int(motor_id) for motor_id in ids]


class SshHandTransport:
    """Persistent SSH-backed transport implementing the hand bus contract."""

    def __init__(
        self,
        host: str = "igrisc@192.168.99.17",
        *,
        socket_path: str = "/tmp/igris-hand.sock",
        remote_command: Sequence[str] | None = None,
        ssh_options: Sequence[str] = (),
        request_timeout_s: float = 10.0,
        popen=subprocess.Popen,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise HandParameterError("host must be a non-empty string")
        if not isinstance(socket_path, str) or not socket_path.strip():
            raise HandParameterError("socket_path must be a non-empty string")
        if (
            type(request_timeout_s) not in (int, float)
            or not math.isfinite(float(request_timeout_s))
            or request_timeout_s <= 0
        ):
            raise HandParameterError("request_timeout_s must be positive")
        self.host = host
        self.socket_path = socket_path
        self.remote_command = tuple(
            remote_command
            if remote_command is not None
            else (
                "env",
                f"PYTHONPATH={DEFAULT_REMOTE_PYTHONPATH}",
                "/usr/bin/python3",
                "-m",
                "rcv_hand.agent",
                "--stdio",
                "--socket",
                socket_path,
            )
        )
        self.ssh_options = tuple(ssh_options)
        self.request_timeout_s = float(request_timeout_s)
        self._popen = popen
        self._process: Any | None = None
        self._responses: queue.Queue[str | BaseException] = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr_reader: threading.Thread | None = None
        self._stderr: queue.Queue[str] = queue.Queue()
        self._request_lock = threading.Lock()
        self._request_id = 0

    @property
    def is_open(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def connect(self) -> None:
        if self.is_open:
            return
        command = ["ssh", "-T", *self.ssh_options, self.host, *self.remote_command]
        try:
            process = self._popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            raise HandConnectionError(f"failed to start SSH hand agent: {exc}") from exc
        self._process = process
        self._responses = queue.Queue()
        self._stderr = queue.Queue()
        self._reader = threading.Thread(
            target=self._read_stdout,
            name="igris-hand-ssh-reader",
            daemon=True,
        )
        self._reader.start()
        self._stderr_reader = threading.Thread(
            target=self._read_stderr,
            name="igris-hand-ssh-stderr",
            daemon=True,
        )
        self._stderr_reader.start()
        try:
            # The handshake also verifies that handctl can reach the
            # robot-side Unix socket and that the daemon is already running.
            self._call("state", {})
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._request_lock:
            process, self._process = self._process, None
            if process is None:
                return
            try:
                if process.stdin is not None:
                    process.stdin.close()
            except Exception:
                pass
            try:
                process.terminate()
                process.wait(timeout=1.0)
            except Exception:
                try:
                    process.kill()
                except Exception:
                    pass
            for thread in (self._reader, self._stderr_reader):
                if thread is not None:
                    thread.join(timeout=0.5)
            self._reader = self._stderr_reader = None

    def _read_stdout(self) -> None:
        process = self._process
        responses = self._responses
        if process is None or process.stdout is None:
            return
        try:
            for line in process.stdout:
                responses.put(line)
            responses.put(EOFError("SSH hand agent closed stdout"))
        except BaseException as exc:
            responses.put(exc)

    def _read_stderr(self) -> None:
        process = self._process
        stderr = self._stderr
        if process is None or process.stderr is None:
            return
        try:
            for line in process.stderr:
                stderr.put(line.rstrip())
        except Exception:
            pass

    def _call(self, method: str, params: Mapping[str, Any]) -> Any:
        with self._request_lock:
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                raise HandConnectionError("SSH hand transport is not connected")
            self._request_id += 1
            request = {"id": self._request_id, "method": method, "params": dict(params)}
            try:
                process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as exc:
                raise HandTransportError(f"SSH hand agent write failed: {exc}") from exc
            try:
                response = self._responses.get(timeout=self.request_timeout_s)
            except queue.Empty as exc:
                detail = "; ".join(list(self._stderr.queue)[-3:])
                raise HandTransportError(
                    f"SSH hand agent response timeout for {method}"
                    + (f": {detail}" if detail else "")
                ) from exc
            if isinstance(response, BaseException):
                raise HandTransportError(
                    f"SSH hand agent stopped: {response}"
                ) from response
            try:
                decoded = json.loads(response)
            except json.JSONDecodeError as exc:
                raise HandTransportError(
                    f"invalid hand agent response: {response!r}"
                ) from exc
            if not isinstance(decoded, dict):
                raise HandTransportError(
                    f"hand agent response must be a JSON object: {response!r}"
                )
            if decoded.get("id") != self._request_id:
                raise HandTransportError(
                    f"hand agent response ID mismatch: expected={self._request_id}, "
                    f"observed={decoded.get('id')}"
                )
            if not decoded.get("ok", False):
                error = decoded.get("error", {})
                if not isinstance(error, dict):
                    error = {}
                error_type = error.get("type", "HandRpcError")
                error_cls = _ERROR_TYPES.get(error_type, HandRpcError)
                raise error_cls(error.get("message", "hand agent rejected request"))
            return self._normalise_result(method, decoded.get("result"))

    @staticmethod
    def _normalise_result(method: str, result: Any) -> Any:
        """Restore integer motor-map keys lost during JSON encoding."""

        del method  # Kept in the signature for transport-level call sites.

        def convert(value: Any) -> Any:
            if isinstance(value, list):
                return [convert(item) for item in value]
            if not isinstance(value, dict):
                return value
            converted: dict[Any, Any] = {}
            for key, item in value.items():
                # JSON object keys are strings.  The hand API uses integer
                # keys only for motor-ID maps; joint names and metadata remain
                # ordinary strings.
                normalized_key: Any = key
                if isinstance(key, str):
                    try:
                        candidate = int(key)
                    except ValueError:
                        pass
                    else:
                        if str(candidate) == key:
                            normalized_key = candidate
                converted[normalized_key] = convert(item)
            return converted

        return convert(result)

    @property
    def state(self) -> dict[str, Any]:
        return self._call("state", {})

    def torque(self, enabled: bool, ids: Iterable[int] | int | None = None):
        return self._call("torque", {"enabled": enabled, "ids": _as_ids(ids)})

    def operating_mode(self, mode: int, ids: Iterable[int] | int | None = None):
        return self._call("operating_mode", {"mode": mode, "ids": _as_ids(ids)})

    def current_limit(self, current_mA: int, ids: Iterable[int] | int | None = None):
        return self._call(
            "current_limit", {"current_mA": current_mA, "ids": _as_ids(ids)}
        )

    def position_p_gain(self, p_gain: int, ids: Iterable[int] | int | None = None):
        return self._call(
            "position_p_gain", {"p_gain": p_gain, "ids": _as_ids(ids)}
        )

    def goal_current(
        self,
        current_mA: int | Mapping[int, int],
        ids: Iterable[int] | int | None = None,
    ):
        return self._call(
            "goal_current", {"current_mA": current_mA, "ids": _as_ids(ids)}
        )

    def goal_position(
        self,
        position: int | Mapping[int, int],
        ids: Iterable[int] | int | None = None,
    ):
        return self._call("goal_position", {"position": position, "ids": _as_ids(ids)})

    def reboot(self, ids: Iterable[int] | int | None = None):
        return self._call("reboot", {"ids": _as_ids(ids)})

    def free(self, ids: Iterable[int] | int | None = None):
        return self._call("free", {"ids": _as_ids(ids)})

    def compliant(
        self,
        *,
        profile: str = "mcc",
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
        arming_current_mA: int = 20,
    ):
        return self._call(
            "compliant",
            {
                "profile": profile,
                "current_limit_mA": current_limit_mA,
                "goal_current_mA": goal_current_mA,
                "arming_current_mA": arming_current_mA,
            },
        )

    def hold(
        self,
        pose: Mapping[str, float] | None = None,
        *,
        position_p_gain: int | None = None,
        current_limit_mA: int | None = None,
        goal_current_mA: int | None = None,
    ):
        return self._call(
            "hold",
            {
                "pose": pose,
                "position_p_gain": position_p_gain,
                "current_limit_mA": current_limit_mA,
                "goal_current_mA": goal_current_mA,
            },
        )

    def default_pose(self):
        return self._call("default_pose", {})

    def save_default_pose(self, pose: Mapping[str, float] | None = None):
        return self._call("save_default", {"pose": pose})


__all__ = ["HandRpcError", "SshHandTransport"]
