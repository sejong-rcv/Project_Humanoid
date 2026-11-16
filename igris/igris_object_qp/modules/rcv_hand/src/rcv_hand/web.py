"""Local web dashboard for the standalone RCV hand controller.

The server binds to loopback by default. It uses SSH from an operator PC, or
the existing daemon's Unix socket when running on the robot PC. The web
process never opens the serial device.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Callable, Mapping
import json
import math
import os
import subprocess
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from typing import Any
from urllib.parse import urlparse

from .controller import DEFAULT_HAND_JOINTS, HandController
from .device import HandParameterError, HandReadbackError, HandSafetyError


DEFAULT_WEB_HOST = "igrisc@192.168.99.17"
DEFAULT_WEB_BIND = "127.0.0.1"
DEFAULT_WEB_PORT = 8765
WEB_ROOT = Path(__file__).parent
MANUAL_RIGHT_MCP_MIN_DEG = -180.0
MANUAL_RIGHT_MCP_MAX_DEG = 180.0
# The low-level controller's ``DEFAULT_MCP_AXIS_SIGNS`` describes the URDF
# joint convention used by the torque estimator.  It is not the command sign
# for this robot's current GUI mounting.  The assembled hand accepts the
# physical MCP sign directly, including signed (negative) Goal Position.
MANUAL_MCP_COMMAND_SIGNS = {"left_mcp": 1, "right_mcp": 1}
STATIC_FILES = {
    "index.html": "web_index.html",
    "app.js": "web_app.js",
    "style.css": "web_style.css",
}

ACTION_LABELS = {
    "init_pose": "저장된 자세 불러오기 (Torque ON)",
    "free": "Torque OFF",
    "hold": "Hold",
    "save_pose": "현재 자세 저장",
    "save_pose_and_hold": "현재 자세 저장 + Hold",
}


def load_saved_pose(host: str) -> dict[str, float]:
    """Read the robot user's persisted pose only; never open a motor bus.

    This intentionally does not use default_pose RPC, which can return an
    in-memory/config fallback when the saved file is absent.
    """
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", "--", host,
         'cat -- "$HOME/.config/rcv_hand/default_pose.json"'],
        capture_output=True, text=True, timeout=10, check=True,
    )
    return _parse_saved_pose(result.stdout)


def load_local_saved_pose(_host: str) -> dict[str, float]:
    return _parse_saved_pose(
        (Path.home() / ".config/rcv_hand/default_pose.json").read_text(encoding="utf-8")
    )


def _parse_saved_pose(raw: str) -> dict[str, float]:
    payload = json.loads(raw)
    if (not isinstance(payload, dict) or payload.get("version") != 1
            or payload.get("counts_per_rev") != 4096):
        raise HandParameterError("saved pose has unsupported format or encoder scale")
    pose = payload.get("pose_deg")
    if not isinstance(pose, dict) or set(pose) != set(DEFAULT_HAND_JOINTS):
        raise HandParameterError("saved pose must contain all six named hand joints")
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in pose.values()):
        raise HandParameterError("saved pose angles must be finite degrees")
    return {name: float(value) for name, value in pose.items()}


def _local_controller(*, host: str, socket_path: str) -> HandController:
    from .local import LocalHandTransport

    return HandController(bus=LocalHandTransport(socket_path=socket_path))


def _error_payload(exc: Exception) -> dict[str, dict[str, str]]:
    return {
        "error": {
            "type": type(exc).__name__,
            "message": str(exc),
        }
    }


class HandWebService:
    """Serialize hand operations and expose a JSON-friendly service state."""

    def __init__(
        self,
        *,
        host: str = DEFAULT_WEB_HOST,
        socket_path: str = "/tmp/igris-hand.sock",
        remote_python: str | None = None,
        transport: str = "ssh",
        controller_factory: Callable[..., HandController] | None = None,
        saved_pose_loader: Callable[[str], dict[str, float]] | None = None,
    ) -> None:
        if not isinstance(host, str) or not host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(socket_path, str) or not socket_path.strip():
            raise ValueError("socket_path must be a non-empty string")
        if transport not in {"ssh", "local"}:
            raise ValueError("transport must be ssh or local")
        if transport == "local" and remote_python:
            raise ValueError("remote_python is only supported with SSH transport")
        self._transport = transport
        self._host = "local" if transport == "local" else host
        self._socket_path = socket_path
        self._remote_python = remote_python
        self._controller_factory = controller_factory or (
            _local_controller if transport == "local" else HandController.over_ssh
        )
        self._saved_pose_loader = saved_pose_loader or (
            load_local_saved_pose if transport == "local" else load_saved_pose
        )
        self._hand: HandController | Any | None = None
        self._last_state: dict[str, Any] | None = None
        self._last_error: dict[str, str] | None = None
        self._last_action: str | None = None
        self._busy = False
        self._lock = threading.RLock()
        self._operation_lock = threading.Lock()

    def config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "host": self._host,
                "transport": self._transport,
                "socket": self._socket_path,
                "actions": dict(ACTION_LABELS),
            }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            hand = self._hand
            connected = bool(hand is not None and hand.is_open)
            return {
                "ok": True,
                "connected": connected,
                "host": self._host,
                "transport": self._transport,
                "socket": self._socket_path,
                "busy": self._busy,
                "last_action": self._last_action,
                "last_error": copy.deepcopy(self._last_error),
                "state": copy.deepcopy(self._last_state),
            }

    def connect(
        self,
        *,
        host: str | None = None,
        socket_path: str | None = None,
    ) -> dict[str, Any]:
        requested_host = self._host if host is None else host
        requested_socket = self._socket_path if socket_path is None else socket_path
        if not isinstance(requested_host, str) or not requested_host.strip():
            raise ValueError("host must be a non-empty string")
        if not isinstance(requested_socket, str) or not requested_socket.strip():
            raise ValueError("socket_path must be a non-empty string")
        if self._transport == "local" and requested_host != "local":
            raise ValueError("local transport uses the daemon on this robot PC")

        with self._operation_lock:
            self._set_busy(True)
            previous = self._detach_hand()
            with self._lock:
                self._last_state = None
            if previous is not None:
                previous.close()
            candidate: Any | None = None
            try:
                transport_kwargs: dict[str, Any] = {
                    "host": requested_host,
                    "socket_path": requested_socket,
                }
                if self._remote_python:
                    transport_kwargs["remote_command"] = (
                        self._remote_python,
                        "-m",
                        "rcv_hand.agent",
                        "--stdio",
                        "--socket",
                        requested_socket,
                    )
                candidate = self._controller_factory(**transport_kwargs)
                candidate.connect()
                state = candidate.state
            except Exception as exc:
                if candidate is not None:
                    candidate.close()
                self._record_error(exc, action="connect")
                raise
            else:
                with self._lock:
                    self._hand = candidate
                    self._host = requested_host
                    self._socket_path = requested_socket
                    self._last_state = copy.deepcopy(state)
                    self._last_error = None
                    self._last_action = "connect"
            finally:
                self._set_busy(False)
            return self.snapshot()

    def disconnect(self) -> dict[str, Any]:
        with self._operation_lock:
            self._set_busy(True)
            hand = self._detach_hand()
            try:
                if hand is not None:
                    hand.close()
            finally:
                with self._lock:
                    self._last_state = None
                    self._last_action = "disconnect"
                    self._last_error = None
                self._set_busy(False)
            return self.snapshot()

    def state(self) -> dict[str, Any]:
        # A poll must not queue behind a long hardware action. The browser can
        # keep rendering the last known state while the action request is busy.
        if not self._operation_lock.acquire(blocking=False):
            return self.snapshot()
        try:
            with self._lock:
                hand = self._hand
            if hand is None or not hand.is_open:
                return self.snapshot()
            try:
                state = hand.state
            except Exception as exc:
                self._record_error(exc, action="state")
                raise
            with self._lock:
                self._last_state = copy.deepcopy(state)
                self._last_error = None
            return self.snapshot()
        finally:
            self._operation_lock.release()

    def action(self, name: str) -> dict[str, Any]:
        if name not in ACTION_LABELS:
            raise ValueError(f"unsupported action: {name!r}")

        with self._operation_lock:
            self._set_busy(True)
            with self._lock:
                hand = self._hand
            if hand is None or not hand.is_open:
                self._set_busy(False)
                raise RuntimeError("hand is not connected")
            try:
                if name == "init_pose":
                    # Read and validate before activate can change torque/config.
                    pose = self._saved_pose_loader(self._host)
                    result = hand.activate(pose_deg=pose)
                else:
                    result = self._dispatch_action(hand, name)
                state = self._find_state(result)
                with self._lock:
                    if state is not None:
                        self._last_state = copy.deepcopy(state)
                    self._last_error = None
                    self._last_action = name
            except Exception as exc:
                self._record_error(exc, action=name)
                raise
            finally:
                self._set_busy(False)
            return {
                "ok": True,
                "action": name,
                "label": ACTION_LABELS[name],
                "result": result,
                "snapshot": self.snapshot(),
            }

    def pose(self, pose: Mapping[str, Any]) -> dict[str, Any]:
        """Send explicit degree targets for one or more named joints.

        Manual target control requires Torque ON. The GUI therefore asks the
        operator to enter ``Hold`` first, which captures the current pose and
        applies the normal profile before any target position is written.
        """

        normalized = self._validate_pose(pose)
        with self._operation_lock:
            self._set_busy(True)
            with self._lock:
                hand = self._hand
            if hand is None or not hand.is_open:
                self._set_busy(False)
                raise RuntimeError("hand is not connected")
            try:
                before = hand.state
                if before.get("hardware_error_ids"):
                    raise HandSafetyError(
                        "cannot send a pose while hardware errors remain: "
                        f"ids={before['hardware_error_ids']}"
                    )
                joints = before.get("joints", {})
                torque_off = [
                    name
                    for name in normalized
                    if not isinstance(joints.get(name), Mapping)
                    or not joints[name].get("torque_enabled")
                ]
                if torque_off:
                    raise HandSafetyError(
                        "manual pose requires Torque ON; press Hold first: "
                        f"joints={torque_off}"
                    )
                motor_pose = self._manual_to_motor_pose(normalized)
                pose_raw = hand.set_pose(motor_pose, unit="deg")
                after = hand.state
                mismatches = []
                joints_after = after.get("joints", {})
                for name, expected in pose_raw.items():
                    joint = joints_after.get(name)
                    observed = joint.get("goal_position") if isinstance(joint, Mapping) else None
                    if observed != expected:
                        mismatches.append(
                            f"{name}: expected={expected}, observed={observed}"
                        )
                if mismatches:
                    raise HandReadbackError(
                        "manual pose goal-position read-back mismatch: "
                        + "; ".join(mismatches)
                    )
                result = {
                    "mode": "manual_pose_command",
                    "pose_deg": dict(normalized),
                    "motor_pose_deg": dict(motor_pose),
                    "pose_raw": dict(pose_raw),
                    "state": after,
                }
                with self._lock:
                    self._last_state = copy.deepcopy(after)
                    self._last_error = None
                    self._last_action = "pose"
            except Exception as exc:
                self._record_error(exc, action="pose")
                raise
            finally:
                self._set_busy(False)
            return {"ok": True, "result": result, "snapshot": self.snapshot()}

    @staticmethod
    def _dispatch_action(hand: Any, name: str) -> Any:
        if name == "free":
            return hand.free()
        if name == "hold":
            return hand.hold()
        if name == "save_pose":
            return hand.save_default_pose()
        if name == "save_pose_and_hold":
            saved = hand.save_default_pose()
            held = hand.hold()
            return {"saved": saved, "held": held}
        raise ValueError(f"unsupported action: {name!r}")

    @staticmethod
    def _validate_pose(pose: Mapping[str, Any]) -> dict[str, float]:
        if not isinstance(pose, Mapping) or not pose:
            raise HandParameterError("pose must be a non-empty joint mapping")
        normalized: dict[str, float] = {}
        for name, degrees in pose.items():
            if name not in DEFAULT_HAND_JOINTS:
                raise HandParameterError(f"unknown joint: {name!r}")
            minimum, maximum = HandWebService._manual_angle_bounds(name)
            if (
                type(degrees) not in (int, float)
                or not math.isfinite(float(degrees))
                or not minimum <= float(degrees) < maximum
            ):
                raise HandParameterError(
                    f"pose for {name!r} must be finite degrees in "
                    f"[{minimum:g}, {maximum:g})"
                )
            normalized[name] = float(degrees)
        return normalized

    @staticmethod
    def _manual_angle_bounds(name: str) -> tuple[float, float]:
        if name == "right_mcp":
            return MANUAL_RIGHT_MCP_MIN_DEG, MANUAL_RIGHT_MCP_MAX_DEG
        return 0.0, 360.0

    @staticmethod
    def _manual_to_motor_pose(pose: Mapping[str, float]) -> dict[str, float]:
        """Convert GUI physical degrees to signed motor-axis degrees.

        Keep the sign and do not wrap negative targets into one revolution.
        The XC330 position goal is a signed 32-bit value and the current hand
        mounting uses the same command sign for both MCP motors.
        """

        return {
            name: float(degrees) * MANUAL_MCP_COMMAND_SIGNS.get(name, 1)
            for name, degrees in pose.items()
        }

    @staticmethod
    def _find_state(value: Any) -> Mapping[str, Any] | None:
        if not isinstance(value, Mapping):
            return None
        state = value.get("state")
        if isinstance(state, Mapping):
            return state
        for nested in value.values():
            state = HandWebService._find_state(nested)
            if state is not None:
                return state
        return None

    def _detach_hand(self) -> Any | None:
        with self._lock:
            hand = self._hand
            self._hand = None
            return hand

    def _set_busy(self, busy: bool) -> None:
        with self._lock:
            self._busy = busy

    def _record_error(self, exc: Exception, *, action: str) -> None:
        with self._lock:
            self._last_action = action
            self._last_error = {
                "type": type(exc).__name__,
                "message": str(exc),
            }


def _handler_for(
    service: HandWebService,
    web_root: Path,
) -> type[BaseHTTPRequestHandler]:
    class RequestHandler(BaseHTTPRequestHandler):
        server_version = "rcv-hand-web/0.1"

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/api/config":
                self._send_json({"ok": True, **service.config()})
                return
            if path == "/api/state":
                try:
                    self._send_json(service.state())
                except Exception as exc:
                    self._send_json({"ok": False, **_error_payload(exc)}, HTTPStatus.BAD_GATEWAY)
                return
            self._serve_static(path)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            try:
                payload = self._read_json()
                if path == "/api/connect":
                    result = service.connect(
                        host=payload.get("host"),
                        socket_path=payload.get("socket"),
                    )
                elif path == "/api/disconnect":
                    result = service.disconnect()
                elif path == "/api/action":
                    action = payload.get("action")
                    if not isinstance(action, str):
                        raise ValueError("action must be a string")
                    result = service.action(action)
                elif path == "/api/pose":
                    pose = payload.get("pose")
                    if not isinstance(pose, Mapping):
                        raise ValueError("pose must be an object")
                    result = service.pose(pose)
                else:
                    self._send_json(
                        {"ok": False, "error": {"type": "NotFound", "message": path}},
                        HTTPStatus.NOT_FOUND,
                    )
                    return
            except Exception as exc:
                self._send_json(
                    {"ok": False, **_error_payload(exc)},
                    HTTPStatus.BAD_REQUEST,
                )
                return
            self._send_json(result)

        def _read_json(self) -> dict[str, Any]:
            raw_length = self.headers.get("Content-Length", "0")
            try:
                length = int(raw_length)
            except ValueError as exc:
                raise ValueError("invalid Content-Length") from exc
            if length > 1_000_000:
                raise ValueError("request body is too large")
            if length == 0:
                return {}
            raw = self.rfile.read(length)
            value = json.loads(raw.decode("utf-8"))
            if not isinstance(value, dict):
                raise ValueError("JSON body must be an object")
            return value

        def _send_json(
            self,
            payload: Mapping[str, Any],
            status: HTTPStatus = HTTPStatus.OK,
        ) -> None:
            body = json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _serve_static(self, path: str) -> None:
            relative = "index.html" if path in {"", "/"} else path.lstrip("/")
            allowed = {"index.html", "app.js", "style.css"}
            if relative not in allowed:
                self._send_json(
                    {"ok": False, "error": {"type": "NotFound", "message": path}},
                    HTTPStatus.NOT_FOUND,
                )
                return
            static_name = STATIC_FILES.get(relative)
            if static_name is None:
                self._send_json(
                    {"ok": False, "error": {"type": "NotFound", "message": path}},
                    HTTPStatus.NOT_FOUND,
                )
                return
            target = (web_root / static_name).resolve()
            if web_root.resolve() not in target.parents:
                self._send_json(
                    {"ok": False, "error": {"type": "NotFound", "message": path}},
                    HTTPStatus.NOT_FOUND,
                )
                return
            try:
                body = target.read_bytes()
            except OSError:
                self._send_json(
                    {"ok": False, "error": {"type": "NotFound", "message": path}},
                    HTTPStatus.NOT_FOUND,
                )
                return
            content_type = {
                "index.html": "text/html; charset=utf-8",
                "app.js": "application/javascript; charset=utf-8",
                "style.css": "text/css; charset=utf-8",
            }[relative]
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

    return RequestHandler


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, help='JSON defaults for transport/host/socket/remote_python/bind/port')
    parser.add_argument(
        "--transport", choices=("ssh", "local"), default="ssh",
        help="use local on the robot PC to connect to handd without SSH or serial ownership",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("RCV_HAND_SSH_HOST", DEFAULT_WEB_HOST),
        help="robot-PC SSH target",
    )
    parser.add_argument(
        "--socket",
        default="/tmp/igris-hand.sock",
        help="robot-PC hand-agent Unix socket",
    )
    parser.add_argument(
        "--remote-python",
        help="optional Python executable on the robot PC",
    )
    parser.add_argument(
        "--bind",
        default=DEFAULT_WEB_BIND,
        help="HTTP bind address (default: loopback only)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_WEB_PORT,
        help="HTTP port",
    )
    return parser


def _parse_args(argv: list[str] | None = None):
    parser = _parser()
    initial, _ = parser.parse_known_args(argv)
    if initial.config:
        config = json.loads(initial.config.read_text(encoding='utf-8'))
        if not isinstance(config, dict) or set(config)-{'transport','host','socket','remote_python','bind','port'}:
            parser.error('hand config accepts transport/host/socket/remote_python/bind/port only')
        for key,value in config.items():
            if key=='port':
                if type(value) is not int or not 1<=value<=65535:parser.error('invalid hand port')
            elif not isinstance(value,str) or not value:
                parser.error('invalid hand config value: '+key)
        parser.set_defaults(**config)
    args = parser.parse_args(argv)
    if args.transport not in {"ssh", "local"}:
        parser.error('transport must be ssh or local')
    return args


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be in [1, 65535]")
    service = HandWebService(
        host=args.host,
        socket_path=args.socket,
        remote_python=args.remote_python,
        transport=args.transport,
    )
    server = ThreadingHTTPServer(
        (args.bind, args.port),
        _handler_for(service, WEB_ROOT),
    )
    server.daemon_threads = True
    print(
        f"RCV Hand Web: http://{args.bind}:{args.port} "
        f"({args.transport}: {args.socket if args.transport == 'local' else args.host})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        service.disconnect()
        server.server_close()
    return 0


__all__ = [
    "ACTION_LABELS",
    "DEFAULT_WEB_BIND",
    "DEFAULT_WEB_HOST",
    "DEFAULT_WEB_PORT",
    "HandWebService",
    "MANUAL_MCP_COMMAND_SIGNS",
    "WEB_ROOT",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
