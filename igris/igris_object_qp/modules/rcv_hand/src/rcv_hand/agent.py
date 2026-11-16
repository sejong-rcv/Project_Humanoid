"""Robot-PC hand agent and Unix-socket bridge.

The Dynamixel cable is attached to the robot PC, so an outside process must
not try to open its serial device.  ``--daemon`` is the single owner of that
device.  It serves a small newline-delimited JSON protocol on a local Unix
socket.  ``--stdio`` is the SSH-facing bridge: it forwards the same protocol
between SSH stdin/stdout and the already-running daemon.

The protocol is deliberately small and maps one request to one response::

    {"id": 1, "method": "state", "params": {}}
    {"id": 1, "ok": true, "result": {...}}

Only the daemon imports and connects :class:`~rcv_hand.DynamixelHand`.
The stdio bridge never touches the serial device.
"""

from __future__ import annotations

import argparse
import copy
from collections.abc import Iterable, Mapping
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from typing import Any

from .device import DynamixelHandError, HandConnectionError, HandParameterError
from .controller import HandController


DEFAULT_SOCKET_PATH = "/tmp/igris-hand.sock"
DEFAULT_WATCHDOG_RECOVERY_COOLDOWN_S = 30.0
_AUTO_REACTIVATE_FAULT_FLAGS = frozenset({"input_voltage"})


class HandAgent:
    """Dispatch validated RPC requests to one connected hand controller."""

    def __init__(
        self,
        controller: HandController | None = None,
        *,
        watchdog_recovery_cooldown_s: float = DEFAULT_WATCHDOG_RECOVERY_COOLDOWN_S,
        monotonic=time.monotonic,
    ) -> None:
        self.controller = HandController() if controller is None else controller
        if not isinstance(self.controller, HandController):
            raise TypeError("controller must be a HandController")
        if (
            type(watchdog_recovery_cooldown_s) not in (int, float)
            or not math.isfinite(float(watchdog_recovery_cooldown_s))
            or watchdog_recovery_cooldown_s < 0
        ):
            raise HandParameterError("watchdog recovery cooldown must be non-negative")
        if not callable(monotonic):
            raise TypeError("monotonic must be callable")
        self._lock = threading.RLock()
        self._monotonic = monotonic
        self._watchdog_recovery_cooldown_s = float(watchdog_recovery_cooldown_s)
        self._watchdog_next_recovery_monotonic = 0.0
        self._watchdog: HandWatchdog | None = None
        self._watchdog_latched_ids: tuple[int, ...] = ()
        self._watchdog_last: dict[str, Any] | None = None
        self._watchdog_last_fault: dict[str, Any] | None = None
        self._watchdog_fault_count = 0

    @staticmethod
    def _params(request: Mapping[str, Any]) -> Mapping[str, Any]:
        params = request.get("params", {})
        if not isinstance(params, Mapping):
            raise HandParameterError("params must be a JSON object")
        return params

    @staticmethod
    def _check_keys(params: Mapping[str, Any], allowed: set[str]) -> None:
        unknown = set(params) - allowed
        if unknown:
            raise HandParameterError(f"unknown parameters: {sorted(unknown)}")

    @staticmethod
    def _normalise_ids(ids: Any) -> Any:
        """Restore integer IDs after JSON transport."""

        if ids is None or isinstance(ids, int):
            return ids
        if isinstance(ids, (str, bytes)) or not isinstance(ids, Iterable):
            raise HandParameterError("ids must be an integer, array, or null")
        return [int(motor_id) for motor_id in ids]

    @staticmethod
    def _normalise_id_mapping(value: Any, name: str) -> Any:
        """Restore integer motor-ID keys in maps sent over JSON."""

        if not isinstance(value, Mapping):
            return value
        normalized: dict[int, Any] = {}
        for key, item in value.items():
            try:
                motor_id = int(key)
            except (TypeError, ValueError) as exc:
                raise HandParameterError(
                    f"{name} mapping keys must be motor IDs"
                ) from exc
            normalized[motor_id] = item
        return normalized

    def dispatch(self, request: Mapping[str, Any]) -> Any:
        """Execute one request and return its JSON-serializable result."""

        if not isinstance(request, Mapping):
            raise HandParameterError("request must be a JSON object")
        method = request.get("method")
        if not isinstance(method, str) or not method:
            raise HandParameterError("method must be a non-empty string")
        params = self._params(request)

        with self._lock:
            if method == "state":
                self._check_keys(params, set())
                return self._state_result()
            # These low-level RPCs implement the bus-shaped interface used by
            # SshHandTransport.  The public remote CLI uses the named methods
            # below, while HandController.over_ssh() needs the same operations
            # that a local DynamixelHand would expose.
            if method == "torque":
                self._check_keys(params, {"enabled", "ids"})
                enabled = params.get("enabled")
                if type(enabled) is not bool:
                    raise HandParameterError("enabled must be bool")
                ids = self._normalise_ids(params.get("ids"))
                return (
                    self.controller.on(ids=ids)
                    if enabled
                    else self.controller.off(ids=ids)
                )
            if method == "operating_mode":
                self._check_keys(params, {"mode", "ids"})
                if "mode" not in params:
                    raise HandParameterError("mode is required")
                ids = self._normalise_ids(params.get("ids"))
                selected = self.controller._validate_ids(ids)
                return self.controller._bus.operating_mode(
                    params["mode"], ids=selected
                )
            if method == "current_limit":
                self._check_keys(params, {"current_mA", "ids"})
                if "current_mA" not in params:
                    raise HandParameterError("current_mA is required")
                ids = self._normalise_ids(params.get("ids"))
                selected = self.controller._validate_ids(ids)
                return self.controller._bus.current_limit(
                    params["current_mA"], ids=selected
                )
            if method == "position_p_gain":
                self._check_keys(params, {"p_gain", "ids"})
                if "p_gain" not in params:
                    raise HandParameterError("p_gain is required")
                ids = self._normalise_ids(params.get("ids"))
                selected = self.controller._validate_ids(ids)
                return self.controller._bus.position_p_gain(
                    params["p_gain"], ids=selected
                )
            if method == "goal_current":
                self._check_keys(params, {"current_mA", "ids"})
                if "current_mA" not in params:
                    raise HandParameterError("current_mA is required")
                ids = self._normalise_ids(params.get("ids"))
                selected = self.controller._validate_ids(ids)
                value = self._normalise_id_mapping(
                    params["current_mA"], "current_mA"
                )
                return self.controller._bus.goal_current(value, ids=selected)
            if method == "goal_position":
                self._check_keys(params, {"position", "ids"})
                if "position" not in params:
                    raise HandParameterError("position is required")
                ids = self._normalise_ids(params.get("ids"))
                selected = self.controller._validate_ids(ids)
                value = self._normalise_id_mapping(
                    params["position"], "position"
                )
                return self.controller._bus.goal_position(value, ids=selected)
            if method == "reboot":
                self._check_keys(params, {"ids"})
                ids = self._normalise_ids(params.get("ids"))
                selected = (
                    self.controller._validate_ids(ids) if ids is not None else None
                )
                return self.controller._bus.reboot(ids=selected)
            if method == "on":
                self._check_keys(params, {"ids"})
                return self.controller.on(ids=self._normalise_ids(params.get("ids")))
            if method == "off":
                self._check_keys(params, {"ids"})
                return self.controller.off(ids=self._normalise_ids(params.get("ids")))
            if method == "free":
                self._check_keys(params, {"ids"})
                return self.controller.free(
                    ids=self._normalise_ids(params.get("ids"))
                )
            if method == "compliant":
                self._check_keys(
                    params,
                    {
                        "profile",
                        "current_limit_mA",
                        "goal_current_mA",
                        "arming_current_mA",
                    },
                )
                return self.controller.compliant(
                    profile=params.get("profile", "mcc"),
                    current_limit_mA=params.get("current_limit_mA"),
                    goal_current_mA=params.get("goal_current_mA"),
                    arming_current_mA=params.get("arming_current_mA", 20),
                )
            if method == "hold":
                self._check_keys(
                    params,
                    {"pose", "position_p_gain", "current_limit_mA", "goal_current_mA"},
                )
                return self.controller.hold(
                    pose_deg=params.get("pose"),
                    position_p_gain=params.get("position_p_gain"),
                    current_limit_mA=params.get("current_limit_mA"),
                    goal_current_mA=params.get("goal_current_mA"),
                )
            if method == "default_pose":
                self._check_keys(params, set())
                return {
                    "path": self.controller.default_pose_path,
                    "pose_deg": self.controller.default_pose,
                }
            if method == "save_default":
                self._check_keys(params, {"pose"})
                return self.controller.save_default_pose(params.get("pose"))
            if method == "configure":
                self._check_keys(
                    params,
                    {
                        "operating_mode",
                        "current_limit_mA",
                        "goal_current_mA",
                        "position_p_gain",
                    },
                )
                return self.controller.configure(
                    operating_mode=params.get("operating_mode"),
                    current_limit_mA=params.get("current_limit_mA"),
                    goal_current_mA=params.get("goal_current_mA"),
                    position_p_gain=params.get("position_p_gain"),
                )
            if method == "pose":
                self._check_keys(params, {"pose", "unit"})
                if "pose" not in params:
                    raise HandParameterError("pose is required")
                return self.controller.set_pose(
                    params["pose"], unit=params.get("unit", "deg")
                )
            if method == "activate":
                self._check_keys(
                    params,
                    {
                        "pose",
                        "operating_mode",
                        "current_limit_mA",
                        "goal_current_mA",
                        "position_p_gain",
                    },
                )
                return self.controller.activate(
                    pose_deg=params.get("pose"),
                    operating_mode=params.get("operating_mode"),
                    current_limit_mA=params.get("current_limit_mA"),
                    goal_current_mA=params.get("goal_current_mA"),
                    position_p_gain=params.get("position_p_gain"),
                )
            if method == "recover":
                self._check_keys(params, {"ids"})
                return self.controller.recover(
                    ids=self._normalise_ids(params.get("ids"))
                )
            raise HandParameterError(f"unknown hand method: {method}")

    def _state_result(self) -> dict[str, Any]:
        state = self.controller.read_state()
        if self._watchdog is not None:
            state = {**state, "watchdog": self._watchdog.status()}
        return state

    @staticmethod
    def _exception_info(exc: Exception) -> dict[str, str]:
        return {"type": type(exc).__name__, "message": str(exc)}

    def watchdog_status(self) -> dict[str, Any] | None:
        with self._lock:
            return copy.deepcopy(self._watchdog_last)

    def watchdog_last_fault(self) -> dict[str, Any] | None:
        """Retain the pre-recovery evidence across subsequent healthy polls."""
        with self._lock:
            return copy.deepcopy(self._watchdog_last_fault)

    def _capture_watchdog_fault(self, observed: Mapping[str, Any], error_ids) -> None:
        self._watchdog_fault_count += 1
        self._watchdog_last_fault = {
            "event": "hand_watchdog_hardware_fault",
            "sequence": self._watchdog_fault_count,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_ns": time.monotonic_ns(),
            "error_ids": list(error_ids),
            "phase": "before_torque_off_and_recovery",
            "joints": copy.deepcopy(observed.get("joints", {})),
        }

    def _log_watchdog_fault(self) -> None:
        # stderr is captured by systemd; never put diagnostics on RPC stdout.
        # An unavailable logging sink must not prevent the existing recovery.
        try:
            print(json.dumps(self._watchdog_last_fault, sort_keys=True),
                  file=sys.stderr, flush=True)
        except Exception:
            pass

    def _record_watchdog_exception(self, exc: Exception) -> None:
        with self._lock:
            self._watchdog_last = {
                "action": "watchdog_failed",
                "error": self._exception_info(exc),
            }

    @staticmethod
    def _can_auto_reactivate(
        observed: Mapping[str, Any], error_ids: Iterable[int]
    ) -> bool:
        """Allow automatic saved-pose activation only for a voltage-only fault.

        A reboot can clear a transient input-voltage latch. Other hardware
        errors (or incomplete fault metadata) remain operator-recovery cases.
        """

        selected = tuple(int(motor_id) for motor_id in error_ids)
        motors = observed.get("motors")
        if not selected or not isinstance(motors, Mapping):
            return False
        for motor_id in selected:
            motor = motors.get(motor_id, motors.get(str(motor_id)))
            if not isinstance(motor, Mapping):
                return False
            flags = motor.get("hardware_error_flags")
            if isinstance(flags, (str, bytes)) or not isinstance(flags, Iterable):
                return False
            if frozenset(str(flag) for flag in flags) != _AUTO_REACTIVATE_FAULT_FLAGS:
                return False
        return True

    def observe_and_recover(self) -> dict[str, Any]:
        """Poll state and recover selected IDs at most once per fault episode.

        A successful recovery starts a cooldown. A new fault during that
        period is stopped and latched instead of repeatedly rebooting motors.
        Only an input-voltage-only fault may then restore the saved hand pose;
        all other faults remain Torque OFF for operator recovery.
        """

        with self._lock:
            try:
                observed = self.controller.read_state()
                error_ids = self.controller.error_ids(observed)
            except Exception as exc:
                result = {
                    "action": "observe_failed",
                    "error": self._exception_info(exc),
                }
                self._watchdog_last = result
                return copy.deepcopy(result)

            if not error_ids:
                self._watchdog_latched_ids = ()
                result = {
                    "action": "observe",
                    "error_ids": [],
                    "remaining_error_ids": [],
                }
                self._watchdog_last = result
                return copy.deepcopy(result)

            if self._watchdog_latched_ids:
                result = {
                    "action": "latched",
                    "error_ids": list(error_ids),
                    "latched_ids": list(self._watchdog_latched_ids),
                    "remaining_error_ids": list(error_ids),
                }
                self._watchdog_last = result
                return copy.deepcopy(result)

            auto_reactivate = self._can_auto_reactivate(observed, error_ids)
            self._capture_watchdog_fault(observed, error_ids)
            self._watchdog_latched_ids = tuple(error_ids)
            try:
                stopped = self.controller.off(ids=error_ids)
            except Exception as exc:
                # A transient stop failure must be retried on the next poll;
                # latching here would leave a live fault with no recovery
                # attempt at all.
                self._watchdog_latched_ids = ()
                result = {
                    "action": "stop_failed",
                    "error_ids": list(error_ids),
                    "stopped_ids": [],
                    "remaining_error_ids": list(error_ids),
                    "error": self._exception_info(exc),
                }
                self._watchdog_last = result
                return copy.deepcopy(result)
            finally:
                # Capture before OFF, but don't delay the stop to emit the log.
                self._log_watchdog_fault()

            stopped_ids = list(stopped) if isinstance(stopped, Mapping) else []
            cooldown_remaining = self._watchdog_next_recovery_monotonic - self._monotonic()
            if cooldown_remaining > 0:
                result = {
                    "action": "cooldown_latched",
                    "error_ids": list(error_ids),
                    "stopped_ids": stopped_ids,
                    "remaining_error_ids": list(error_ids),
                    "auto_reactivation_eligible": auto_reactivate,
                    "recovery_cooldown_remaining_s": cooldown_remaining,
                }
                self._watchdog_last = result
                return copy.deepcopy(result)
            try:
                recovery = self.controller.recover()
                after = self.controller.read_state()
                remaining = self.controller.error_ids(after)
            except Exception as exc:
                remaining = list(error_ids)
                try:
                    failed_state = self.controller.read_state()
                    remaining = list(self.controller.error_ids(failed_state))
                except Exception:
                    pass
                try:
                    self.controller.off(ids=error_ids)
                except Exception:
                    pass
                result = {
                    "action": "recover_failed",
                    "error_ids": list(error_ids),
                    "stopped_ids": stopped_ids,
                    "remaining_error_ids": list(remaining),
                    "error": self._exception_info(exc),
                }
                self._watchdog_last = result
                return copy.deepcopy(result)

            if remaining:
                result = {
                    "action": "recover_failed",
                    "error_ids": list(error_ids),
                    "stopped_ids": stopped_ids,
                    "remaining_error_ids": list(remaining),
                    "recovery": recovery,
                    "error": {
                        "type": "HandRebootError",
                        "message": "hardware errors remain after recovery",
                    },
                }
                self._watchdog_last = result
                return copy.deepcopy(result)

            self._watchdog_latched_ids = ()
            self._watchdog_next_recovery_monotonic = (
                self._monotonic() + self._watchdog_recovery_cooldown_s
            )
            activation = None
            if auto_reactivate:
                try:
                    # activate() loads the persisted default pose, verifies
                    # Torque ON, then writes that target. Do not use a
                    # service-level --activate: it cannot distinguish a
                    # watchdog-cleared voltage latch from an arbitrary boot.
                    activation = self.controller.activate()
                except Exception as exc:
                    try:
                        self.controller.off()
                    except Exception:
                        pass
                    result = {
                        "action": "recover_activate_failed",
                        "error_ids": list(error_ids),
                        "stopped_ids": stopped_ids,
                        "recovered_ids": list(recovery.get("recovered_ids", error_ids)),
                        "remaining_error_ids": [],
                        "recovery": recovery,
                        "auto_reactivation": {
                            "eligible": True,
                            "attempted": True,
                            "succeeded": False,
                        },
                        "recovery_cooldown_s": self._watchdog_recovery_cooldown_s,
                        "error": self._exception_info(exc),
                    }
                    self._watchdog_last = result
                    return copy.deepcopy(result)
            result = {
                "action": (
                    "stop_recover_activate" if auto_reactivate else "stop_recover"
                ),
                "error_ids": list(error_ids),
                "stopped_ids": stopped_ids,
                "recovered_ids": list(recovery.get("recovered_ids", error_ids)),
                "remaining_error_ids": [],
                "recovery": recovery,
                "auto_reactivation": {
                    "eligible": auto_reactivate,
                    "attempted": auto_reactivate,
                    "succeeded": auto_reactivate,
                    "activation": activation,
                },
                "recovery_cooldown_s": self._watchdog_recovery_cooldown_s,
            }
            self._watchdog_last = result
            return copy.deepcopy(result)

    def handle_request(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """Wrap dispatch in the wire-level success/error envelope."""

        request_id = request.get("id") if isinstance(request, Mapping) else None
        try:
            result = self.dispatch(request)
        except (DynamixelHandError, TypeError, ValueError) as exc:
            return {
                "id": request_id,
                "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        except Exception as exc:  # keep the daemon alive for one bad request
            return {
                "id": request_id,
                "ok": False,
                "error": {"type": type(exc).__name__, "message": str(exc)},
            }
        return {"id": request_id, "ok": True, "result": result}


class HandWatchdog:
    """Periodically observe a :class:`HandAgent` and recover one fault episode."""

    def __init__(self, agent: HandAgent, interval_s: float = 0.5) -> None:
        if not isinstance(agent, HandAgent):
            raise TypeError("agent must be a HandAgent")
        if (
            type(interval_s) not in (int, float)
            or not math.isfinite(float(interval_s))
            or interval_s <= 0
        ):
            raise HandParameterError("watchdog interval must be positive")
        if agent._watchdog is not None and agent._watchdog is not self:
            raise HandParameterError("a watchdog is already attached to this agent")
        self.agent = agent
        self.interval_s = float(interval_s)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        agent._watchdog = self

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="igris-hand-watchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout_s: float = 2.0) -> None:
        if (
            type(timeout_s) not in (int, float)
            or not math.isfinite(float(timeout_s))
            or timeout_s < 0
        ):
            raise HandParameterError("watchdog stop timeout must be non-negative")
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=float(timeout_s))
            if not thread.is_alive():
                self._thread = None

    def status(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "running": self.is_running,
            "interval_s": self.interval_s,
            "last": self.agent.watchdog_status(),
            "last_fault": self.agent.watchdog_last_fault(),
        }

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.agent.observe_and_recover()
            except Exception as exc:  # a monitor fault must not kill the daemon
                self.agent._record_watchdog_exception(exc)
            if self._stop_event.wait(self.interval_s):
                return


def _encode(response: Mapping[str, Any]) -> bytes:
    payload = json.dumps(response, separators=(",", ":"), ensure_ascii=True)
    return (payload + "\n").encode("utf-8")


def _decode(line: bytes | str) -> Mapping[str, Any] | None:
    try:
        if isinstance(line, bytes):
            line = line.decode("utf-8")
        value = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, Mapping) else None


def _socket_path_ready(path: str) -> None:
    socket_path = Path(path)
    if not path or socket_path.name in {"", ".", ".."}:
        raise HandParameterError("socket path must name a socket")
    if socket_path.exists() or socket_path.is_symlink():
        if not socket_path.is_socket():
            raise HandParameterError(f"socket path is not a Unix socket: {path}")
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            probe.connect(path)
        except OSError:
            # A dead listener leaves a filesystem entry behind; it is safe to
            # remove that stale socket before binding the new daemon.
            pass
        else:
            raise HandConnectionError(f"hand daemon socket is already in use: {path}")
        finally:
            probe.close()
        socket_path.unlink()


def _serve_client(
    connection: socket.socket,
    agent: HandAgent,
    *,
    active_connections: set[socket.socket] | None = None,
) -> None:
    if active_connections is not None:
        active_connections.add(connection)
    try:
        reader = connection.makefile("rb")
        try:
            for line in reader:
                request = _decode(line)
                if request is None:
                    response = {
                        "id": None,
                        "ok": False,
                        "error": {
                            "type": "HandParameterError",
                            "message": "request must be one UTF-8 JSON object per line",
                        },
                    }
                else:
                    response = agent.handle_request(request)
                try:
                    connection.sendall(_encode(response))
                except OSError:
                    # A dropped SSH client must not take down the daemon or
                    # release its serial-bus ownership.
                    return
        finally:
            reader.close()
    finally:
        connection.close()
        if active_connections is not None:
            active_connections.discard(connection)


def serve_unix(
    socket_path: str = DEFAULT_SOCKET_PATH,
    *,
    agent: HandAgent | None = None,
    activate: bool = False,
    watchdog_interval_s: float = 0.0,
    stop_event: threading.Event | None = None,
) -> None:
    """Own the hand bus and serve requests until SIGTERM/SIGINT."""

    if not isinstance(socket_path, str) or not socket_path.strip():
        raise HandParameterError("socket_path must be a non-empty string")
    if (
        type(watchdog_interval_s) not in (int, float)
        or not math.isfinite(float(watchdog_interval_s))
        or watchdog_interval_s < 0
    ):
        raise HandParameterError("watchdog interval must be non-negative")
    if agent is None:
        agent = HandAgent()
    if stop_event is None:
        stop_event = threading.Event()
    active_connections: set[socket.socket] = set()
    server: socket.socket | None = None
    watchdog: HandWatchdog | None = None

    def request_stop(_signum: int, _frame: Any) -> None:
        stop_event.set()
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        for connection in tuple(active_connections):
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                connection.close()
            except OSError:
                pass

    installed_handlers: dict[int, Any] = {}
    for signum in (signal.SIGTERM, signal.SIGINT):
        try:
            installed_handlers[signum] = signal.getsignal(signum)
            signal.signal(signum, request_stop)
        except ValueError:
            # Tests and embedders may run the server outside the main thread.
            pass

    try:
        _socket_path_ready(socket_path)
        agent.controller.connect()
        if activate:
            agent.controller.activate()
        if watchdog_interval_s > 0:
            watchdog = HandWatchdog(agent, interval_s=watchdog_interval_s)
            watchdog.start()
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(socket_path)
        os.chmod(socket_path, 0o660)
        server.listen(1)
        server.settimeout(0.25)
        while not stop_event.is_set():
            try:
                connection, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                if stop_event.is_set():
                    break
                raise
            _serve_client(
                connection,
                agent,
                active_connections=active_connections,
            )
    finally:
        if watchdog is not None:
            watchdog.stop()
        if server is not None:
            try:
                server.close()
            except OSError:
                pass
        try:
            if Path(socket_path).is_socket():
                Path(socket_path).unlink()
        except OSError:
            pass
        try:
            agent.controller.close()
        finally:
            for signum, handler in installed_handlers.items():
                try:
                    signal.signal(signum, handler)
                except ValueError:
                    pass


def stdio_bridge(
    socket_path: str = DEFAULT_SOCKET_PATH,
    *,
    stdin: Any = None,
    stdout: Any = None,
) -> None:
    """Forward SSH stdin/stdout to a running robot-PC Unix-socket daemon."""

    if not isinstance(socket_path, str) or not socket_path.strip():
        raise HandParameterError("socket_path must be a non-empty string")
    input_stream = sys.stdin.buffer if stdin is None else stdin
    output_stream = sys.stdout.buffer if stdout is None else stdout
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(socket_path)
        reader = connection.makefile("rb")
        try:
            for line in input_stream:
                payload = line.encode("utf-8") if isinstance(line, str) else line
                connection.sendall(payload)
                response = reader.readline()
                if not response:
                    break
                output_stream.write(response)
                output_stream.flush()
        finally:
            reader.close()
    finally:
        connection.close()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--daemon", action="store_true", help="own the local Dynamixel bus"
    )
    mode.add_argument(
        "--stdio", action="store_true", help="bridge SSH stdio to the daemon"
    )
    parser.add_argument(
        "--socket", default=DEFAULT_SOCKET_PATH, help="Unix socket path"
    )
    parser.add_argument(
        "--watchdog-interval",
        type=float,
        default=0.0,
        help="poll interval in seconds; stop and recover once per error episode",
    )
    parser.add_argument(
        "--activate",
        action="store_true",
        help="activate the configured pose after the daemon connects",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.stdio:
        if args.activate or args.watchdog_interval:
            raise SystemExit(
                "--activate/--watchdog-interval are only valid with --daemon"
            )
        stdio_bridge(args.socket)
    else:
        serve_unix(
            args.socket,
            activate=args.activate,
            watchdog_interval_s=args.watchdog_interval,
        )
    return 0


__all__ = [
    "DEFAULT_SOCKET_PATH",
    "HandAgent",
    "HandWatchdog",
    "main",
    "serve_unix",
    "stdio_bridge",
]


if __name__ == "__main__":  # pragma: no cover - exercised by robot service
    raise SystemExit(main())
