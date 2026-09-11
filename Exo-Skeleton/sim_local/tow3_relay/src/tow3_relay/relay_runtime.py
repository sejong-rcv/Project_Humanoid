from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import replace
from typing import Any

from .buttons import ButtonEvent, ControllerEdgeDetector, dummy
from .config import RelayConfig, RelayMode
from .messages import LowCmdData, LowStateData
from .palm_authority import AButtonClassifier, PalmAuthorityController, PalmAuthorityError, _serialized
from .pyroki_protocol import PalmMode, StateMessage, TargetMessage
from .sdk_bridge import lowcmd_from_sdk, lowstate_from_sdk
from .waist import WaistController, WaistStateError


LOG = logging.getLogger(__name__)


def _find_key(value: Any, key: str) -> Any | None:
    if isinstance(value, dict):
        if key in value:
            return value[key]
        for child in value.values():
            found = _find_key(child, key)
            if found is not None:
                return found
    elif isinstance(value, list):
        for child in value:
            found = _find_key(child, key)
            if found is not None:
                return found
    return None


class RelayRuntime:
    def __init__(self, config: RelayConfig, bridge: Any, waist: WaistController,
                 palm: PalmAuthorityController, detector: ControllerEdgeDetector,
                 *, mode: RelayMode):
        self.config = config
        self.bridge = bridge
        self.waist = waist
        self.palm = palm
        self.detector = detector
        self.a_clicks = AButtonClassifier(config.pyroki.double_click_seconds)
        self.mode = RelayMode(mode)
        self.latest_authoritative_state: LowStateData | None = None
        self.latest_target_state: LowStateData | None = None
        self.latest_lowcmd: LowCmdData | None = None
        self.last_lowcmd_at: float | None = None
        self.last_authoritative_state_at: float | None = None
        self.last_target_state_at: float | None = None
        self.last_websocket_at: float | None = None
        self.robot_valid = False
        self.publish_state: int | None = None
        self.dummy_events: list[ButtonEvent] = []
        self.stop_reason: str | None = None
        self._low_handoff = False
        self._forward_commands = True
        self._target_state_sequence = 0
        self._latest_delivered_target_state_sequence: int | None = None
        self._pyroki_state_sequence_lock = threading.Lock()
        self._first_lowcmd = threading.Event()
        self._authoritative_state_ready = threading.Event()
        self._target_state_ready = threading.Event()
        self._publishing_ready = threading.Event()
        self._stop_event = threading.Event()
        self._shutdown_lock = threading.Lock()
        self._stop_lock = threading.Lock()
        self._ws_thread: threading.Thread | None = None
        self._lock = threading.RLock()
        self._last_sent_command: LowCmdData | None = None
        self._palm_arm_template = {}
        self._facing_due_at: float | None = None

    def start(self, tow3_ip: str | None = None) -> None:
        self.bridge.start({
            "lowcmd": self.on_lowcmd,
            "upstream_lowstate": self.on_upstream_lowstate,
            "downstream_lowstate": self.on_downstream_lowstate,
            "twist": self.on_twist,
            "control_request": self.on_control_request,
            "control_response": self.on_control_response,
        })
        if tow3_ip:
            self._ws_thread = threading.Thread(target=self._websocket_loop,
                                               args=(tow3_ip,), daemon=True,
                                               name="tow3-telemetry")
            self._ws_thread.start()

    def wait_ready(self, timeout: float) -> bool:
        deadline = time.monotonic() + timeout
        if not self._target_state_ready.wait(timeout):
            return False
        if self.mode is RelayMode.RELAY:
            return True
        return self._authoritative_state_ready.wait(max(0.0, deadline - time.monotonic()))

    def wait_first_lowcmd(self, timeout: float) -> bool:
        return self._first_lowcmd.wait(timeout)

    def wait_publishing(self, timeout: float) -> bool:
        return self._publishing_ready.wait(timeout)

    @property
    def has_first_lowcmd(self) -> bool:
        return self._first_lowcmd.is_set()

    @property
    def is_stopped(self) -> bool:
        return self._stop_event.is_set()

    def mark_low_handoff(self) -> None:
        self._low_handoff = True

    @_serialized
    def on_lowcmd(self, message: Any, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else now
        command = message if isinstance(message, LowCmdData) else lowcmd_from_sdk(message)
        self.latest_lowcmd = command
        self.last_lowcmd_at = timestamp
        self._first_lowcmd.set()
        if self.palm.owns_arms and not self._palm_arm_template:
            self._capture_arm_template(command)
        if self._forward_commands and not self.palm.owns_arms:
            try:
                command = self.palm.transform(timestamp, command)
                command = self.waist.transform(timestamp, command)
            except (PalmAuthorityError, WaistStateError) as exc:
                LOG.warning("command transform rejected: %s", exc)
                return
            self.bridge.write_lowcmd(command)
            self._last_sent_command = command

    @_serialized
    def on_pyroki_target(self, target: TargetMessage, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else now
        previous_mode = self.palm.mode
        if not self.palm.accept_target(target, timestamp):
            LOG.warning(
                "ignored PyRoki target mode=%s sequence=%s valid=%s reason=%s source_age=%.3fs",
                target.mode.value,
                target.sequence,
                target.valid,
                target.reason,
                timestamp - target.source_state_at,
            )
        elif previous_mode in {PalmMode.TOW3, PalmMode.PALM_HOLD} and self.palm.owns_arms:
            initial = self._last_sent_command or self.latest_lowcmd
            self._palm_arm_template = {}
            if initial is not None:
                self._capture_arm_template(initial)
                # Begin at the measured arms when available, not the far IK endpoint.
                state = self.latest_target_state
                if previous_mode is PalmMode.TOW3 and state is not None and self.last_target_state_at is not None and (
                        0 <= timestamp - self.last_target_state_at <= self.config.safety.lowstate_max_age):
                    initial = replace(initial, motors=tuple(
                        replace(m, q=state.joint_q[m.id], dq=0.)
                        if m.id in self.config.pyroki.arm_joint_ids else m
                        for m in initial.motors))
                self.palm.begin_entry(timestamp, initial)
            LOG.info("arm authority transferred to PyRoki")

    def _state_snapshot(self, message: Any, now: float | None) -> tuple[LowStateData, float]:
        timestamp = time.monotonic() if now is None else now
        state = message if isinstance(message, LowStateData) else lowstate_from_sdk(message, received_at=timestamp)
        return state, timestamp

    def _record_authoritative(self, state: LowStateData, timestamp: float) -> None:
        self.latest_authoritative_state = state
        self.last_authoritative_state_at = timestamp
        self._authoritative_state_ready.set()

    def on_upstream_lowstate(self, message: Any, now: float | None = None) -> None:
        if self.mode is not RelayMode.DUAL_SIM:
            return
        state, timestamp = self._state_snapshot(message, now)
        self._record_authoritative(state, timestamp)

    def on_downstream_lowstate(self, message: Any, now: float | None = None) -> None:
        state, timestamp = self._state_snapshot(message, now)
        self.latest_target_state = state
        self.last_target_state_at = timestamp
        self._target_state_ready.set()
        if self.mode is RelayMode.RELAY:
            self._record_authoritative(state, timestamp)
            self.bridge.write_lowstate(state)
        if state.imu_wxyz is None:
            LOG.warning("target LowState has no valid IMU; not forwarding to PyRoki")
            return
        # PyrokiLink.send_state only validates and queues; its socket I/O is on its writer thread.
        with self._pyroki_state_sequence_lock:
            sequence = self._target_state_sequence
            relay_state = StateMessage(
                version=2,
                sequence=sequence,
                sent_at=timestamp,
                joint_q=state.joint_q,
                imu_wxyz=state.imu_wxyz,
            )
            try:
                self.palm.link.send_state(relay_state)
            except ValueError as exc:
                LOG.warning("target LowState rejected for PyRoki: %s", exc)
                return
            self._latest_delivered_target_state_sequence = sequence
            self._target_state_sequence += 1
            self.palm.set_latest_state_sequence(sequence)

    def on_twist(self, message: Any) -> None:
        if self._forward_commands and not self.palm.joystick_reserved:
            self.bridge.write_twist(message)

    def on_control_request(self, message: Any) -> None:
        self.bridge.write_control_request(message)

    def on_control_response(self, message: Any) -> None:
        self.bridge.write_control_response(message)

    @_serialized
    def on_telemetry(self, telemetry: dict[str, Any], now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else now
        self.last_websocket_at = timestamp
        robot = telemetry.get("robot")
        bridge = telemetry.get("bridge")
        valid = robot.get("valid") if isinstance(robot, dict) else None
        publish_state = bridge.get("publishState") if isinstance(bridge, dict) else None
        if valid is not None:
            self.robot_valid = bool(valid)
        if publish_state is not None:
            self.publish_state = int(publish_state)
        if self.robot_valid and self.publish_state == 2:
            self._publishing_ready.set()
        events: tuple[ButtonEvent, ...] = ()
        if isinstance(telemetry.get("controllerProc"), dict):
            try:
                events = self.detector.update(telemetry, timestamp)
            except ValueError as exc:
                LOG.warning("ignored malformed controller telemetry: %s", exc)
        for event in events:
            if event.side == 1 and event.input == "sw1" and event.edge == "rising":
                try:
                    self.waist.toggle_yaw(timestamp, self.latest_target_state)
                except WaistStateError as exc:
                    LOG.warning("waist yaw toggle rejected: %s", exc)
                continue
            if event.side == 1 and event.input == "sw2" and event.edge == "rising":
                self.a_clicks.clear()
                if self.palm.owns_arms and not self._tow3_fresh(timestamp):
                    LOG.warning("TOW3 authority return rejected: waiting for fresh LowCmd; press B again")
                    continue
                if self.latest_lowcmd is not None:
                    try:
                        self.palm.return_to_tow3(timestamp, self.latest_lowcmd)
                        self._facing_due_at = None
                    except PalmAuthorityError as exc:
                        LOG.warning("TOW3 authority return rejected: %s", exc)
                continue
            if event.side == 1 and event.input == "sw3" and event.edge == "rising":
                self.a_clicks.press(timestamp)
                continue
            if event.side == 1 and event.input == "joystick":
                self.palm.update_joystick(event.x, timestamp)
                continue
            key = f"side{event.side}.{event.input}"
            is_right_dummy = event.side == 1 and event.input == "sel"
            if is_right_dummy or key in self.config.buttons.dummy_selects:
                dummy(event)
                self.dummy_events.append(event)
        gesture = self.a_clicks.poll(timestamp)
        if gesture == "single":
            self.request_facing(timestamp)
        elif gesture == "double":
            if self.palm.mode in {PalmMode.TOW3, PalmMode.PALM_HOLD}:
                self.request_facing(timestamp)
            else:
                self.palm.cycle_mode(timestamp)

    @_serialized
    def request_facing(self, now: float) -> bool:
        if self.palm.mode is PalmMode.PALM_HOLD:
            if self._facing_due_at is None:
                return self.palm.activate_facing(now)
            return False
        if self.palm.mode is not PalmMode.TOW3 or not self.config.pyroki.enabled:
            return False
        state = self.latest_target_state
        if (not self._tow3_fresh(now) or state is None or self.last_target_state_at is None
                or not 0 <= now - self.last_target_state_at <= self.config.safety.lowstate_max_age):
            LOG.warning("Palm HOLD rejected: fresh LowCmd and target LowState required")
            return False
        initial = self._last_sent_command or self.latest_lowcmd
        assert initial is not None
        measured = replace(initial, motors=tuple(
            replace(m, q=state.joint_q[m.id], dq=0., tau=0.)
            if m.id in self.config.pyroki.arm_joint_ids else m for m in initial.motors))
        self._capture_arm_template(initial)
        self.palm.begin_hold(now, initial, measured)
        self._facing_due_at = now + self.config.pyroki.return_blend_seconds
        LOG.info("Palm HOLD: captured measured arms; periodic LowCmd continues; IK after hold blend")
        return True

    def _tow3_fresh(self, now: float) -> bool:
        return (self.last_lowcmd_at is not None
                and 0 <= now - self.last_lowcmd_at <= self.config.safety.lowcmd_timeout)

    def _capture_arm_template(self, command: LowCmdData) -> None:
        self._palm_arm_template = {
            m.id: replace(m, tau=0.) for m in command.motors
            if m.id in self.config.pyroki.arm_joint_ids
        }

    @_serialized
    def watchdog_tick(self, now: float | None = None) -> None:
        timestamp = time.monotonic() if now is None else now
        if not self._low_handoff or self._stop_event.is_set():
            return
        self.palm.tick(timestamp)
        if not self.palm.owns_arms and not self._tow3_fresh(timestamp):
            self.request_stop("upstream LowCmd stale")
            return
        if (self.last_authoritative_state_at is None or
                timestamp - self.last_authoritative_state_at > self.config.safety.lowstate_max_age):
            source = "validation" if self.mode is RelayMode.DUAL_SIM else "target"
            self.request_stop(f"{source} LowState stale")
            return
        if self.palm.owns_arms:
            if not self.palm.output_fresh(timestamp):
                self.request_stop("PyRoki output stale")
                return
            if self.latest_target_state is None or self.last_target_state_at is None or (
                    timestamp - self.last_target_state_at > self.config.safety.lowstate_max_age):
                self.request_stop("target LowState stale")
                return
            if self.palm.mode is PalmMode.PALM_HOLD and self._facing_due_at is not None and timestamp >= self._facing_due_at:
                self._facing_due_at = None
                if not self.palm.activate_facing(timestamp):
                    LOG.warning("Palm-facing request unavailable; keeping HOLD, press A to retry or B to return")
            command = self.latest_lowcmd
            if command is None:
                self.request_stop("PyRoki command template unavailable")
                return
            # Freeze arm gains at handoff; TOW3 arm targets/gains/torques no
            # longer influence the PyRoki-owned command.
            command = replace(command, motors=tuple(
                self._palm_arm_template.get(m.id, m) for m in command.motors))
            if not self._tow3_fresh(timestamp):
                # Do not replay stale feed-forward velocity/torque from TOW3.
                command = replace(command, motors=tuple(
                    replace(m, dq=0., tau=0.) for m in command.motors))
            try:
                command = self.waist.transform(timestamp, self.palm.transform(timestamp, command))
            except (PalmAuthorityError, WaistStateError) as exc:
                self.request_stop(f"PyRoki command rejected: {exc}")
                return
            previous = self._last_sent_command or command
            wall_ns = time.time_ns()
            command = replace(command, header=replace(command.header,
                seq=(previous.header.seq + 1) % (2**32),
                sec=wall_ns // 1_000_000_000, nanosec=wall_ns % 1_000_000_000))
            self.bridge.write_lowcmd(command)
            self._last_sent_command = command

    def request_stop(self, reason: str) -> None:
        with self._stop_lock:
            if self._stop_event.is_set():
                return
            self.stop_reason = reason
            self._forward_commands = False
            self._stop_event.set()

    def _websocket_loop(self, ip: str) -> None:
        from websockets.sync.client import connect
        uri = f"ws://{ip}:{self.config.tow3.websocket_port}"
        while not self._stop_event.is_set():
            try:
                with connect(uri, open_timeout=2.0, close_timeout=1.0) as websocket:
                    while not self._stop_event.is_set():
                        payload = json.loads(websocket.recv(timeout=self.config.safety.websocket_timeout))
                        if isinstance(payload, dict):
                            self.on_telemetry(payload)
            except Exception as exc:
                LOG.warning(
                    "TOW3 telemetry reconnect; LowCmd relay remains active: %s", exc,
                )
                self._stop_event.wait(0.5)

    def stop(self) -> None:
        with self._shutdown_lock:
            self._stop_event.set()
            thread = self._ws_thread
            if thread and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=2.0)
            self.bridge.stop()
