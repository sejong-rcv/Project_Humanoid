from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
import math
from typing import Any


@dataclass(frozen=True)
class ButtonEvent:
    side: int
    input: str
    edge: str
    value: float
    timestamp: float
    x: float = 0.0
    y: float = 0.0


class ButtonDisposition(Enum):
    NO_LOCAL_ACTION = auto()


def dummy(event: ButtonEvent) -> ButtonDisposition:
    return ButtonDisposition.NO_LOCAL_ACTION


on_side0_sel = dummy
on_side1_sel = dummy


class ControllerFrameError(ValueError):
    pass


class ControllerEdgeDetector:
    DIGITAL = ("sw1", "sw2", "sw3", "sel")

    def __init__(self, *, joystick_deadband: float, joystick_max_hz: float):
        self.deadband = joystick_deadband
        self.joystick_period = 1.0 / joystick_max_hz
        self._previous: tuple[dict[str, Any], ...] | None = None
        self._last_joystick = [-math.inf, -math.inf]

    @property
    def latest_sides(self) -> tuple[dict[str, Any], ...] | None:
        return self._previous

    def _parse(self, telemetry: dict[str, Any]) -> tuple[dict[str, Any], ...]:
        try:
            sides = telemetry["controllerProc"]["sides"]
            if not isinstance(sides, list) or len(sides) < 2:
                raise TypeError("two sides required")
            parsed = []
            for side in sides[:2]:
                parsed.append({
                    "id": int(side["id"]), "online": bool(side["online"]),
                    "fault": int(side["fault"]),
                    "sw1": int(side["sw1"]), "sw2": int(side["sw2"]),
                    "sw3": int(side["sw3"]), "sel": int(side["sel"]),
                    "trigger": float(side["trigger"]),
                    "x": float(side["x"]), "y": float(side["y"]),
                })
            return tuple(parsed)
        except (KeyError, TypeError, ValueError) as exc:
            raise ControllerFrameError(f"invalid controllerProc.sides frame: {exc}") from exc

    def update(self, telemetry: dict[str, Any], now: float) -> tuple[ButtonEvent, ...]:
        current = self._parse(telemetry)
        previous = self._previous
        self._previous = current
        if previous is None:
            return ()
        events: list[ButtonEvent] = []
        for side_index, (old, new) in enumerate(zip(previous, current)):
            for name in self.DIGITAL:
                was_pressed = bool(old[name])
                is_pressed = bool(new[name])
                if was_pressed != is_pressed:
                    events.append(ButtonEvent(side_index, name,
                                              "rising" if is_pressed else "falling",
                                              float(is_pressed), now))
            if old["trigger"] != new["trigger"]:
                events.append(ButtonEvent(side_index, "trigger", "analog",
                                          new["trigger"], now))
            magnitude = math.hypot(new["x"], new["y"])
            moved = old["x"] != new["x"] or old["y"] != new["y"]
            due = now - self._last_joystick[side_index] >= self.joystick_period
            if magnitude < self.deadband and math.hypot(old["x"], old["y"]) >= self.deadband:
                events.append(ButtonEvent(side_index, "joystick", "analog", 0.0,
                                          now, x=0.0, y=0.0))
            if magnitude >= self.deadband and due and (moved or magnitude > 0):
                events.append(ButtonEvent(side_index, "joystick", "analog", magnitude,
                                          now, x=new["x"], y=new["y"]))
                self._last_joystick[side_index] = now
        return tuple(events)
