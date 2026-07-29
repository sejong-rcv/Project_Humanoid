from __future__ import annotations

from .models import ControllerState


class GraspStateMachine:
    def __init__(self) -> None:
        self.state = ControllerState.OPEN

    def fault(self) -> ControllerState:
        self.state = ControllerState.FAULT
        return self.state

    def reset_fault(self) -> ControllerState:
        if self.state is ControllerState.FAULT:
            self.state = ControllerState.OPEN
        return self.state

    def update(
        self, command: str, contact: bool, has_fault: bool = False
    ) -> ControllerState:
        if has_fault or command == "fault":
            return self.fault()
        if self.state is ControllerState.FAULT:
            return self.state
        if command == "open":
            self.state = ControllerState.OPEN
        elif command == "release":
            self.state = ControllerState.RELEASE
        elif command == "hold":
            if self.state in (
                ControllerState.CONTACT_DETECTED,
                ControllerState.COMPLIANT_GRASP,
                ControllerState.HOLD,
            ):
                self.state = ControllerState.HOLD
        elif command == "comply":
            if self.state in (
                ControllerState.CONTACT_DETECTED,
                ControllerState.COMPLIANT_GRASP,
            ):
                self.state = ControllerState.COMPLIANT_GRASP
        elif command == "close":
            if self.state in (ControllerState.OPEN, ControllerState.RELEASE):
                self.state = ControllerState.APPROACH
            elif self.state is ControllerState.APPROACH:
                self.state = ControllerState.SLOW_CLOSE
            elif self.state is ControllerState.SLOW_CLOSE and contact:
                self.state = ControllerState.CONTACT_DETECTED
            elif self.state is ControllerState.CONTACT_DETECTED:
                self.state = ControllerState.COMPLIANT_GRASP
            elif self.state is ControllerState.COMPLIANT_GRASP and not contact:
                self.state = ControllerState.SLOW_CLOSE
        else:
            raise ValueError(f"unknown command: {command}")
        return self.state
