"""Native cuRobo controller and its matching command/state records.

These are the existing ZMQ controller contracts, not LowState/LowCmd snapshots.
Re-export together so callers cannot accidentally substitute incompatible records.
"""
from igris_ik.realtime.robot_control import ArmController, ControlConfig
from igris_ik.realtime.robot_io import RobotState, RobotCommand

__all__ = ["ArmController", "ControlConfig", "RobotState", "RobotCommand"]
