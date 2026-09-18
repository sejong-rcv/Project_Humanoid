"""Six-wrist-axis wrappers retaining cuRobo orientation and axis-only costs."""
from igris_ik.hand_ik import HandIKConfig, WRIST_CONFIG, WRIST_AXIS_CONFIG
from igris_pyroki.solver_interfaces import WristOrientationSolver, WristAxisAlignmentSolver
from .solver import HandIK


class WristOrientationIK(HandIK, WristOrientationSolver):
    native_name = "WristOrientationIK"

    def __init__(self, config=None):
        config = config or WRIST_CONFIG
        if (not isinstance(config, HandIKConfig) or config.joint_set != "wrists"
                or any(config.position_axes_weight) or not all(config.rotation_axes_weight)):
            raise ValueError("wrist orientation requires wrists-only orientation costs")
        super().__init__(config)


class WristAxisAlignmentIK(HandIK, WristAxisAlignmentSolver):
    native_name = "WristAxisAlignmentIK"

    def __init__(self, config=None):
        config = config or WRIST_AXIS_CONFIG
        if (not isinstance(config, HandIKConfig) or config.joint_set != "wrists"
                or any(config.position_axes_weight) or config.rotation_axes_weight[2] != 0
                or not all(config.rotation_axes_weight[:2])):
            raise ValueError("wrist axis alignment requires wrists-only axis costs")
        super().__init__(config)
