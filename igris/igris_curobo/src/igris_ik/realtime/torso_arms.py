"""Torso-frame arm IK. Waist commands are owned by the caller, never by IK."""
from dataclasses import replace
import numpy as np

from igris_ik.ik import UpperBodyIK, _ZERO_POSE
from igris_ik.ik_config import IKConfig, WAIST_JOINTS
from igris_ik.robot_geometry import RobotGeometry
from igris_ik.vendor_limits import coupled_halfspaces


class TorsoArmIK(UpperBodyIK):
    def __init__(self, config=IKConfig(), *, tool_frames=None):
        super().__init__(replace(config, base_link='torso', waist_mode='fixed', neck_mode='fixed',
                                 third_keypoint='torso',
                                 head_axes_weight=(0.,)*6, torso_axes_weight=(0.,)*6),
                         tool_frames=tool_frames)
        self.full_geometry = RobotGeometry(self.config.self_collision_buffer_m)
        self._waist_limits = np.array(self.model.full_joint_limits())[:, :3]
        self._waist_halfspaces = coupled_halfspaces(list(WAIST_JOINTS))

    def _third_goal(self, targets):
        # Head/torso entries are buffer placeholders, not tasks or acceptance gates.
        return 'torso', _ZERO_POSE

    def _configuration_result(self, q_out, targets, constraints, started, use_global):
        # Safety is evaluated at the prescribed full posture, outside the arm cost.
        extra = ()
        a, b = self._waist_halfspaces
        if (np.any(q_out[:3] < self._waist_limits[0]) or np.any(q_out[:3] > self._waist_limits[1])
                or np.any(a @ q_out[:3] > b+1e-6)):
            extra += ('joint_limits',)
        if self.config.self_collision_check:
            physical = q_out + self.model._joint_offsets
            reason = self.full_geometry.command_guard(physical, physical)
            if reason:
                extra += (reason,)
        return super()._configuration_result(q_out, targets, (*constraints, *extra), started, use_global)
