"""Prescribe waist posture from torso yaw, then solve only the fourteen arm axes."""
from dataclasses import replace
import math

import numpy as np

from igris_ik.configuration import RobotConfiguration
from igris_ik.constants import URDF_JOINT_NAMES, UPPER_BODY_SDK_INDICES
from igris_ik.geometry import Pose, UpperBodyTargets
from igris_ik.ik import UpperBodyIK, _configuration
from igris_ik.ik_config import WAIST_JOINTS
from igris_ik.realtime.retarget import _yaw_rad, _wrap
from igris_ik.vendor_limits import coupled_halfspaces


class SeparatedWaistIK(UpperBodyIK):
    def __init__(self, config, *, tool_frames=None):
        if config.waist_mode != 'fixed' or config.neck_mode != 'fixed':
            raise ValueError('separated waist requires fixed waist/neck kinematics')
        super().__init__(replace(config, head_axes_weight=(0.,)*6, torso_axes_weight=(0.,)*6),
                         tool_frames=tool_frames)
        self._waist_reference = None
        self._waist_halfspaces = coupled_halfspaces(list(WAIST_JOINTS))
        self._waist_bounds = np.column_stack(self.model.full_joint_limits())[:3]

    def set_waist_reference(self, q_sdk):
        """Keep clutched motor roll/pitch; only HMD yaw prescribes subsequent turns."""
        with self._lock:
            self._waist_reference = RobotConfiguration.from_sdk(q_sdk).q_sdk[:3].copy()

    def forward(self, q_sdk):
        # Queries (calibration/targets/hold) must use the supplied waist, not the
        # most recent solve's temporary locked waist. Offsets remain physical angles.
        q = _configuration(q_sdk).q_sdk
        with self._lock:
            poses = self.model.forward_full(q)
        return UpperBodyTargets(left=Pose(*poses[self.hand_tool_frames[0]]),
                                right=Pose(*poses[self.hand_tool_frames[1]]),
                                head=Pose(*poses['head']), torso=Pose(*poses['torso']))

    def _lock_configuration(self, q):
        values = self.model.locked_joint_values
        if any(abs(q[URDF_JOINT_NAMES.index(n)]-v)>1e-9 for n,v in values.items()):
            self.lock_to(q, preserve_warm_start=True)

    def solve(self, q_sdk, targets, *, elbow_targets=None):
        if targets.torso is None:
            raise ValueError('separated waist needs an explicit torso yaw reference')
        with self._lock:
            q = _configuration(q_sdk).q_sdk.copy()
            if self._waist_reference is not None:
                q[1:3] = self._waist_reference[1:3]
            # SDK positive waist yaw rotates in the negative geometric yaw direction.
            # Computing the difference through FK includes locked roll/pitch and backlash.
            q[0] -= _wrap(_yaw_rad(targets.torso.wxyz)-_yaw_rad(self.forward(q).torso.wxyz))
            self._lock_configuration(q)
            result = super().solve(q, targets, elbow_targets=elbow_targets)
            constraints = self._waist_constraints(q)
            if constraints:
                result = replace(result, success=False, constraints_satisfied=False,
                                 reasons=(*result.reasons, *constraints))
            return result

    def _waist_constraints(self, q):
        a,b = self._waist_halfspaces
        if (np.any(q[:3]<self._waist_bounds[:,0]) or np.any(q[:3]>self._waist_bounds[:,1]) or
                np.any(a @ q[:3]>b+1e-6)):
            return ('joint_limits',)
        return ()

    def _static_constraints(self, q_sdk):
        self._lock_configuration(q_sdk)
        return (*super()._static_constraints(q_sdk), *self._waist_constraints(q_sdk))

    def check_configuration(self, q_sdk, targets, *, update_warm_start=False):
        with self._lock:
            q = _configuration(q_sdk).q_sdk
            self._lock_configuration(q)
            return super().check_configuration(q_sdk, targets, update_warm_start=update_warm_start)

    def check_motion(self, previous, candidate, targets):
        """Prescribed waist and solved arms share the original rate and collision gates."""
        with self._lock:
            q = _configuration(candidate).q_sdk
            start = _configuration(previous).q_sdk
            result = self.check_configuration(q, targets)
            indices = UPPER_BODY_SDK_INDICES
            bounds = np.array([self.config.velocity_limit_rad_s['waist' if i<3 else 'arm']
                               for i in indices])*self.config.control_dt_s
            delta = q[indices]-start[indices]
            if np.any(np.abs(delta)>bounds):
                return replace(result, success=False, constraints_satisfied=False,
                               reasons=(*result.reasons, 'joint_step_limit'))
            try:
                samples = max(1, math.ceil(np.max(np.abs(delta))/.01))
                for alpha in np.linspace(0.,1.,samples+1):
                    point = q.copy();point[indices] = start[indices]+alpha*delta
                    constraints = self._static_constraints(point)
                    if constraints:
                        return replace(result, success=False, constraints_satisfied=False,
                                       collision_free=not any('collision' in n for n in constraints),
                                       reasons=(*result.reasons, *constraints, 'motion_path'))
            finally:
                self._lock_configuration(q)
            return result
