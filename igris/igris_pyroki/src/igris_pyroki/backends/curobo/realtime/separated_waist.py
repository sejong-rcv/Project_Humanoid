"""Prescribed waist yaw and cuRobo arm IK, with the shared hand-root API."""
import threading
from dataclasses import replace

from igris_ik.realtime.separated_waist import SeparatedWaistIK as NativeIK
from .. import _types as convert
from ..upper_body import RealtimeUpperBodyIK, UpperBodySolverConfig


class SeparatedWaistIK(RealtimeUpperBodyIK):
    def __init__(self, config=None):
        config = config or UpperBodySolverConfig(waist_mode="fixed", recovery_after_frames=0)
        if not isinstance(config, UpperBodySolverConfig) or config.third_keypoint != "torso":
            raise ValueError("use UpperBodySolverConfig with torso keypoint")
        config = replace(config, recovery_after_frames=0)
        self.native = NativeIK(config, tool_frames=("l_hand_root", "r_hand_root"))
        self.config = config
        self.sdk_limits = self.native.model.full_joint_limits()
        self._lock = threading.RLock()

    def set_waist_reference(self, q_sdk):
        with self._lock:
            self.native.set_waist_reference(convert.configuration(q_sdk).q_sdk)
