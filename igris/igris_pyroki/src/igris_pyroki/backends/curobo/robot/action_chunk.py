"""Wrap the existing horizon-wide cuRobo IK and C1 temporal fit."""
from igris_ik.robot.action_chunk import ActionChunkIK as NativeIK, PoseActionChunk, JointActionChunk
from igris_ik.robot.trajectory_planner import PlanFailure as NativeFailure
from igris_pyroki.robot.trajectory_planner import PlanFailure
from .. import _types as convert
from ..realtime.separated_waist import SeparatedWaistIK

__all__ = ["ActionChunkIK", "PoseActionChunk", "JointActionChunk"]


class ActionChunkIK:
    def __init__(self, ik, **kwargs):
        if not isinstance(ik, SeparatedWaistIK):
            raise ValueError("use the cuRobo SeparatedWaistIK adapter")
        self.ik = ik
        self.native = NativeIK(ik.native, **kwargs)

    def plan(self, q_start, dq_start, chunk, *, joint_offsets=None):
        with self.ik._lock:
            try:
                return self.native.plan(convert.configuration(q_start).q_sdk, dq_start, chunk,
                                        joint_offsets=joint_offsets)
            except NativeFailure as exc:
                raise PlanFailure(exc.sample_index, exc.reasons) from exc
