"""cuRobo URDF-based contact calibration, returning shared IGRIS frame records."""
from igris_ik.palm_contact import rcv_friction_clamp_frames as native_frames
from igris_pyroki.palm_contact import (
    FrictionClampFrame, RcvFrictionClampFrames, PalmContactConfig, PalmContactModel,
    friction_clamp_frame_from_landmarks,
)
from . import _types as convert

__all__ = ["rcv_friction_clamp_frames", "FrictionClampFrame", "RcvFrictionClampFrames",
           "PalmContactConfig", "PalmContactModel", "friction_clamp_frame_from_landmarks"]


def rcv_friction_clamp_frames(urdf, q_sdk):
    frames = native_frames(urdf, convert.configuration(q_sdk))
    def frame(value):
        return FrictionClampFrame(convert.public_pose(value.pose), value.approach_axis,
                                  value.palm_normal, value.dip_hinge_axis, value.finger_axis)
    return RcvFrictionClampFrames(frame(frames.left), frame(frames.right))
