"""Right EE as a virtual-object handle; pure mapping without transport."""
import numpy as np
from .bimanual_virtual_object import compose_pose_wxyz_xyz,invert_pose_wxyz_xyz


def object_goal_from_ee_delta(current_ee, captured_ee, captured_object, *, ignore_box_roll=False):
    """World translation delta and spatial rotation delta, no rotating lever arm.

    Capture is continuous. Pure EE rotation rotates the object about its own
    center; changing width never changes this input reference.
    """
    result=compose_pose_wxyz_xyz(
        compose_pose_wxyz_xyz(current_ee,invert_pose_wxyz_xyz(captured_ee)),captured_object)
    result[4:]=np.asarray(captured_object)[4:]+np.asarray(current_ee)[4:]-np.asarray(captured_ee)[4:]
    if ignore_box_roll:
        # R_goal = R_capture * swing * twist_X. Remove the right-side local
        # box-X twist; no Euler angles or EE-local-axis assumptions.
        zero=np.zeros(3)
        reference=np.r_[np.asarray(captured_object)[:4],zero]
        relative=compose_pose_wxyz_xyz(invert_pose_wxyz_xyz(reference),np.r_[result[:4],zero])
        twist=np.array([relative[0],relative[1],0.,0.])
        norm=np.linalg.norm(twist)
        # At a 180-degree perpendicular swing twist is undefined: retain
        # the swing with identity twist instead of normalizing noise.
        twist=twist/norm if norm>1e-8 else np.array([1.,0,0,0])
        swing=compose_pose_wxyz_xyz(relative,invert_pose_wxyz_xyz(np.r_[twist,zero]))
        result[:4]=compose_pose_wxyz_xyz(reference,swing)[:4]
    return result
