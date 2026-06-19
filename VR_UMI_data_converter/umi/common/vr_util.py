import os
import json
import pathlib
import numpy as np
import scipy.spatial.transform as st
from umi.common.pose_util import pos_rot_to_mat, mat_to_pose, transform_pose
from umi.common.interpolation_util import PoseInterpolator


def load_vr_trajectory(recording_dir):
    """Parse one VR recording's trajectory.json into per-stream arrays.

    Returns a dict with:
      left_pos/right_pos   (N,3)  Unity position (meters)
      left_quat/right_quat (N,4)  Unity rotation, xyzw
      left_t/right_t       (N,)   per-controller recording_time_since_start
      img_paths            list[str] absolute paths to the saved PNGs
      img_t                (N,)   image capture time in the recording clock
    """
    recording_dir = pathlib.Path(os.path.expanduser(recording_dir)).absolute()
    with open(recording_dir / 'trajectory.json') as f:
        d = json.load(f)
    traj = d['trajectory']
    # image_png paths are relative to the parent of the recording dir
    img_root = recording_dir.parent
    cam_key = d['saved_camera'] + '_camera'  # e.g. 'left_camera'

    def vec3(o):
        return [o['x'], o['y'], o['z']]

    def quat(o):
        return [o['x'], o['y'], o['z'], o['w']]

    out = {
        'left_pos': [], 'left_quat': [], 'left_t': [],
        'right_pos': [], 'right_quat': [], 'right_t': [],
        'img_paths': [], 'img_t': [],
    }
    for e in traj:
        for name in ('left', 'right'):
            c = e[name + '_controller']
            out[name + '_pos'].append(vec3(c['position']))
            out[name + '_quat'].append(quat(c['rotation_xyzw']))
            out[name + '_t'].append(c['recording_time_since_start'])
        out['img_paths'].append(str(img_root / e['saved_camera_image']['image_png']))
        cam = e[cam_key]
        if cam.get('has_camera_time_since_record_start', False):
            out['img_t'].append(cam['camera_time_since_record_start'])
        else:
            out['img_t'].append(e['saved_camera_image']['recording_time_since_start'])

    for k in ('left_pos', 'left_quat', 'left_t',
              'right_pos', 'right_quat', 'right_t', 'img_t'):
        out[k] = np.asarray(out[k], dtype=np.float64)
    return out


UNITY_TO_RH = np.diag([1.0, 1.0, -1.0])  # flip Z: left-handed -> right-handed


def unity_pose_to_base(pos, quat_xyzw, tx_base_unity=None):
    """Unity (LH, +Y up) pose -> (N,6) pos+axis_angle in the robot base frame.

    tx_base_unity: optional 4x4 homogeneous transform applied AFTER the LH->RH
    flip, so it must be expressed in the right-handed frame (not Unity's LH
    frame). Default None = identity.
    """
    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
    quat_xyzw = np.asarray(quat_xyzw, dtype=np.float64).reshape(-1, 4)
    S = UNITY_TO_RH
    pos_rh = pos @ S.T
    R_u = st.Rotation.from_quat(quat_xyzw).as_matrix()   # (N,3,3)
    R_rh = S[None] @ R_u @ S[None]                       # S R S
    pose = mat_to_pose(pos_rot_to_mat(pos_rh, st.Rotation.from_matrix(R_rh)))
    if tx_base_unity is not None:
        pose = transform_pose(np.asarray(tx_base_unity), pose)
    return pose


def build_output_clock(t_start, t_end, hz):
    """Uniform timeline at `hz` Hz: t_start, t_start+1/hz, ..., up to the last
    grid point <= t_end (floor-inclusive, so the final point may be < t_end)."""
    n = int(np.floor((t_end - t_start) * hz)) + 1
    return t_start + np.arange(n) / hz


def match_nearest_image(img_t, out_t):
    """For each output time, index of the nearest image-capture time (copy/hold)."""
    img_t = np.asarray(img_t)
    out_t = np.asarray(out_t)
    idx = np.searchsorted(img_t, out_t)
    idx = np.clip(idx, 1, len(img_t) - 1)
    left_closer = np.abs(out_t - img_t[idx - 1]) <= np.abs(out_t - img_t[idx])
    idx = np.where(left_closer, idx - 1, idx)
    return idx.astype(np.int64)


def resample_poses(pose_t, poses6, out_t):
    """Interpolate (N,6) pos+axis_angle poses onto out_t (Slerp rotation)."""
    interp = PoseInterpolator(np.asarray(pose_t), np.asarray(poses6))
    return interp(np.asarray(out_t))
