"""Host MuJoCo window for the VR teleop loop: measured robot plus EE/target frames.

Additive next to the viser monitor and read-only -- kinematics alone (``mj_kinematics``, no
physics, no actuators), the joints written straight from the robot state stream. Thin RGB
triads are the measured URDF end effector (the IK tool frame), thick ones the VR hand targets.

The robot is drawn standing in the gravity-aligned frame ``G``: the base carries the pelvis
tilt (the sim IMU sits on the torso, so the measured waist angle comes back out of it before
it is drawn) and is dropped until the lowest foot corner rests on the floor (in
``WALK_LOW`` the legs bend, so a base pinned at :data:`PELVIS_WORLD_Z` floats). The state
stream has no odometry, so the base x/y stay at the origin and the robot never walks away.
"""

from __future__ import annotations

import itertools
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

from igris_ik.assets import HAND_TOOL_FRAMES
from igris_ik.geometry import Pose, conjugate_wxyz, multiply_wxyz
from igris_ik.realtime.gravity import pelvis_wxyz_from_torso_imu
from igris_ik.sim.mujoco_model import (
    PELVIS_WORLD_Z,
    _add_pose_frame,
    load_fixed_hand_model,
)

SYNC_PERIOD_S = 1.0 / 30.0
HAND_BODIES = HAND_TOOL_FRAMES
FOOT_BODIES = ("l_foot_original", "r_foot_original")
# the eight +-1 corners of a geom AABB, as rows
_CORNER_SIGNS = np.asarray(list(itertools.product((-1.0, 1.0), repeat=3)))


def _style(model) -> None:
    """Light robot, dark hands, lit scene -- the URDF ships near-black translucent geoms."""
    model.vis.headlight.ambient[:] = [0.55, 0.55, 0.55]
    model.vis.headlight.diffuse[:] = [0.85, 0.85, 0.85]
    model.vis.headlight.specular[:] = [0.18, 0.18, 0.18]
    for geom_id in range(model.ngeom):
        if mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) == "floor":
            continue
        body = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
        ) or ""
        model.geom_matid[geom_id] = -1
        model.geom_rgba[geom_id] = (
            [0.15, 0.15, 0.15, 1.0] if "_hand" in body else [0.75, 0.75, 0.78, 1.0]
        )


def floor_ids(model) -> tuple[int, int, tuple[int, ...]]:
    """The base body id, the torso body id and the foot geom ids the placement needs."""
    feet = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in FOOT_BODIES
    }
    return (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"),
        # "torso" is the body the sim's IMU site hangs off, i.e. what the IMU measures
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso"),
        tuple(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in feet),
    )


def torso_in_pelvis_wxyz(model, data, torso_id, base_id) -> np.ndarray:
    """The torso's rotation in the pelvis frame for the current ``data.qpos``: the waist angle.

    The base is put back at identity first, so nothing but the waist joints shows up here.
    Leaves ``data`` at that (upright) kinematics -- :func:`_place_on_floor` redoes it.
    """
    model.body_quat[base_id] = (1.0, 0.0, 0.0, 0.0)
    mujoco.mj_kinematics(model, data)
    return multiply_wxyz(conjugate_wxyz(data.xquat[base_id]), data.xquat[torso_id])


def _place_on_floor(model, data, base_id, foot_geom_ids, base_wxyz) -> None:
    """Tilt the base by ``base_wxyz``, then drop it until the lowest foot corner is z=0.

    Leaves ``data`` at the placed kinematics. ``base_wxyz`` is ``R_GP``, the same quaternion
    ``RobotMonitor`` hands viser's ``/igris/pelvis`` frame.
    """
    model.body_quat[base_id] = base_wxyz
    # x/y stay at the origin: the state stream carries joints and the IMU, no odometry
    model.body_pos[base_id] = (0.0, 0.0, PELVIS_WORLD_Z)
    mujoco.mj_kinematics(model, data)
    lowest = min(
        float(
            (
                (model.geom_aabb[geom_id, :3] + _CORNER_SIGNS * model.geom_aabb[geom_id, 3:])
                @ data.geom_xmat[geom_id].reshape(3, 3).T
                + data.geom_xpos[geom_id]
            )[:, 2].min()
        )
        for geom_id in foot_geom_ids
    )
    model.body_pos[base_id, 2] -= lowest
    mujoco.mj_kinematics(model, data)


class MujocoTeleopView:
    """A passive viewer on the fixed-hand model, redrawn from the measured state at 30 Hz."""

    def __init__(self) -> None:
        bundle = load_fixed_hand_model()
        self.model = bundle.model
        _style(self.model)
        self.data = mujoco.MjData(self.model)
        self._qpos_addresses = np.asarray(bundle.qpos_addresses)
        self._hand_ids = tuple(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in HAND_BODIES
        )
        self._base_id, self._torso_id, self._foot_geom_ids = floor_ids(self.model)
        self._synced_at = 0.0
        # launch_passive's GUI thread is a daemon and Handle.close() only asks it to exit;
        # its GL teardown then races interpreter shutdown (GLXBadContext, exit 139) unless
        # close() joins it -- the handle does not expose the thread, so it is caught here
        before = set(threading.enumerate())
        self.viewer = mujoco.viewer.launch_passive(self.model, self.data)
        self._gui_threads = [t for t in threading.enumerate() if t not in before]
        with self.viewer.lock():
            camera = self.viewer.cam
            camera.lookat[:] = [0.0, 0.0, 0.9]
            camera.distance = 2.5
            camera.azimuth = 180.0  # from +x, so the robot's front faces the camera
            camera.elevation = -15.0

    def sync(self, q_sdk, targets, imu_quat, *, target_frame='gravity') -> None:
        """Redraw, at most every :data:`SYNC_PERIOD_S`. ``targets`` is ``None`` before frame 1."""
        now = time.monotonic()
        if now - self._synced_at < SYNC_PERIOD_S:
            return
        self._synced_at = now
        self.data.qpos[self._qpos_addresses] = q_sdk
        # the IMU sits on the torso, so the waist angle comes back out of its reading
        usable = imu_quat is not None and float(np.linalg.norm(imu_quat)) >= 1e-9
        base_wxyz = (
            pelvis_wxyz_from_torso_imu(
                imu_quat,
                torso_in_pelvis_wxyz(self.model, self.data, self._torso_id, self._base_id),
            )
            if usable
            else (1.0, 0.0, 0.0, 0.0)
        )
        _place_on_floor(
            self.model, self.data, self._base_id, self._foot_geom_ids, base_wxyz
        )
        # the placed world is G itself, so the stream's G targets only need the base origin
        origin = self.data.xpos[self._base_id]
        with self.viewer.lock():
            scene = self.viewer.user_scn
            scene.ngeom = 0
            for body_id in self._hand_ids:
                _add_pose_frame(
                    scene,
                    Pose(self.data.xpos[body_id], self.data.xquat[body_id]),
                    0.10,
                    0.004,
                    pelvis_offset=False,
                )
            if targets is not None:
                for pose in (targets.left, targets.right):
                    if target_frame == 'torso':
                        from igris_ik.geometry import multiply_wxyz
                        rotation = self.data.xmat[self._torso_id].reshape(3, 3)
                        display = Pose(self.data.xpos[self._torso_id] + rotation @ pose.position,
                                       multiply_wxyz(self.data.xquat[self._torso_id], pose.wxyz))
                    else:
                        display = Pose(origin + pose.position, pose.wxyz)
                    _add_pose_frame(
                        scene,
                        display,
                        0.14,
                        0.008,
                        pelvis_offset=False,
                    )
        self.viewer.sync()  # locks internally -- must not be called while holding the lock

    def is_running(self) -> bool:
        return self.viewer.is_running()

    def close(self) -> None:
        self.viewer.close()
        for thread in self._gui_threads:
            thread.join(timeout=2.0)
