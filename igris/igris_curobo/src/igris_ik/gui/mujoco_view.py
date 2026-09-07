"""Host MuJoCo window for the VR teleop loop: measured robot plus EE/target frames.

Additive next to the viser monitor and read-only -- kinematics alone (``mj_kinematics``, no
physics, no actuators), the joints written straight from the robot state stream. Thin RGB
triads are the measured wrist_connector (the IK tool frame), thick ones the VR hand targets.

The robot is drawn standing in the gravity-aligned frame ``G``: the base carries the pelvis
tilt read off the sim IMU and is dropped until the lowest foot corner rests on the floor (in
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

from igris_ik.geometry import Pose
from igris_ik.realtime.gravity import conjugate_wxyz, tilt_quaternion
from igris_ik.sim.mujoco_model import (
    PELVIS_WORLD_Z,
    _add_pose_frame,
    load_fixed_hand_model,
)

SYNC_PERIOD_S = 1.0 / 30.0
HAND_BODIES = ("l_wrist_connector", "r_wrist_connector")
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


def floor_ids(model) -> tuple[int, tuple[int, ...]]:
    """The base body id and the foot geom ids :func:`_place_on_floor` needs."""
    feet = {
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in FOOT_BODIES
    }
    return (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link"),
        tuple(g for g in range(model.ngeom) if int(model.geom_bodyid[g]) in feet),
    )


def _place_on_floor(model, data, base_id, foot_geom_ids, imu_quat) -> None:
    """Tilt the base like the real pelvis, then drop it until the lowest foot corner is z=0.

    Leaves ``data`` at the placed kinematics. The tilt is ``R_GP``, the same quaternion
    ``RobotMonitor._pelvis_wxyz`` hands viser's ``/igris/pelvis`` frame, on the same
    usable-IMU rule as ``RobotMonitor._imu_quat``.
    """
    usable = imu_quat is not None and float(np.linalg.norm(imu_quat)) >= 1e-9
    model.body_quat[base_id] = (
        conjugate_wxyz(tilt_quaternion(imu_quat)) if usable else (1.0, 0.0, 0.0, 0.0)
    )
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
        self._base_id, self._foot_geom_ids = floor_ids(self.model)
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

    def sync(self, q_sdk, targets, imu_quat) -> None:
        """Redraw, at most every :data:`SYNC_PERIOD_S`. ``targets`` is ``None`` before frame 1."""
        now = time.monotonic()
        if now - self._synced_at < SYNC_PERIOD_S:
            return
        self._synced_at = now
        self.data.qpos[self._qpos_addresses] = q_sdk
        _place_on_floor(
            self.model, self.data, self._base_id, self._foot_geom_ids, imu_quat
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
                    _add_pose_frame(
                        scene,
                        Pose(origin + pose.position, pose.wxyz),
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
