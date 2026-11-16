"""Bounded saved-alignment adapter for the existing guarded motion controller.

No publisher is created here. FK describes the joint path; zero pose residuals
are by construction, not an independent IK-accuracy measurement.
"""
import math
import time
import numpy as np

from igris_pyroki.configuration import RobotConfiguration
from igris_pyroki.constants import FIXED_SDK_INDICES
from igris_pyroki._rigid import rotate_vector, quaternion_conjugate
from igris_pyroki.geometry import Pose
from igris_pyroki.robot.trajectory import BimanualPoseSample, BimanualPoseTrajectory
from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory, PlannedArmTrajectory, PlanFailure


def ground_up(wxyz):
    orientation = Pose([0, 0, 0], wxyz).wxyz
    return rotate_vector(quaternion_conjugate(orientation), [0, 0, 1])


class SavedAlignmentPlanner:
    profile_label = 'saved_alignment_25pct_5s_hold2s'

    def __init__(self, ik, saved_start, saved_end, imu_wxyz, state_provider, *, clock=time.monotonic):
        self.ik = ik
        self.start = RobotConfiguration(saved_start).q_sdk.copy()
        self.end = RobotConfiguration(saved_end).q_sdk.copy()
        if not np.array_equal(self.start[FIXED_SDK_INDICES], self.end[FIXED_SDK_INDICES]):
            raise ValueError('saved alignment changes fixed joints')
        self.up = ground_up(imu_wxyz)
        self.state_provider = state_provider
        self.clock = clock

    def _state(self, expected):
        state = self.state_provider()
        if state is None or not 0 <= self.clock()-state.received_at_s <= .10:
            raise PlanFailure(0, ('lowstate_stale',))
        if state.imu_wxyz is None:
            raise PlanFailure(0, ('imu_unavailable',))
        angle = math.acos(float(np.clip(ground_up(state.imu_wxyz) @ self.up, -1, 1)))
        if angle > math.radians(2):
            raise PlanFailure(0, ('saved_gravity_changed',))
        if np.max(np.abs(state.q_joint-expected)) > .03:
            raise PlanFailure(0, ('saved_measured_start_changed',))
        return state

    def _collision(self, start, end):
        result = self.ik.check_self_collision_path(start, end,
            max_joint_step_rad=math.radians(.5), clearance_m=.005)
        if not result.collision_free:
            raise PlanFailure(0, ('saved_path_collision',))
        return result.min_collision_distance_m

    def validate_execution(self, plan, command):
        if command is None or np.max(np.abs(command.q_sdk-plan.command.full_q[0])) > .005:
            raise PlanFailure(0, ('saved_command_start_changed',))
        state = self._state(plan.command.full_q[0])
        self._collision(command.q_sdk, plan.command.full_q[-1])
        self._collision(state.q_joint, plan.command.full_q[-1])
        self._state(plan.command.full_q[0])

    def validate_return(self, start, end):
        state = self._state(start)
        self._collision(start, end)
        self._collision(state.q_joint, end)
        self._state(start)

    def plan(self, capture, hands, spec, limits, *, rate_hz, progress):
        del hands, spec  # This adapter is one fixed experiment, not a pose profile.
        if rate_hz != 100:
            raise ValueError('saved alignment requires 100 Hz trajectory sampling')
        start = capture.q_sdk
        if np.max(np.abs(start-self.start)) > .02:
            raise PlanFailure(0, ('saved_capture_changed',))
        state = self._state(start)
        target = self.start + .25*(self.end-self.start)
        target[FIXED_SDK_INDICES] = start[FIXED_SDK_INDICES]
        low, high = self.ik.sdk_limits
        if np.any(np.minimum(start, target) < low) or np.any(np.maximum(start, target) > high):
            raise PlanFailure(0, ('saved_joint_limit',))
        clearance = min(self._collision(start, target), self._collision(state.q_joint, target))
        t = np.minimum(np.arange(701)/500., 1.)
        blend = 6*t**5-15*t**4+10*t**3
        q = start + blend[:, None]*(target-start)
        q[500:] = target
        q[:, FIXED_SDK_INDICES] = start[FIXED_SDK_INDICES]
        velocity = float(np.max(np.abs(np.diff(q, axis=0)*rate_hz)))
        acceleration = float(np.max(np.abs(np.diff(q, n=2, axis=0)*rate_hz**2)))
        if velocity > limits.max_joint_velocity_rad_s or acceleration > limits.max_joint_acceleration_rad_s2:
            raise PlanFailure(0, ('saved_timing_exceeds_limits',))
        samples = []
        for i, row in enumerate(q):
            fk = self.ik.forward(RobotConfiguration(row))
            samples.append(BimanualPoseSample(i/rate_hz, fk.left, fk.right))
        self._state(start)  # A cold compile is not allowed to hide stale telemetry.
        progress(len(q), len(q))
        return PlannedArmTrajectory(BimanualPoseTrajectory(rate_hz, tuple(samples)),
            ArmJointTrajectory(rate_hz, q, 7., velocity, acceleration), 0., 0., clearance, 1.)
