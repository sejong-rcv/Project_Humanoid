"""The optional backend must work without importing JAX or the native SDK."""
import importlib
import os
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("igris_ik")

from igris_pyroki import HandPoses, Pose, RobotConfiguration
from igris_pyroki.result import IKResult, UpperBodyIKResult


def test_backend_import_and_pipeline_import_do_not_load_jax_or_cuda():
    code = """
import sys
from igris_pyroki.backends import curobo
from igris_pyroki import solve_ground_aligned_facing_palms, solve_parallel_palm_twist
from igris_pyroki.realtime import FixedWaistUpperBodyAdapter
from igris_pyroki.backends.curobo.robot import BimanualTrajectoryPlanner, TrajectoryExecutor
assert not {'jax', 'pyroki', 'torch', 'igris_c_sdk'} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-c", code], check=True, env=os.environ.copy())


def test_all_wrapped_algorithm_modules_are_importable():
    from igris_pyroki.backends import curobo
    for name in curobo.__all__:
        assert getattr(curobo, name) is not None
    for module in ("robot.action_chunk", "realtime.robot_control", "realtime.retarget",
                   "realtime.cartesian", "realtime.gravity", "palm_contact"):
        value = importlib.import_module(f"igris_pyroki.backends.curobo.{module}")
        for name in value.__all__:
            assert getattr(value, name) is not None


class NativeHand:
    def __init__(self, config, **kwargs):
        from igris_ik.configuration import RobotConfiguration as Configuration
        from igris_ik.geometry import HandPoses as Hands, Pose as NativePose
        self.config = config
        self.sdk_limits = (-np.ones(31) * 3, np.ones(31) * 3)
        self.q = Configuration(np.zeros(31))
        self.hands = Hands(NativePose([.3, .2, .5], [1, 0, 0, 0]),
                           NativePose([.3, -.2, .5], [1, 0, 0, 0]))
        self.reset_q = None
        self.failure = False
        self._lock = threading.RLock()
        self._prev_solution = None
        self._prev_velocity = None
        self._local_failures = 0

    def _ensure_lock(self, q):
        pass

    def default_configuration(self):
        return self.q

    def reset(self, q=None):
        self.reset_q = q

    def prime(self, q):
        self.reset_q = q
        self._prev_solution = q

    def warmup(self, q):
        self.reset_q = q

    def forward(self, q):
        assert isinstance(q, type(self.q))
        return self.hands

    def forward_upper_body(self, q):
        from igris_ik.geometry import UpperBodyTargets
        return UpperBodyTargets(self.hands.left, self.hands.right, torso=self.hands.left)

    def constraint_reasons(self, q):
        return ("joint_limits",) if self.failure else ()

    def solve(self, q, left, right):
        from igris_ik.result import HandIKDiagnostics, SolveResult
        assert isinstance(q, type(self.q)) and isinstance(left, type(self.hands.left))
        self.last_targets = (left, right)
        return SolveResult(q, not self.failure, True,
                           ("joint_limits",) if self.failure else (),
                           HandIKDiagnostics(.001, 0., 0., 0., 0., False),
                           constraints_satisfied=not self.failure)


def hand_solver(monkeypatch):
    from igris_ik import hand_ik
    monkeypatch.setattr(hand_ik, "BimanualIK", NativeHand)
    from igris_pyroki.backends.curobo import BimanualIK
    ik = BimanualIK()
    monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: .02)
    return ik


def test_shared_types_seed_delta_and_failure_contract(monkeypatch):
    ik = hand_solver(monkeypatch)
    from igris_pyroki import PoseDelta
    q = RobotConfiguration(np.linspace(-.1, .1, 31))
    ik.reset(q)
    np.testing.assert_array_equal(ik.native.reset_q.q_sdk, q.q_sdk)
    hands = ik.forward(q)
    assert isinstance(hands, HandPoses)
    result = ik.solve_delta(q, PoseDelta([.01, 0, 0], [1, 0, 0, 0]),
                            PoseDelta.identity(), reference="current")
    assert isinstance(result, IKResult) and result.success
    np.testing.assert_allclose(ik.native.last_targets[0].position, hands.left.position + [.01, 0, 0])
    np.testing.assert_array_equal(result.q_sdk, q.q_sdk)
    assert result.diagnostics.min_collision_distance_m == .02
    assert not result.diagnostics.used_global
    ik.native.failure = True
    result = ik.solve(q, hands.left, hands.right)
    assert not result.success and not result.feasible
    assert result.collision_free and result.reasons == ("joint_limits",)
    with pytest.raises(ValueError):
        ik.solve(q, object(), hands.right)


def test_existing_realtime_adapter_accepts_curobo(monkeypatch):
    from igris_ik import hand_ik
    monkeypatch.setattr(hand_ik, "BimanualIK", NativeHand)
    from igris_pyroki.backends.curobo import RealtimeBimanualIK
    from igris_pyroki.realtime import FixedWaistUpperBodyAdapter
    ik = RealtimeBimanualIK()
    monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: .02)
    adapter = FixedWaistUpperBodyAdapter(ik)
    q = ik.default_configuration()
    result = adapter.solve(q, adapter.forward(q))
    assert isinstance(result, UpperBodyIKResult) and result.success


def test_wrist_types_reject_arm_and_position_cost_configs():
    from igris_pyroki.backends.curobo import HandIKConfig, WristOrientationIK, WristAxisAlignmentIK
    for cls in (WristOrientationIK, WristAxisAlignmentIK):
        with pytest.raises(ValueError, match="wrists-only"):
            cls(HandIKConfig())
        with pytest.raises(ValueError, match="wrists-only"):
            cls(HandIKConfig(joint_set="wrists"))


def test_existing_palm_stages_accept_wrapped_wrist_and_arm_families(monkeypatch):
    from igris_ik import hand_ik
    for name in ("WristAxisAlignmentIK", "WristOrientationIK", "BimanualIK"):
        monkeypatch.setattr(hand_ik, name, NativeHand)
    from igris_pyroki.backends.curobo import WristAxisAlignmentIK, WristOrientationIK, BimanualIK
    from igris_pyroki import (solve_ground_aligned_wrists, solve_facing_palms,
                             solve_minimum_motion_palm_approach, solve_parallel_palm_twist)
    axis, wrist, arms = WristAxisAlignmentIK(), WristOrientationIK(), BimanualIK()
    for ik in (axis, wrist, arms):
        monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: .02)
    ground = solve_ground_aligned_wrists(axis, axis.default_configuration(), [1, 0, 0, 0])
    facing = solve_facing_palms(wrist, ground, pelvis_wxyz=[1, 0, 0, 0])
    approach = solve_minimum_motion_palm_approach(arms, facing, approach_ratio=.1)
    twist = solve_parallel_palm_twist(arms, approach, twist_angle_rad=.01)
    assert isinstance(twist.ik_result, IKResult)


def test_realtime_failure_restores_last_accepted_native_seed(monkeypatch):
    from igris_ik import hand_ik
    monkeypatch.setattr(hand_ik, "BimanualIK", NativeHand)
    from igris_pyroki.backends.curobo import RealtimeBimanualIK
    ik = RealtimeBimanualIK()
    monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: .02)
    q = ik.default_configuration()
    ik.prime(q)
    seed = ik.native._prev_solution
    original = ik.native.solve
    def failed(*args):
        ik.native._prev_solution = object()
        ik.native.failure = True
        return original(*args)
    monkeypatch.setattr(ik.native, "solve", failed)
    hands = ik.forward(q)
    assert not ik.solve(q, hands.left, hands.right).success
    assert ik.native._prev_solution is seed


def test_collision_path_stops_at_first_blocked_sample(monkeypatch):
    ik = hand_solver(monkeypatch)
    monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: .02 - q.q_sdk[15])
    start = ik.default_configuration()
    end = start.q_sdk.copy()
    end[15] = .03
    check = ik.check_self_collision_path(start, end, max_joint_step_rad=.01, clearance_m=.005)
    assert not check.collision_free and check.checked_samples == 3
    assert check.first_blocked_fraction == pytest.approx(2 / 3)
    assert isinstance(check.last_safe_configuration, RobotConfiguration)
    assert check.last_safe_configuration.q_sdk[15] == pytest.approx(.01)
    with pytest.raises(ValueError):
        ik.check_self_collision_path(start, end, max_joint_step_rad=0.)


def test_unavailable_elbow_detour_returns_blocked(monkeypatch):
    from igris_pyroki import palm_approach as approach
    ik = hand_solver(monkeypatch)
    q = ik.default_configuration()
    hands = ik.forward(q)
    result = ik.solve(q, hands.left, hands.right)
    facing = SimpleNamespace(configuration=q, success=True, reasons=())
    direct = approach.PalmApproachSolution(facing, .5, .4, .25, hands, result, hands, .4)
    monkeypatch.setattr(approach, "solve_minimum_motion_palm_approach", lambda *a, **k: direct)
    monkeypatch.setattr(ik, "minimum_self_collision_distance", lambda q: -.001)
    route = approach.solve_collision_aware_palm_approach(ik, facing, approach_ratio=.5)
    assert route.mode == "blocked" and not route.success
    assert "elbow_detour_unavailable" in route.approach_solution.reasons
    assert route.last_safe_configuration is not None


def test_native_movej_plan_and_executor_use_existing_robot_contract(monkeypatch):
    from igris_pyroki.backends.curobo.robot import BimanualTrajectoryPlanner, TrajectoryExecutor
    from igris_pyroki.robot.trajectory_planner import ArmJointTrajectory, PlanFailure
    from igris_pyroki import FixedWaistWorkspace
    ik = hand_solver(monkeypatch)
    planner = BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default())
    q = ik.default_configuration()
    from igris_pyroki.backends.curobo.robot import TrajectoryLimits
    from igris_pyroki.backends.curobo.robot.trajectory_planner import _limits
    assert _limits(TrajectoryLimits(smoothing_window_s=.1)).smoothing_window_s == .1
    with pytest.raises(ValueError):
        TrajectoryLimits(smoothing_window_s=float("nan"))
    with pytest.raises(ValueError):
        planner.plan_move_j(q, {}, duration_s=.2, limits=object())
    plan = planner.plan_move_j(q, {"l_shoulder_pitch": .01}, duration_s=.2, rate_hz=20)
    assert isinstance(plan, ArmJointTrajectory)
    np.testing.assert_array_equal(plan.full_q[0], q.q_sdk)
    clock = [0.]
    executor = TrajectoryExecutor(clock=lambda: clock[0], wait=lambda dt: clock.__setitem__(0, clock[0] + dt))
    submitted = []
    executor.start(plan, lambda frame, index: submitted.append(frame.copy()) is None)
    executor.join(2.)
    from igris_pyroki.robot.trajectory_executor import ExecutorStatus
    assert isinstance(executor.status(), ExecutorStatus)
    assert executor.status().completed
    np.testing.assert_array_equal(submitted[-1], plan.full_q[-1])
    ik.native.failure = True
    with pytest.raises(PlanFailure, match="joint_limits"):
        planner.plan_move_j(q, {"l_shoulder_pitch": .01}, duration_s=.2)


def test_shared_motion_controller_records_curobo_executor(monkeypatch, tmp_path):
    import json
    from .test_robot_motion import FakeSession, wait_for_state
    from igris_pyroki.robot.motion import BimanualMotionController, MotionState
    from igris_pyroki.robot.experiment_log import ExperimentRecorder
    from igris_pyroki.backends.curobo.robot import (
        BimanualTrajectoryPlanner, TrajectoryExecutor, ProfileSpec, TrajectoryLimits,
    )
    from igris_pyroki import FixedWaistWorkspace
    ik = hand_solver(monkeypatch)
    session = FakeSession()
    controller = BimanualMotionController(session, ik,
        BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default()),
        recorder_factory=lambda: ExperimentRecorder(tmp_path), executor_factory=TrajectoryExecutor)
    try:
        controller.set_spec(ProfileSpec.symmetric_translation(
            axis="x", amplitude_m=0., duration_s=.1, cycles=1), TrajectoryLimits())
        controller.start_plan()
        wait_for_state(controller, MotionState.PREVIEW_READY)
        assert session.submission_count == 0
        controller.execute()
        controller._executor.join(timeout=2.)
        controller.poll()
        assert controller._executor.status().completed, controller.status()
        data = json.loads(next(tmp_path.glob("*/metadata.json")).read_text())
        assert data["sample_count"] == session.submission_count > 0
    finally:
        controller.close()


def test_executor_reports_original_deadline_before_skipping():
    from igris_pyroki.backends.curobo.robot import ArmJointTrajectory, TrajectoryExecutor
    plan = ArmJointTrajectory(100., np.zeros((6, 31)), .05, 0., 0.)
    clock = [0.]
    waits = [0]
    def wait(dt):
        clock[0] += dt + (.02 if waits[0] == 0 else 0.)
        waits[0] += 1
    executor = TrajectoryExecutor(clock=lambda: clock[0], wait=wait)
    executor.start(plan, lambda q, index: True)
    executor.join(1.)
    status = executor.status()
    assert status.completed and status.skipped_samples == 2
    assert status.max_original_lateness_s == pytest.approx(.02)
    assert status.max_lateness_s == pytest.approx(0.)


def test_gmr_replay_converts_shared_frames_and_keeps_failed_seed(monkeypatch):
    from igris_pyroki.backends.curobo import UpperBodyIK, GmrTrajectory, GmrUpperBodyReplay
    from igris_pyroki.backends.curobo import gmr
    from igris_pyroki import UpperBodyPoses
    from igris_pyroki.result import UpperBodyDiagnostics
    ik = object.__new__(UpperBodyIK)
    ik._lock = threading.RLock()
    ik.native = object()
    hands = hand_solver(monkeypatch).forward(np.zeros(31))
    targets = UpperBodyPoses(hands.left, hands.left, hands.right)
    initial = RobotConfiguration(np.zeros(31))
    candidate = RobotConfiguration(np.ones(31) * .01)
    diagnostics = UpperBodyDiagnostics(.001, 0., 0., 0., 0., 0., 0., .02)
    class Replay:
        def __init__(self, native, trajectory):
            self.trajectory = trajectory
            self.reset()
        def reset(self):
            self._last_configuration = gmr.convert.configuration(initial)
        def seed(self, frame):
            self.trajectory.configuration(frame)  # Validate index.
            return self._last_configuration
        def targets(self, frame):
            from igris_ik.geometry import UpperBodyTargets
            return UpperBodyTargets(gmr.convert.pose(hands.left), gmr.convert.pose(hands.right),
                                    torso=gmr.convert.pose(targets.torso))
    monkeypatch.setattr(gmr, "NativeReplay", Replay)
    outcomes = iter([True, False])
    def solve(q, targets):
        success = next(outcomes)
        proposed = candidate if success else RobotConfiguration(np.ones(31) * .02)
        return UpperBodyIKResult(proposed, success, True, (), diagnostics)
    monkeypatch.setattr(ik, "solve", solve)
    trajectory = GmrTrajectory(20., np.zeros((2, 3)), np.tile([1, 0, 0, 0], (2, 1)),
                               np.zeros((2, 31)))
    replay = GmrUpperBodyReplay(ik, trajectory)
    assert isinstance(replay.targets(0), UpperBodyPoses)
    assert replay.solve_frame(0).success
    assert not replay.solve_frame(1).success
    np.testing.assert_array_equal(replay.seed(1).q_sdk, candidate.q_sdk)


def test_real_cuda_hand_upper_body_and_movements():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from igris_pyroki.backends.curobo import BimanualIK, HandIKConfig, UpperBodyIK
    from igris_pyroki.backends.curobo.robot import BimanualTrajectoryPlanner
    from igris_pyroki import FixedWaistWorkspace
    ik = BimanualIK(HandIKConfig(recovery_after_frames=0))
    q = ik.default_configuration().q_sdk.copy()
    q[[15, 22]] = -.5
    q[[16, 23]] = [.4, -.4]
    q[[18, 25]] = -1.7
    q = RobotConfiguration(q)
    ik.warmup(q)
    hands = ik.forward(q)
    result = ik.solve(q, hands.left, hands.right)
    assert result.success, result.reasons
    assert result.diagnostics.min_collision_distance_m > 0
    planner = BimanualTrajectoryPlanner(ik, FixedWaistWorkspace.igris_default())
    plan = planner.plan_move_l(q, left=hands.left.translated([.005, 0, 0]), duration_s=1., rate_hz=20)
    assert plan.max_position_residual_m < .005
    from igris_pyroki.robot.trajectory import ProfileSpec, TrajectoryLimits
    profile = planner.plan(q, hands, ProfileSpec.symmetric_translation(
        axis="x", amplitude_m=.002, duration_s=1., cycles=1), TrajectoryLimits(), rate_hz=20.)
    assert profile.command.full_q.shape[1] == 31
    from igris_pyroki import BoxSkillSession
    session = BoxSkillSession(ik, return_configuration=q)
    session.capture_grasp(q, operator_confirmed=True)
    box_plan = session.plan_retract(inward_m=.002, tilt_rad=0.)
    assert box_plan.success, box_plan.reasons
    # Planning must not advance the shared session without explicit endpoint feedback.
    np.testing.assert_array_equal(session.configuration.q_sdk, q.q_sdk)
    upper = UpperBodyIK()
    upper.warmup(q)
    upper_hands = upper.forward(q)
    np.testing.assert_allclose(upper_hands.left.position, hands.left.position, atol=1e-6)
    result = upper.solve(q, upper_hands)
    assert isinstance(result, UpperBodyIKResult)
    assert result.success, result.reasons
    np.testing.assert_array_equal(result.q_sdk[3:15], q.q_sdk[3:15])
    np.testing.assert_array_equal(result.q_sdk[29:], q.q_sdk[29:])


def test_real_cuda_wrist_waist_object_and_action_chunk():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from igris_pyroki.backends.curobo import (
        WristAxisAlignmentIK, WristOrientationIK, WaistAssistedBimanualIK,
        SeparatedWaistIK, UpperBodySolverConfig,
    )
    from igris_pyroki import solve_ground_aligned_wrists, solve_facing_palms
    axis = WristAxisAlignmentIK()
    q = axis.default_configuration().q_sdk.copy()
    q[[15, 22]] = -.5
    q[[16, 23]] = [.4, -.4]
    q[[18, 25]] = -1.7
    q = RobotConfiguration(q)
    axis.warmup(q)
    ground = solve_ground_aligned_wrists(axis, q, [1, 0, 0, 0], elbow_pitch_rad=(-1.7, -1.7))
    assert isinstance(ground.ik_result, IKResult)
    fixed = [i for i in range(31) if i not in (19, 20, 21, 26, 27, 28)]
    np.testing.assert_array_equal(ground.configuration.q_sdk[fixed], q.q_sdk[fixed])
    wrist = WristOrientationIK()
    wrist.warmup(q)
    facing = solve_facing_palms(wrist, ground, pelvis_wxyz=[1, 0, 0, 0])
    assert isinstance(facing.ik_result, IKResult)
    np.testing.assert_array_equal(facing.configuration.q_sdk[fixed], q.q_sdk[fixed])

    waist = WaistAssistedBimanualIK()
    waist.warmup(q)
    from igris_pyroki import ObjectCentricBimanualIK, RigidBimanualGrasp, ObjectPoseSample
    controller = ObjectCentricBimanualIK(waist, RigidBimanualGrasp(Pose([0, 0, 0], [1, 0, 0, 0])))
    pose = Pose([.4, 0, .5], [1, 0, 0, 0])
    controller.capture(ObjectPoseSample(pose, 1., 1., 1, True, "test"), q, configuration_id="test")
    result = controller.solve(ObjectPoseSample(pose, 1.01, 1.01, 2, True, "test"))
    assert result.success, result.reasons

    from igris_pyroki.backends.curobo.robot.action_chunk import ActionChunkIK, PoseActionChunk
    separated = SeparatedWaistIK(UpperBodySolverConfig(
        waist_mode="fixed", recovery_after_frames=0, control_dt_s=.05))
    separated.warmup(q)
    hands = separated.forward(q)
    chunk = PoseActionChunk(
        np.tile(np.r_[hands.left.position, hands.left.wxyz], (2, 1)),
        np.tile(np.r_[hands.right.position, hands.right.wxyz], (2, 1)),
        np.repeat(q.q_sdk[0], 2), dt_s=.05)
    plan = ActionChunkIK(separated).plan(q, np.zeros(31), chunk)
    np.testing.assert_array_equal(plan.q_sdk[0], q.q_sdk)
    assert plan.q_sdk.shape == (3, 31)
    assert np.isfinite(plan.sample(.075)[0]).all()


def test_real_cuda_streaming_never_uses_global_and_rolls_back_failures(monkeypatch):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from igris_pyroki.backends.curobo import RealtimeBimanualIK, RealtimeUpperBodyIK, SeparatedWaistIK
    for cls in (RealtimeBimanualIK, RealtimeUpperBodyIK, SeparatedWaistIK):
        ik = cls()
        q = ik.default_configuration().q_sdk.copy()
        q[[15, 22]] = -.5
        q[[16, 23]] = [.4, -.4]
        q[[18, 25]] = -1.7
        q = RobotConfiguration(q)
        ik.warmup(q)
        def global_forbidden(*args, **kwargs):
            raise AssertionError("streaming entered global solver")
        monkeypatch.setattr(ik.native._global, "solve_pose", global_forbidden)
        target = ik.forward(q)
        solve = (lambda t: ik.solve(q, t.left, t.right)) if cls is RealtimeBimanualIK else (lambda t: ik.solve(q, t))
        result = solve(target)
        assert result.success and not result.diagnostics.used_global, result.reasons
        warm = ik.native._prev_solution.clone()
        from dataclasses import replace
        bad = replace(target, left=target.left.translated([10., 0., 0.]))
        for _ in range(2):
            rejected = solve(bad)
            assert not rejected.success
            torch.testing.assert_close(ik.native._prev_solution, warm, rtol=0, atol=0)
        assert solve(target).success
        if cls is SeparatedWaistIK:
            large_yaw = q.q_sdk.copy()
            large_yaw[0] += 1.
            warm = ik.native._prev_solution.clone()
            rejected = solve(ik.forward(large_yaw))
            assert not rejected.success and "joint_step_limit" in rejected.reasons, rejected.reasons
            torch.testing.assert_close(ik.native._prev_solution, warm, rtol=0, atol=0)
            assert solve(target).success
