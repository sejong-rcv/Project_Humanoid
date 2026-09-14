import json
import sys
import time
from types import SimpleNamespace

import pytest

from igris_pyroki import BoxSkillPhase


def test_live_measured_updates_during_planning_without_moving_preview():
    import numpy as np
    from concurrent.futures import Future
    from igris_pyroki import BimanualIK
    from igris_pyroki.gui.box_skills import BoxSkillsViewer
    from igris_pyroki.robot.types import LowStateSnapshot

    ik = BimanualIK()
    initial = ik.default_configuration()
    state = LowStateSnapshot(initial.q_sdk, 10, imu_wxyz=[1, 0, 0, 0])
    monitor = SimpleNamespace(latest_lowstate=lambda: state)
    viewer = BoxSkillsViewer(ik, initial, monitor=monitor, clock=lambda: 10.01, port=0)
    try:
        viewer.update_once()
        before = [tuple(f.wxyz) for f in viewer.measured._joint_frames]
        q = initial.q_sdk.copy()
        q[18] -= 0.2
        state = LowStateSnapshot(q, 10.01, imu_wxyz=[0.9238795, 0, 0, 0.3826834])
        viewer._future = Future()  # Planner is still busy; telemetry must not wait.
        viewer.update_once()
        assert [tuple(f.wxyz) for f in viewer.measured._joint_frames] != before
        np.testing.assert_allclose(viewer.measured_root.wxyz, state.imu_wxyz)
        np.testing.assert_array_equal(viewer.session.configuration.q_sdk, initial.q_sdk)
        np.testing.assert_allclose(viewer.root.wxyz, [1, 0, 0, 0])
        assert "LIVE" in viewer.telemetry.value
    finally:
        viewer._future = None
        viewer.close()


def test_live_capture_requires_fresh_imu_and_stale_keeps_last_measured_pose():
    import numpy as np
    from igris_pyroki import BimanualIK
    from igris_pyroki.gui.box_skills import BoxSkillsViewer
    from igris_pyroki.robot.types import LowStateSnapshot

    ik = BimanualIK()
    initial = ik.default_configuration()
    now, state = 10.0, None
    viewer = BoxSkillsViewer(ik, initial, monitor=SimpleNamespace(latest_lowstate=lambda: state),
                             clock=lambda: now, port=0)
    try:
        viewer.update_once()
        assert viewer.measured_root.visible is False
        assert viewer.capture_measured.disabled
        with pytest.raises(ValueError, match="lowstate_unavailable"):
            viewer._capture_measured()
        q = initial.q_sdk.copy()
        q[18] -= 0.2
        state = LowStateSnapshot(q, now)
        viewer.update_once()
        with pytest.raises(ValueError, match="imu_unavailable"):
            viewer._capture_measured()
        state = LowStateSnapshot(q, now, imu_wxyz=[0.9238795, 0.3826834, 0, 0])
        viewer.update_once()
        assert not viewer.capture_measured.disabled
        viewer._capture_measured()
        np.testing.assert_array_equal(viewer.session.configuration.q_sdk, q)
        np.testing.assert_array_equal(viewer.session.return_configuration.q_sdk, q)
        np.testing.assert_allclose(viewer.root.wxyz, state.imu_wxyz)
        viewer.grasp_confirm.value = True
        viewer._capture()
        assert viewer.session.phase is BoxSkillPhase.GRASP_LOCKED
        before = [tuple(f.wxyz) for f in viewer.measured._joint_frames]
        now += 1
        viewer.update_once()
        assert "STALE" in viewer.telemetry.value
        assert viewer.capture_measured.disabled
        assert [tuple(f.wxyz) for f in viewer.measured._joint_frames] == before
        with pytest.raises(ValueError, match="lowstate_stale"):
            viewer._capture_measured()
        assert viewer.session.phase is BoxSkillPhase.GRASP_LOCKED
        state = LowStateSnapshot(q, now, imu_wxyz=[1, 0, 0, 0])
        viewer.update_once()
        # Fresh packets do not reset a captured session or silently rebase a plan.
        assert viewer.session.phase is BoxSkillPhase.GRASP_LOCKED
        np.testing.assert_allclose(viewer.root.wxyz, [0.9238795, 0.3826834, 0, 0], atol=1e-7)
        viewer._capture_measured()
        assert viewer.session.phase is BoxSkillPhase.HAND_CONTROL
        assert not viewer.box.visible
    finally:
        viewer.close()


def test_offline_viewer_capture_target_and_handover():
    from igris_pyroki import BimanualIK
    from igris_pyroki.gui.box_skills import BoxSkillsViewer
    ik = BimanualIK()
    viewer = BoxSkillsViewer(ik, ik.default_configuration(), port=0)
    try:
        with pytest.raises(ValueError, match="confirmation"):
            viewer._capture()
        viewer.grasp_confirm.value = True
        viewer._capture()
        viewer.update_once()
        assert viewer.session.phase is BoxSkillPhase.GRASP_LOCKED
        assert viewer.target.visible and viewer.box.visible
        assert "preview only" in viewer.status.value
        assert viewer.accept.disabled
        placed = viewer.session.object_pose
        viewer._parked_object = placed
        viewer._render(viewer.session.configuration, None)
        assert viewer.box.visible and not viewer.frames[2].visible
        assert tuple(viewer.box.position) == tuple(placed.position)
        viewer.handover.value = True
        viewer._hand_back()
        viewer.update_once()
        assert viewer.session.phase is BoxSkillPhase.HAND_CONTROL
        assert not viewer.target.visible and not viewer.box.visible
        assert "igris_c_sdk" not in sys.modules
        assert "mujoco" not in sys.modules
    finally:
        viewer.close()


def test_worker_failure_returns_controls_without_advancing():
    from igris_pyroki import BimanualIK
    from igris_pyroki.gui.box_skills import BoxSkillsViewer
    ik = BimanualIK()
    viewer = BoxSkillsViewer(ik, ik.default_configuration(), port=0)
    try:
        viewer._submit(viewer.session.plan_retract, inward_m=0.01, tilt_rad=0)
        deadline = time.monotonic() + 5
        while viewer._future is not None and time.monotonic() < deadline:
            viewer.update_once()
            time.sleep(0.01)
        assert viewer._future is None
        assert "grasp_required" in viewer.details.value
        assert viewer.session.phase is BoxSkillPhase.HAND_CONTROL
        assert viewer.accept.disabled
        assert all(not b.disabled for b in viewer.buttons if b is not viewer.accept)
    finally:
        viewer.close()


def test_palm_export_preserves_candidate_return_and_collision_model(tmp_path):
    import numpy as np
    from igris_pyroki import RobotConfiguration
    from igris_pyroki.gui.real_palm_align import RealPalmAlignmentViewer
    state = SimpleNamespace(received_at_s=1, q_joint=np.zeros(31), imu_wxyz=[1, 0, 0, 0])
    viewer = RealPalmAlignmentViewer.__new__(RealPalmAlignmentViewer)
    viewer.monitor = SimpleNamespace(latest_lowstate=lambda: state)
    viewer._clock = lambda: 1
    viewer.lowstate_timeout_s = 0.1
    viewer.collision_output_path = tmp_path / "collision.json"
    viewer.last_twist_solution = None
    with pytest.raises(ValueError, match="successful_final"):
        viewer.export_box_skill_snapshot()
    q = np.zeros(31)
    q[18] = -1
    viewer.last_twist_solution = SimpleNamespace(success=True, configuration=RobotConfiguration(q))
    viewer.approach_ik = SimpleNamespace(collision_spheres={"custom": {}})
    payload = json.loads(viewer.export_box_skill_snapshot().read_text())
    assert payload["q_sdk"][18] == -1 and payload["return_q_sdk"][18] == 0
    assert payload["collision_spheres"] == {"custom": {}}
    viewer._clock = lambda: 2
    with pytest.raises(ValueError, match="fresh_lowstate"):
        viewer.export_box_skill_snapshot()
