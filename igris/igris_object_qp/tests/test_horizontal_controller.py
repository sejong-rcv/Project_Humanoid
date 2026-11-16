import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from igris_object_qp.controller import ObjectTeleopController
from igris_object_qp.gravity import IgrisGravityAdapter, LEGACY_TORSO_IMU_WXYZ
from igris_object_qp.tow3_adapter import AdaptedTow3Command
from igris_pyroki.object_live import LiveObjectController
from igris_pyroki.object_command import ObjectOperatorCommand
from igris_pyroki.palm_horizontal import PalmHorizontalConfig


@pytest.fixture(scope="module")
def controller():
    return LiveObjectController(horizontal_config=PalmHorizontalConfig())


def test_center_mode_runs_without_gravity_and_disables_leveling():
    qp=LiveObjectController(horizontal_config=PalmHorizontalConfig(),object_input_mode='ee_center')
    q=qp.default.copy()
    qp.update(ObjectOperatorCommand(q,True),100.,.02)
    state=qp.update(ObjectOperatorCommand(q,True,mode_request='OBJECT'),100.02,.02)
    assert state['accepted'] and not state['horizontal']['enabled']
    for i in range(20):
        state=qp.update(ObjectOperatorCommand(q,True),100.04+i*.02,.02)
        assert state['accepted'],state['reason']
        assert not state['horizontal']['enabled']


def test_missing_gravity_holds_qp_but_raw_return_is_available(controller):
    qp=controller
    q=qp.q.copy()
    state=qp.update(ObjectOperatorCommand(q,True,mode_request="OBJECT"),10.,.02)
    assert state["mode"]=="HOLD" and not state["accepted"]
    np.testing.assert_equal(state["q"],q)
    state=qp.update(ObjectOperatorCommand(q,True,mode_request="RAW"),10.02,.02)
    assert state["mode"]=="TOW3" and state["accepted"]


def test_real_fk_normals_are_measured_not_assumed_equal_to_object_axis(controller):
    qp=controller
    q=qp.default.copy()
    qp.update(ObjectOperatorCommand(q,True,mode_request="RAW"),20.,.02)
    gravity=np.array([.1,.25,-1.]);gravity/=np.linalg.norm(gravity)
    state=qp.update(ObjectOperatorCommand(q,True,mode_request="OBJECT"),20.02,.02,gravity_qp=gravity)
    assert state["accepted"]
    h=state["horizontal"]
    assert h["available"]
    assert h["control_quantity"]=="virtual_palm_z_roll_about_grasp_axis"
    assert np.isfinite(h["palm_z_error_deg_left_right"]).all()
    assert not np.isclose(h["finger_error_deg"],h["object_error_deg"])
    assert len(h["palm_error_deg_left_right"])==2
    assert np.isfinite(h["palm_error_deg_left_right"]).all()
    assert not np.allclose(h["palm_error_deg_left_right"],h["object_error_deg"])
    assert h["relative_rotation_error_deg"] < 1e-4
    assert h["relative_position_error_m"] < 1e-6
    for i in range(5):
        state=qp.update(ObjectOperatorCommand(q,True),20.04+.02*i,.02,gravity_qp=gravity)
        assert state["accepted"],state["reason"]
        assert max(abs(qp.velocity))<=qp.config.velocity_limit_rad_s+1e-6
    # Missing gravity must not reuse the previous valid sample.
    state=qp.update(ObjectOperatorCommand(q,True),20.2,.02)
    assert state["mode"]=="HOLD" and not state["horizontal"]["available"]


def test_tow3_core_snapshot_and_post_blend_output_metrics(controller):
    qp=controller
    q=qp.default.copy()
    qp.update(ObjectOperatorCommand(q,True,mode_request="RAW"),30.,.02)
    ctrl=ObjectTeleopController(qp,initially_enabled=True,
        gravity_adapter=IgrisGravityAdapter(LEGACY_TORSO_IMU_WXYZ))
    mount=Rotation.from_quat(np.roll(LEGACY_TORSO_IMU_WXYZ,-1))
    imu=Rotation.from_euler("x",.2)*mount
    snapshot=dict(imu_quaternion=np.roll(imu.as_quat(),1),joint_q=np.zeros(31),ages_s={"lowstate":.1})
    command=AdaptedTow3Command(ObjectOperatorCommand(q,True,mode_request="OBJECT"),1,30.,False,0.)
    state=ctrl.update(command,now=30.02,dt=.02,igris_snapshot=snapshot)
    assert state.accepted and state.mode=="QP"
    assert state.qp_state["output_horizontal"]["available"]
    assert state.qp_state["output_horizontal"]["control_quantity"]=="virtual_palm_z_roll_about_grasp_axis"
    snapshot["ages_s"]["lowstate"]=.6
    command=AdaptedTow3Command(ObjectOperatorCommand(q,True),2,30.04,False,0.)
    state=ctrl.update(command,now=30.04,dt=.02,igris_snapshot=snapshot)
    assert not state.accepted and "fresh" in state.qp_state["horizontal"]["input_error"]
