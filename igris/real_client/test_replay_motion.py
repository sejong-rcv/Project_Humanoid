import json
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).parent))
from replay_motion import execute_motion, load_motion, ZmqMotionBackend, ReplayGeometry
from replay_q import OWNED, gains, DEFAULT_GAINS_CONFIG
from igris_core.joint_trajectory import JointTrajectory
from igris_ik.assets import load_default_pose
from igris_ik.realtime.robot_io import FakeRobot, RobotState


def fake_metadata(monkeypatch,hz=100):
    original=RobotState.to_json
    def encode(state):
        return json.dumps({**json.loads(original(state)),
                          'command_hz':hz,'command_timing':'arrival' if hz==100 else 'timer'}).encode()
    monkeypatch.setattr(RobotState,'to_json',encode)


def start_pose():
    q=load_default_pose().q_sdk.copy(); q[:3]=0.
    q[15:29]=[-.65,.48,-.10,-1.84,.49,.11,.40,-.65,-.48,.09,-1.85,-.48,-.11,.41]
    return q


def test_real_motion_wrapper_to_private_zmq_fake(monkeypatch,tmp_path):
    fake_metadata(monkeypatch)
    state,cmd='ipc://'+str(tmp_path/'s'),'ipc://'+str(tmp_path/'c')
    q0=start_pose(); t=np.linspace(0,1,11)
    q=np.zeros((len(t),31)); q[:,OWNED]=q0[OWNED]
    q[:,15]+=.003*(10*t**3-15*t**4+6*t**5)
    robot=FakeRobot(state,cmd,q0=q0,mode='ROBOT_STATE_WALK_LOW'); robot.start()
    try:
        code=execute_motion(JointTrajectory(t,q),'fake',state,cmd,tmp_path,
                            gain_config=DEFAULT_GAINS_CONFIG,approach=True)
    finally:
        robot.stop()
    assert code==0
    result=json.loads((tmp_path/'result.json').read_text())
    assert result['executor']['submitted_samples']>=195
    rows=[json.loads(s) for s in (tmp_path/'execution.jsonl').read_text().splitlines()]
    for row in rows:
        assert not np.asarray(row['q'])[np.setdiff1d(np.arange(31),OWNED)].any()
    intervals=np.diff([r['sent_monotonic'] for r in rows])
    # Exclude the stationary segment boundary; scheduler evidence is measured,
    # not inferred from the configured frequency.
    assert np.median(intervals)==pytest.approx(.01,abs=.002)
    assert 1000/np.mean(intervals[intervals<.02]*1000)>90


def test_old_50hz_bridge_is_rejected_before_publisher(monkeypatch,tmp_path):
    fake_metadata(monkeypatch,50)
    state,cmd='ipc://'+str(tmp_path/'s'),'ipc://'+str(tmp_path/'c')
    robot=FakeRobot(state,cmd,q0=start_pose(),mode='ROBOT_STATE_WALK_LOW');robot.start()
    with (tmp_path/'unused.log').open('w') as log:
        backend=ZmqMotionBackend('fake',state,cmd,log)
        try:
            with pytest.raises(ValueError,match='--command-hz 100'):
                backend.wait_for_state()
            assert backend.publisher is None
        finally:
            backend.close();robot.stop()


def test_offline_arm_chain_matches_full_urdf_fk():
    from fit_motion_limits import ArmFK
    from igris_ik.assets import HAND_TOOL_FRAMES
    geometry=ReplayGeometry()
    chains=[ArmFK(geometry.urdf,side) for side in (0,1)]
    for offset in (0.,.05,-.05):
        q=start_pose();q[15:29]+=offset;geometry.update(q)
        for hand,chain in zip(HAND_TOOL_FRAMES,chains):
            np.testing.assert_allclose(chain(q[chain.indices]),
                geometry.urdf.get_transform(hand,'torso'),atol=1e-12)


def test_archive_exceeding_core_elbow_limit_fails_offline(tmp_path):
    t=np.linspace(0,1,11);q=np.zeros((len(t),31));q[:,18]=-2.07
    file=tmp_path/'bad.npz'
    np.savez(file,command_sdk_indices=OWNED,motion_knot_t_s=t,motion_knot_q_rad=q[:,OWNED])
    with pytest.raises(ValueError,match='axis 18'):
        load_motion(file)


def test_offline_fit_uses_pose_tolerance_without_large_redundant_joint_swing(tmp_path):
    from fit_motion_limits import fit, ArmFK
    from igris_core import JOINT_POSITION_MIN, JOINT_POSITION_MAX
    source=tmp_path/'source';source.mkdir()
    target=tmp_path/'fitted'
    q=np.tile(start_pose(),(6,1));q[1:,18]=[-1.99,-2.02,-2.04,-2.06,-2.04]
    t=np.linspace(0,1,6)
    np.savez(source/'prepared.npz',q=q)
    np.savez(source/'ik_knots.npz',times=t,q=q)
    fit(source,target)
    data=np.load(target/'ik_knots.npz');fitted=data['q']
    assert np.abs(fitted-q).max()<.15
    np.testing.assert_array_equal(fitted[0],q[0])
    np.testing.assert_array_equal(fitted[:,:3],q[:,:3])
    assert (fitted[:,OWNED]>=np.asarray(JOINT_POSITION_MIN)[OWNED]).all()
    assert (fitted[:,OWNED]<=np.asarray(JOINT_POSITION_MAX)[OWNED]).all()
    assert data['refit_errors'][:,:,0].max()<=.014501
    assert np.rad2deg(data['refit_errors'][:,:,1].max())<=1.8001
