"""Production Core with injected feedback; never opens DDS or hardware."""
import json
import uuid
from pathlib import Path

import numpy as np
import pytest
from igris_core import Robot
from igris_object_qp.hoist_hold import hoist_motion
from igris_object_qp.record_motion import execute_record_motion, validate_request, UPPER, ARMS, RecordMotionWarning
from igris_object_qp.simulator_ipc import write_packet, read_packet
from test_walk_low_authority import backend, PolicyOwnedWalkRobot
from test_hoist_session import fixture_backend

POSE_FILE = Path(__file__).resolve().parents[2]/'igris-lerobot/lerobot/examples/igris/record_poses.json'
if not POSE_FILE.is_file():
    POSE_FILE = Path.home()/'workspace/Project_Humanoid/igris/igris-lerobot/lerobot/examples/igris/record_poses.json'
POSES = json.loads(POSE_FILE.read_text())


def payload(action='post_grasp_place', stop_file='/tmp/unused-test-record-stop'):
    arms = POSES['post_grasp_positions'] if action == 'post_grasp_place' else POSES['home_positions']
    all_axes = list(UPPER)
    result = dict(schema='igris-record-motion-v1', action=action,
                  limits=dict(velocity=3.5, acceleration=3., jerk=100.),
                  start_tolerance=.2, stop_file=str(stop_file))
    if action == 'pre_pick':
        result.update(required_start=dict(zip(map(str, ARMS), arms)), segments=[
            dict(targets={'0':.844}, arrival_axes=all_axes)])
    elif action == 'init_pose':
        result['segments'] = [dict(targets=dict(zip(map(str, UPPER), [0.,0.,0.,*arms])), arrival_axes=all_axes)]
    else:
        contact = action == 'post_grasp_place'
        result['segments'] = [dict(targets=dict(zip(map(str, ARMS), arms)), arrival_axes=[] if contact else all_axes),
                              dict(targets={'0':-1.266 if contact else 0.}, arrival_axes=[0,1,2] if contact else all_axes)]
    return result


@pytest.mark.parametrize('field,value', [('limits', None), ('limits', []), ('start_tolerance', True),
                                        ('start_tolerance', 1.), ('stop_file', 'relative'), ('segments', []),
                                        ('schema', 'old'), ('action', 'home')])
def test_malformed_motion_contract_is_rejected(field, value):
    request=payload()
    request[field]=value
    with pytest.raises(ValueError):
        validate_request(request)


def command(tmp_path, b, action='post_grasp_place'):
    lease = uuid.uuid4().hex
    result = dict(id=uuid.uuid4().hex, lease=lease, at=b.clock(),
                  lease_directory=str(tmp_path), motion=payload(action, tmp_path/'operator-stop'))
    def heartbeat():
        write_packet(tmp_path/'lease.json',dict(lease=lease, at=b.clock()))
    heartbeat()
    return result, heartbeat


def context(b, mode):
    cls = PolicyOwnedWalkRobot if mode == 'WALK_LOW' else Robot
    config = Path(__file__).parents[1]/'config'/('ig17.walk_low_object_qp.toml' if mode == 'WALK_LOW' else 'ig17.hoist_object_qp.toml')
    return cls(config=config,backend=b,minimum_motion_duration_s=.01)


def motion_context(robot, mode):
    if mode == 'WALK_LOW':
        robot.prepare()
        return robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch'],
                            tracking_error_gate=False,sender_gap_gate=False)
    robot.attach_low()
    return hoist_motion(robot)


@pytest.mark.parametrize('mode', ['LOW','WALK_LOW'])
@pytest.mark.parametrize('action', ['pre_pick','post_grasp_place','return_home','init_pose'])
def test_same_core_owner_executes_sequences_from_measured_state(tmp_path, mode, action):
    b=backend() if mode == 'WALK_LOW' else fixture_backend()
    b.current['other_writer']=False
    initial=[0.]*31
    initial[15:29]=POSES['home_positions'] if action == 'pre_pick' else POSES['post_grasp_positions']
    initial[0]=.844 if action == 'post_grasp_place' else -1.266
    b.current['joint_q']=initial.copy();b.current['motor_q']=initial.copy()
    cmd, heartbeat=command(tmp_path,b,action)
    original_publish=b.publish
    def publish(frame):
        original_publish(frame)
        b.current['joint_q']=list(frame['q']);b.current['motor_q']=list(frame['q'])
        if action == 'post_grasp_place':
            b.current['joint_q'][17]=b.current['motor_q'][17]=POSES['post_grasp_positions'][2]+.264
        heartbeat()
    b.publish=publish
    with context(b,mode) as robot:
        with motion_context(robot,mode) as motion:
            # Intentionally differ from the previously owned command.
            b.current['joint_q'][17]=b.current['motor_q'][17]=initial[17]+.1
            start=b.current['joint_q'].copy()
            before=len(b.published);events=b.events.copy();cmd['at']=b.clock();heartbeat()
            result=execute_record_motion(motion,cmd,tmp_path,lambda:False,lambda *a:None,clock=b.clock)
            commands=np.asarray([x['q'] for x in b.published[before:]])
            np.testing.assert_allclose(commands[0,list(UPPER)],np.asarray(start)[list(UPPER)])
            assert b.events == events  # No worker/transport release, acquire or mode calls.
            assert result['phase']=='completed' and result['dds_writes']==len(commands)
            assert result['first_publish_returned_at']-cmd['at'] < .02
            if action == 'post_grasp_place':
                assert result['segments'][0]['completion_criterion']=='trajectory_complete'
                assert result['segments'][1]['started_at']==result['segments'][0]['completed_at']
                assert commands[-1,0]==-1.266
                assert abs(b.current['joint_q'][17]-commands[-1,17]) > .2
            elif action == 'return_home':
                assert commands[-1,0]==0.
                turn=np.flatnonzero(abs(commands[:,0]-start[0])>1e-8)[0]
                np.testing.assert_allclose(commands[turn:,15:29],np.tile(POSES['home_positions'],(len(commands)-turn,1)))
            elif action == 'pre_pick':
                np.testing.assert_allclose(commands[:,15:29],np.tile(start[15:29],(len(commands),1)))
                assert commands[-1,0]==.844
            assert not set(b.events)&{'home','low','walk','torque_on','init','hold'}
            # Command path keeps the configured velocity and the recording acceleration budget.
            velocity=np.diff(commands[:,list(UPPER)],axis=0)/.01
            assert abs(velocity).max() <= motion._max_velocity_rad_s+1e-6
            assert abs(np.diff(velocity,axis=0)/.01).max() <= 3.+1e-5


@pytest.mark.parametrize('failure', ['stale','writer','torque','estop','mode','nan','limits','later_goal','lease','abort','stop','pre_pick'])
def test_bad_motion_never_starts_saved_motion(tmp_path, failure):
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            cmd,heartbeat=command(tmp_path,b,'pre_pick' if failure=='pre_pick' else 'post_grasp_place')
            if failure=='stale':b.current['fresh']=False
            if failure=='writer':b.current['other_writer']=True
            if failure=='torque':b.current['torque_on']=False
            if failure=='estop':b.current['estop']=True
            if failure=='mode':b.current['mode']='STOP'
            if failure=='nan':b.current['motor_q'][15]=float('nan')
            if failure=='limits':cmd['motion']['limits']['velocity']=float('nan')
            if failure=='later_goal':cmd['motion']['segments'][1]['targets']['0']=100.
            if failure=='lease':write_packet(tmp_path/'lease.json',dict(lease='lost',at=b.clock()))
            if failure=='abort':write_packet(tmp_path/'command.json',dict(action='abort',lease=cmd['lease']))
            with pytest.raises((RuntimeError,ValueError,InterruptedError)):
                execute_record_motion(motion,cmd,tmp_path,lambda:failure=='stop',lambda *a:None,clock=b.clock)
            assert not b.published


@pytest.mark.parametrize('action', ['return_home','post_grasp_place'])
def test_stalled_required_arrival_stops_sequence_and_never_enables_tow(tmp_path, action):
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            cmd,heartbeat=command(tmp_path,b,action)
            original_publish=b.publish
            def publish(frame):
                original_publish(frame);heartbeat()
            b.publish=publish
            with pytest.raises(RecordMotionWarning,match='measured arrival'):
                execute_record_motion(motion,cmd,tmp_path,lambda:False,lambda *a:None,clock=b.clock)
            if action=='return_home':
                assert all(c['q'][0]==0. for c in b.published)
            assert not (tmp_path/'tow3_control.json').exists()


@pytest.mark.parametrize('fault', ['heartbeat','abort','operator_stop','mode','writer'])
def test_interruption_during_motion_is_bounded_and_never_reconnects(tmp_path, fault):
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            cmd,heartbeat=command(tmp_path,b)
            original_publish=b.publish
            def publish(frame):
                original_publish(frame);heartbeat()
                if len(b.published)==60:
                    if fault=='heartbeat':write_packet(tmp_path/'lease.json',dict(lease='lost',at=b.clock()))
                    elif fault=='abort':write_packet(tmp_path/'command.json',dict(action='abort',lease=cmd['lease']))
                    elif fault=='operator_stop':Path(cmd['motion']['stop_file']).touch()
                    elif fault=='mode':b.current['mode']='STOP'
                    else:b.current['other_writer']=True
            b.publish=publish
            with pytest.raises((RuntimeError,InterruptedError)):
                execute_record_motion(motion,cmd,tmp_path,lambda:False,lambda *a:None,clock=b.clock)
            assert len(b.published)==60
            assert read_packet(tmp_path/'record_motion_status.json')['phase']=='error'


@pytest.mark.parametrize('handles', [[], [123], [123,456], [456]])
def test_quiet_dds_endpoint_check_keeps_only_our_publisher(tmp_path, handles):
    from types import SimpleNamespace
    from igris_object_qp.record_motion import measured_position
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            b._lowcmd_sub=SimpleNamespace(_reader=SimpleNamespace(get_matched_publications=lambda:handles))
            b._pub=SimpleNamespace(_writer=SimpleNamespace(instance_handle=123))
            if 456 in handles:
                with pytest.raises(RuntimeError,match='foreign LowCmd endpoint'):
                    measured_position(motion,exclusive=True)
            else:
                measured_position(motion,exclusive=True)
            assert not b.published


@pytest.mark.parametrize('missing', ['reader','writer'])
def test_missing_real_transport_owner_or_observer_blocks_record_motion(missing):
    from types import SimpleNamespace
    from igris_object_qp.record_motion import measured_position
    b=backend();b.current['other_writer']=False
    with context(b,'WALK_LOW') as robot:
        with motion_context(robot,'WALK_LOW') as motion:
            b._lowcmd_sub=None if missing=='reader' else SimpleNamespace(_reader=object())
            b._pub=None if missing=='writer' else SimpleNamespace(_writer=object())
            with pytest.raises(RuntimeError,match='owner/observer unavailable'):
                measured_position(motion,exclusive=True)
            assert not b.published
