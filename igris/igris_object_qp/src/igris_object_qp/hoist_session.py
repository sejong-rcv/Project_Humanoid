"""Explicit, bounded REAL hold-only enable stage. No HOME or torque commands."""
import multiprocessing as mp
import time
import math
import uuid
import json
import os
from pathlib import Path
from .simulator_ipc import read_packet, write_packet


def hold_ready(packet):
    if not packet or packet.get('kind') != 'READ_ONLY' or packet.get('ipc_age_s', 99) > .5:
        return False
    s = packet.get('robot', {})
    return (s.get('fresh') is True and s.get('real') is True and s.get('mode') == 'LOW'
            and s.get('torque_on') is True and s.get('estop') is False
            and s.get('other_writer') is False and s.get('input_lowcmd_hz') == 0)


def run_hold(robot, stopped, report, seconds=None):
    from .hoist_hold import hoist_motion
    if robot.status().get('real') is not True:
        raise RuntimeError('REAL robot required')
    robot.attach_low()
    with hoist_motion(robot) as motion:
        report('HOLDING')
        deadline=float('inf') if seconds is None else time.monotonic()+seconds
        while time.monotonic()<deadline and not stopped():
            # No workflow targets: first physical stage is current-pose hold only.
            motion.move_by({'waist_yaw':0.}, duration=.02)
    report('ENDED')


def prepare_ready(packet):
    if not packet or packet.get('kind') != 'READ_ONLY' or not 0 <= packet.get('ipc_age_s', 99) <= .5:
        return False
    s=packet.get('robot',{})
    return (s.get('fresh') is True and s.get('real') is True and s.get('estop') is False
            and s.get('other_writer') is False and s.get('input_lowcmd_hz') == 0
            and s.get('mode') in ('NOT_READY','IDLE','STOP','HIGH_MOTION_STANDBY'))


def execute_torque_off(robot, clock=time.monotonic, sleep=time.sleep):
    """Explicit body torque-off, only after publisher shutdown; verify telemetry."""
    deadline=clock()+5.
    while True:
        state=robot.status()
        if state.get('real') is not True:
            raise RuntimeError('REAL robot confirmation required for torque OFF')
        if (state.get('fresh') and state.get('other_writer') is False
                and state.get('input_lowcmd_hz') == 0):break
        if clock()>=deadline:raise RuntimeError('Torque OFF blocked: telemetry/writer not quiet')
        sleep(.05)
    robot.torque_off()
    deadline=clock()+5.
    while clock()<deadline:
        state=robot.status()
        if state.get('fresh') and state.get('torque_on') is False:return
        sleep(.05)
    raise RuntimeError('Torque OFF requested but telemetry confirmation timed out')


def _torque_off_worker(directory, profile, xml):
    from .hoist_authority import ArmHoldHoistRobot
    path=Path(directory)/'status.json'
    try:
        write_packet(path,dict(status='TORQUE_OFF_REQUESTING',at=time.monotonic()))
        with ArmHoldHoistRobot(config=profile,cyclonedds_xml=xml,
                stopped=lambda: True,report=lambda *r: None) as robot:
            execute_torque_off(robot)
        write_packet(path,dict(status='TORQUE_OFF_CONFIRMED',at=time.monotonic()))
    except Exception as exc:
        write_packet(path,dict(status='FAULT',error=f'{type(exc).__name__}: {exc}',at=time.monotonic()))


def preset_ready(packet, *, torque_on=False):
    return bool(prepare_ready(packet) and packet['robot'].get('initialized') is True
                and (packet['robot'].get('torque_on') is False if torque_on
                     else packet['robot'].get('torque_on') is True))


def execute_preset(robot, preset, stopped, clock=time.monotonic, sleep=time.sleep):
    if preset not in ('HOME','WALK_STANDBY','TORQUE_ON'):raise ValueError('unknown manufacturer preset')
    if not preset_ready(dict(kind='READ_ONLY',ipc_age_s=0,robot=robot.status()),torque_on=preset=='TORQUE_ON'):
        raise RuntimeError('Preset requires fresh REAL initialized, torque ON, quiet standby/STOP')
    if stopped():return 'CANCELLED'
    requested=clock()
    if preset=='TORQUE_ON':robot.torque_on()
    elif preset=='HOME':robot.go_home()
    else:robot.set_walkmode_standby()
    while clock()-requested<20.:
        if stopped():
            # Cancel observation only; do not issue an automatic whole-body STOP.
            return 'CANCELLED'
        state=robot.status();ages=state.get('ages_s',{})
        # All completion observations must have arrived after this request.
        observed=all(isinstance(ages.get(k),(float,int)) and 0<=ages[k]<clock()-requested
                     for k in ('lowstate','robotstate','status'))
        if preset=='TORQUE_ON' and observed and state.get('fresh') and state.get('torque_on') is True:
            return 'TORQUE_ON_CONFIRMED'
        if (preset!='TORQUE_ON' and observed and state.get('fresh') and state.get('home_progress')==1
                and state.get('need_to_go_home') is False
                and state.get('mode') in ('HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY')):
            return preset+'_CONFIRMED'
        sleep(.05)
    raise RuntimeError(preset+' requested; completion not confirmed within 20s (motion state unknown)')


def _preset_worker(directory, profile, xml, preset):
    from .hoist_authority import ArmHoldHoistRobot
    directory=Path(directory)
    def report(status,error=''):
        write_packet(directory/'status.json',dict(status=status,error=error,at=time.monotonic()))
    try:
        report(preset+'_REQUESTING')
        with ArmHoldHoistRobot(config=profile,cyclonedds_xml=xml,
                stopped=lambda: True,report=report) as robot:
            result=execute_preset(robot,preset,lambda:(directory/'stop').exists())
            if result == 'HOME_CONFIRMED':
                from .home_waist_reference import robot_identity, save_home_waist
                reference=save_home_waist(directory.parent/'home_waist_reference.json',
                                           robot.status(), robot_identity(profile))
                write_packet(directory/'home_waist_reference.json', reference)
        report(result)
    except Exception as exc:report('FAULT',f'{type(exc).__name__}: {exc}')


def prepare_low(robot, stopped, report, *, on_home=None):
    if not prepare_ready(dict(kind='READ_ONLY',ipc_age_s=0,robot=robot.status())):
        raise RuntimeError('robot not ready for explicit HOME preparation')
    if stopped():raise RuntimeError('preparation cancelled')
    report('INITIALIZING_HOME')
    try:
        robot.initialize()
    except Exception:
        robot._hold_once()
        raise
    if stopped():
        robot._hold_once()
        raise RuntimeError('cancelled after HOME')
    if on_home is not None:
        on_home(robot.status())
    report('ENTERING_LOW')
    robot.prepare(mode='low')
    report('READY_LOW')


def shoulder_trial(motion, stopped, report):
    """Quintic +3 deg / return, 3 seconds per leg, stop checked every segment."""
    previous=0.
    for returning in (False,True):
        report('ARM_RETURN' if returning else 'ARM_OUT')
        for step in range(1,151):
            if stopped():
                report('CANCELLED');return 'CANCELLED'
            u=step/150.;s=u**3*(10+u*(-15+6*u))
            target=math.radians(3)*(1-s if returning else s)
            motion.move_by({'left_shoulder_pitch':target-previous},duration=.02)
            previous=target
    return 'ENDED'


def heartbeat_fresh(directory):
    from .record_motion import fresh
    return fresh(read_packet(Path(directory)/'heartbeat.json'), time.monotonic(), .5)


def ready_tow3_trial(motion, plan, directory, stopped, report, clock=time.monotonic, *, qp=None, held_q=None, skip_ready=False, allow_waist=True, continuous_tow3=False, recording=None, heartbeat_ok=None):
    from .tow_load_live import observe_from_environment
    from .tow_load_governor import governor_from_environment
    with observe_from_environment(motion), governor_from_environment(motion, directory):
        return _ready_tow3_trial(motion, plan, directory, stopped, report, clock,
            qp=qp, held_q=held_q, skip_ready=skip_ready, allow_waist=allow_waist,
            continuous_tow3=continuous_tow3, recording=recording, heartbeat_ok=heartbeat_ok)


def _ready_tow3_trial(motion, plan, directory, stopped, report, clock=time.monotonic, *, qp=None, held_q=None, skip_ready=False, allow_waist=True, continuous_tow3=False, recording=None, heartbeat_ok=None):
    from .ready_trial import execute_ready
    from .tow3_handover import Tow3Handover
    warning = ''
    original_report = report
    def gui_alive():
        return heartbeat_ok is None or heartbeat_ok()
    def automatic_cancelled():
        return stopped() or not gui_alive()
    def report(status, error=''):
        message = error or ('GUI heartbeat 지연: 입력 HOLD, 세션 유지' if not gui_alive() else warning)
        if message:
            original_report(status, message)
        else:
            original_report(status)
    held=[0.]*31;held[15:29]=plan[-1][0]
    ready_pose=held.copy()  # Saved endpoint, distinct from the attachment hold origin.
    if skip_ready:
        # Motion has completed warmup and fixed its command origin. Never
        # retarget to a pre-warmup measurement on the first 20ms hold command.
        origin=list(motion._current_q)
        write_packet(Path(directory)/'handover_origin.json',dict(
            at=clock(),source='core_current_q_after_motion_enter',q=origin,
            initial_position_source=getattr(motion,'_initial_position_source',None),
            earlier_measured_q=None if held_q is None else list(held_q)))
        held_q=origin
        held=origin.copy()
    bridge=Tow3Handover(held)
    if qp is not None or continuous_tow3:
        from .integrated_handover import IntegratedHandover
        if continuous_tow3:
            from .tow3_live import Tow3LiveHandover
            IntegratedHandover = Tow3LiveHandover
        if held_q is not None:
            held=list(held_q)
            if not skip_ready:held[15:29]=plan[-1][0]
        bridge=IntegratedHandover(held,qp,ready_pose,allow_waist=allow_waist)
    result='ENDED' if skip_ready else execute_ready(motion,plan,automatic_cancelled,report)
    if result!='ENDED':
        if stopped():return result
        warning='GUI heartbeat 지연으로 READY 취소: 마지막 목표 유지, 재개 입력 대기'
        bridge.acknowledge(motion._current_q)
    ready_initialized=not skip_ready
    run_deadline=None;last_report=clock()
    # Ignore any enable request made before READY completes.
    (Path(directory)/'tow3_control.json').unlink(missing_ok=True)
    report('WAIT_TOW3_ENABLE')
    last_input_event_stamp=None
    waist_log_warning=False
    waist_alignment_log_warning=False
    event_id=0
    record_motion_id=None
    cancelled_motion_id=None
    def next_bridge(post_grasp=False, record_handover=False):
        from .tow3_live import Tow3LiveHandover
        cls=Tow3LiveHandover if continuous_tow3 else type(bridge)
        if continuous_tow3 and post_grasp and os.environ.get('IGRIS_TEST_TOW_OFFSET')=='1':
            from .tow3_offset import Tow3OffsetHandover
            cls=Tow3OffsetHandover
        options = dict(record_handover=record_handover) if cls is Tow3LiveHandover else {}
        if cls is Tow3LiveHandover and record_handover and post_grasp:
            options['record_entry_seconds'] = 1.8
        return cls(list(motion._current_q),qp,ready_pose,allow_waist=allow_waist,**options)
    operator_stopped=stopped
    def stopped():
        if operator_stopped():
            return True
        if record_motion_id is not None:
            from .record_motion import measured_position
            measured_position(motion,exclusive=True)
        return False
    while not stopped():
        now=clock()
        if continuous_tow3:
            from .record_motion import execute_record_motion, RecordMotionWarning
            request=read_packet(Path(directory)/'record_motion_request.json')
            if isinstance(request,dict) and request.get('id') != record_motion_id:
                record_motion_id=request.get('id')
                write_packet(Path(directory)/'tow3_control.json',dict(enabled=False))
                bridge.pause()
                report('RECORD_MOTION')
                try:
                    execute_record_motion(motion,request,directory,stopped,report,clock=clock,
                                          heartbeat_ok=heartbeat_ok)
                except RecordMotionWarning as exc:
                    warning='Record 동작 취소: '+str(exc)+' — 마지막 목표 유지, 재개 입력 대기'
                bridge=next_bridge(post_grasp=request['motion']['action']=='post_grasp_place',
                                   record_handover=True)
                ready_initialized=True
                run_deadline=None
                # Old physical/GUI actions must not execute after a recording motion.
                events=read_packet(Path(directory)/'actions.json') or {}
                event_id=max([event_id]+[event['id'] for event in events.get('events',[])])
                report('WAIT_TOW3_ENABLE')
                continue
            cancellation=read_packet(Path(directory)/'record_motion_cancel.json') or {}
            if (record_motion_id is not None and cancellation.get('id')==record_motion_id
                    and cancellation.get('lease')==(request or {}).get('lease')
                    and cancelled_motion_id!=record_motion_id):
                cancelled_motion_id=record_motion_id
                bridge.pause()
                write_packet(Path(directory)/'tow3_control.json',dict(enabled=False))
                warning='Record 동작 취소: '+str(cancellation.get('reason') or '')+' — 재개 입력 대기'
                events=read_packet(Path(directory)/'actions.json') or {}
                event_id=max([event_id]+[event['id'] for event in events.get('events',[])])
        control=read_packet(Path(directory)/'tow3_control.json') or {}
        enabled=control.get('enabled') is True and (bridge.enabled or gui_alive())
        if enabled and not bridge.enabled:
            if continuous_tow3:
                from igris_core.core.robot import _finite_vector, _require_safe
                state=motion._backend.snapshot()
                _require_safe(state,mode=motion._active_mode,profile=motion._execution_profile,
                              allow_other_writer=motion._overlay_external_command)
                motor=_finite_vector(state.get('motor_q'),'motor q')
                joint=_finite_vector(state.get('joint_q'),'joint q')
                axes=[*range(15,29),*([0,1,2] if allow_waist else [])]
                previous=list(motion._current_q)
                if stopped():return 'CANCELLED'
                sample=read_packet(Path(directory)/'tow3_input.json') or {}
                stamp=sample.get('received_ns',0)
                fresh=isinstance(stamp,int) and 0<=time.monotonic_ns()-stamp<=500_000_000
                # Keep the contact command; measured rebasing releases the box squeeze.
                bridge.acknowledge(motion._current_q)
                bridge.enable(sample.get('q') if fresh else None)
                with (Path(directory)/'tow3_enable_origin.jsonl').open('a') as log:
                    log.write(json.dumps(dict(at=clock(),source='last_applied_command',
                        previous_command_q=previous,measured_motor_q=motor,measured_joint_q=joint,
                        applied_q=list(motion._current_q),owned_axes=axes,
                        tow3_received_ns=stamp,tow3_source_q=sample.get('q'),
                        entry_target_q=None if bridge.entry_target is None else bridge.entry_target.tolist(),
                        entry_duration_s=None if bridge.entry_target is None else bridge.entry_duration,
                        live_target_entry=getattr(bridge,'live_entry_elapsed',None) is not None,
                        offset_calibration=getattr(bridge,'calibration',None)))+'\n')
            from .ready_gains import restore_tracking_gains
            if not restore_tracking_gains(motion,automatic_cancelled):
                if stopped():return 'CANCELLED'
                bridge.pause()
                write_packet(Path(directory)/'tow3_control.json',dict(enabled=False))
                warning='GUI heartbeat 지연으로 gain 전환 취소: 마지막 목표 유지, 재개 입력 대기'
                continue
            warning=''
            if not continuous_tow3:bridge.enable()
            ready_initialized=True  # During operation Init must not revisit the recorded start.
            if run_deadline is None:run_deadline=now
        elif not enabled and bridge.enabled:bridge.pause()
        sample=read_packet(Path(directory)/'tow3_input.json') or {}
        stamp=sample.get('received_ns',0)
        fresh=gui_alive() and isinstance(stamp,int) and 0<=time.monotonic_ns()-stamp<=500_000_000
        if qp is not None or continuous_tow3:
            events=read_packet(Path(directory)/'actions.json') or {}
            for event in events.get('events',[]):
                if event['id']<=event_id:continue
                event_id=event['id']
                if not gui_alive():continue
                if 0<=time.monotonic_ns()-event['stamp']<=500_000_000:
                    if (event['action'] in ('ready','goto_home','pre_grasp_pose','post_grasp_pose')
                            and (recording is not None or event['action'] in ('pre_grasp_pose','post_grasp_pose'))):
                        from .ready_trial import plan_operator_ready, plan_init_pose
                        try:
                            velocity=getattr(motion,'_max_velocity_rad_s',.5)
                            if event['action']=='pre_grasp_pose':
                                from .pre_grasp_pose import plan_pre_grasp_pose
                                timed=plan_pre_grasp_pose(motion._current_q,velocity)
                                direction=timed.direction
                            elif event['action']=='post_grasp_pose':
                                from .post_grasp_pose import plan_post_grasp_pose
                                timed=plan_post_grasp_pose(motion._current_q,velocity)
                                direction=timed.direction
                            elif event['action']=='goto_home':
                                timed=plan_operator_ready(recording,motion._current_q,velocity,reverse=True)
                                direction='reverse'
                            else:
                                timed=plan_init_pose(recording,motion._current_q,velocity,
                                                     already_operating=ready_initialized)
                                direction=timed.direction
                        except (ValueError,OSError) as exc:
                            report('TOW3_READY_REJECTED',str(exc))
                            write_packet(Path(directory)/'ready_result.json',dict(status='REJECTED',error=str(exc)))
                            continue
                        write_packet(Path(directory)/'ready_plan.json',dict(
                            direction=direction,duration_s=timed.duration,
                            connection_s=sum(d for _,d in timed.connection),peak_rad_s=timed.peak))
                        write_packet(Path(directory)/'ready_result.json',dict(status='PLAYING',direction=direction))
                        result=execute_ready(motion,timed,automatic_cancelled,report,clock=clock)
                        if result!='ENDED':
                            if stopped():return result
                            warning='GUI heartbeat 지연으로 자세 이동 취소: 마지막 목표 유지, 재개 입력 대기'
                        ready_initialized=not timed.reverse
                        bridge=next_bridge(post_grasp=event['action']=='post_grasp_pose')
                        write_packet(Path(directory)/'tow3_control.json',dict(enabled=False))
                        write_packet(Path(directory)/'ready_result.json',dict(
                            status='COMPLETED' if result=='ENDED' else 'CANCELLED',direction=direction,error=warning))
                        run_deadline=None
                        report('WAIT_TOW3_ENABLE')
                        continue
                    bridge.action(event['action'])
            axes=sample.get('axes') or [0.]*6
            from .gui_waist_jog import read_and_resolve_gui_waist_axes
            axes=read_and_resolve_gui_waist_axes(directory,axes,time.monotonic_ns(),
                enabled=bridge.enabled,fresh=fresh,allow_waist=allow_waist)
            from .tow3_continuous import (Tow3ContinuousHandover, append_waist_velocity_event,
                                          append_waist_alignment_event)
            if isinstance(bridge, Tow3ContinuousHandover):
                q,status=bridge.step(sample.get('q'),fresh=fresh,now=now,
                    waist_axis=axes[0] if allow_waist else 0.,width_axis=axes[3],
                    source_received_ns=stamp,
                    shoulder_interpolation_enabled=sample.get('shoulder_interpolation_enabled') is not False)
                try:
                    append_waist_velocity_event(directory,bridge,at=now,
                        received_ns=stamp,status=status)
                except OSError as exc:
                    if not waist_log_warning:
                        print(f'WARNING: waist velocity telemetry log unavailable: {exc}',flush=True)
                        waist_log_warning=True
                if bridge.waist_alignment_pending is not None:
                    try:
                        alignment_snapshot=motion._backend.snapshot()
                    except Exception as exc:
                        alignment_snapshot=dict(snapshot_error=f'{type(exc).__name__}: {exc}')
                    try:
                        append_waist_alignment_event(directory,bridge,at=now,
                            received_ns=stamp,snapshot=alignment_snapshot,status=status)
                    except Exception as exc:
                        bridge.waist_alignment_pending=None
                        if not waist_alignment_log_warning:
                            print(f'WARNING: waist alignment telemetry log unavailable: {exc}',flush=True)
            else:
                q,status=bridge.step(sample.get('q'),fresh=fresh,now=now,
                    waist_axis=axes[0] if allow_waist else 0.,width_axis=axes[3])
        else:q,status=bridge.step(sample.get('q'),fresh=fresh)
        calibration=getattr(bridge,'calibration_event',None)
        if calibration is not None:
            with (Path(directory)/'tow3_offset_calibration.jsonl').open('a') as log:
                log.write(json.dumps(dict(logged_at=now,**calibration))+'\n')
            bridge.calibration_event=None
        if bridge.input_event is not None and stamp!=last_input_event_stamp:
            # Persist before issuing a command; later input snapshots cannot erase evidence.
            with (Path(directory)/'tow3_input_events.jsonl').open('a') as log:
                log.write(json.dumps(dict(at=now,received_ns=stamp,source=sample.get('q'),
                    **bridge.input_event))+'\n')
            last_input_event_stamp=stamp
        from .tow3_continuous import send_handover_target
        if not send_handover_target(motion,bridge,q,allow_waist=allow_waist and (qp is not None or continuous_tow3),stopped=stopped,
                observation_context=dict(status=status, input_fresh=fresh,
                    input_received_ns=stamp, planning_monotonic_s=now)):
            return 'CANCELLED'
        if getattr(bridge,'boundary_warning',''):
            warning=bridge.boundary_warning
        if now-last_report>=.2:
            from .tow_load_governor import report_governor
            report_governor(motion, directory, now)
            label='CONTINUOUS_TRACKING' if status=='TRACKING' and getattr(bridge,'stream_samples',None) is not None else status
            report('WAIT_TOW3_ENABLE' if run_deadline is None else 'TOW3_'+label)
            last_report=now
    return 'CANCELLED'


def _worker(directory, profile, xml, prepare=False, trial='hold', ready=None):
    from .hoist_authority import ArmHoldHoistRobot
    directory=Path(directory)
    # Real sessions use continuous TOW3 only. Keep QP absent from this worker;
    # Object-QP remains available to offline analysis and standalone preview.
    qp=None
    recovery={}
    def report(status, error=''):
        if status in ('ARM_SAFETY_HOLD','ARM_HOLD_UNAVAILABLE','SENDER_DETACHED_NO_GLOBAL_HOLD'):
            recovery.update(safety_status=status,safety_error=error)
        packet=dict(status=status,error=error,at=time.monotonic(),**recovery)
        write_packet(directory/'status.json', packet)
        with (directory/'lifecycle.jsonl').open('a') as log:
            log.write(json.dumps(packet)+'\n')
    def stopped():
        heart=read_packet(directory/'heartbeat.json')
        return ((directory/'stop').exists() or not heart
                or time.monotonic()-heart['at']>.5)
    try:
        report('CONNECTING')
        # Real sessions use continuous TOW3; Object-QP is preview/offline only.
        with ArmHoldHoistRobot(config=profile,cyclonedds_xml=xml,
                minimum_motion_duration_s=.01,stopped=stopped,report=report) as robot:
            # Subscriber startup is read-only and bounded.
            deadline=time.monotonic()+5
            while not robot.status().get('fresh') and time.monotonic()<deadline:
                if stopped():return
                time.sleep(.05)
            if stopped():return
            if trial=='resume':
                if prepare == 'current':
                    robot.enter_low_current()
                else:
                    robot.attach_low()  # Already LOW only; never bypass manufacturer HOME preset.
                from .hoist_hold import hoist_motion
                plan=[(ready['samples'][-1]['q31'][15:29],.02)]
                with hoist_motion(robot) as motion:
                    result=ready_tow3_trial(motion,plan,directory,lambda:(directory/'stop').exists(),report,
                        qp=qp,held_q=robot.status()['joint_q'],skip_ready=True,continuous_tow3=True,recording=ready,
                        heartbeat_ok=lambda:heartbeat_fresh(directory))
                report(result)
            elif prepare:
                if prepare == 'current':
                    robot.enter_low_current()
                    report('READY_LOW')
                else:
                    from .home_waist_reference import robot_identity, save_home_waist
                    prepare_low(robot,stopped,report,on_home=lambda state: save_home_waist(
                        directory.parent/'home_waist_reference.json', state, robot_identity(profile)))
                while prepare != 'current' and not (directory/'enable').exists():
                    if stopped():
                        report('ENDING');return
                    time.sleep(.05)
                if prepare != 'current':
                    trial=read_packet(directory/'enable').get('trial','hold')
                plan=None
                if trial in ('ready','ready_tow3'):
                    from .ready_trial import plan_operator_ready as plan_ready,execute_ready
                    plan=plan_ready(ready,robot.status()['joint_q'],robot.max_velocity_rad_s)
                    write_packet(directory/'ready_plan.json',dict(steps=len(plan),duration_s=sum(d for _,d in plan),workspace='operator confirmed cleared; self collision not certified'))
                from .hoist_hold import hoist_motion
                with hoist_motion(robot) as motion:
                    result='ENDED'
                    if trial=='shoulder':result=shoulder_trial(motion,stopped,report)
                    elif trial=='ready':result=execute_ready(motion,plan,stopped,report)
                    elif trial=='ready_tow3':result=ready_tow3_trial(motion,plan,directory,lambda:(directory/'stop').exists(),report,qp=qp,held_q=robot.status()['joint_q'],continuous_tow3=True,recording=ready,heartbeat_ok=lambda:heartbeat_fresh(directory))
                    else:
                        report('HOLDING')
                        while not stopped():
                            motion.move_by({'waist_yaw':0.},duration=.02)
                report(result)
            elif trial in ('shoulder','ready','ready_tow3'):
                from .hoist_hold import hoist_motion
                robot.attach_low()
                if trial in ('ready','ready_tow3'):
                    from .ready_trial import plan_operator_ready as plan_ready,execute_ready
                    plan=plan_ready(ready,robot.status()['joint_q'],robot.max_velocity_rad_s)
                with hoist_motion(robot) as motion:
                    if trial=='ready_tow3':result=ready_tow3_trial(motion,plan,directory,lambda:(directory/'stop').exists(),report,qp=qp,held_q=robot.status()['joint_q'],continuous_tow3=True,recording=ready,heartbeat_ok=lambda:heartbeat_fresh(directory))
                    else:result=execute_ready(motion,plan,stopped,report) if trial=='ready' else shoulder_trial(motion,stopped,report)
                report(result)
            else:run_hold(robot,stopped,report)
    except Exception as exc:
        report('FAULT',f'{type(exc).__name__}: {exc}')


class HoistSession:
    def __init__(self, profile, xml, root, ready=None):
        self.ready=ready
        self.profile=str(Path(profile).resolve());self.xml=str(Path(xml).resolve())
        self.root=Path(root);self.directory=None;self.process=None
        self.events=[]
        self.torque_off_pending=None

    def start(self, packet, prepare=False, trial='hold'):
        if self.torque_off_pending is not None:raise RuntimeError('Torque OFF shutdown pending')
        if trial not in ('hold','shoulder','ready','ready_tow3','resume'):raise ValueError('unknown trial')
        if self.process is not None:
            if self.process.is_alive():raise RuntimeError('A session is already active')
            self.process.join();self.process=None;self.events=[]
        eligible=prepare_ready(packet) if prepare else hold_ready(packet)
        if not eligible:
            raise RuntimeError('fresh REAL telemetry and compatible quiet mode required')
        self.directory=self.root/('hoist_hold_'+uuid.uuid4().hex)
        self.directory.mkdir(parents=True)
        from .tow_load_governor import write_session_config
        write_session_config(self.directory, getattr(self, 'load_governor_config', None))
        self.heartbeat()
        self.process=mp.get_context('spawn').Process(target=_worker,
            args=(str(self.directory),self.profile,self.xml,prepare,trial,self.ready),daemon=False)
        self.process.start()

    def enable(self, packet, trial='hold'):
        if trial not in ('hold','shoulder','ready','ready_tow3'):raise ValueError('unknown trial')
        if not hold_ready(packet):raise RuntimeError('fresh REAL LOW required')
        if self.snapshot()['status'] != 'READY_LOW':raise RuntimeError('preparation not complete')
        write_packet(self.directory/'enable',dict(trial=trial))

    def heartbeat(self):
        if self.torque_off_pending is not None:
            if self.process is not None and self.process.is_alive():
                if time.monotonic()-self.torque_off_pending>10.:
                    self.torque_off_pending=None
                    write_packet(self.directory/'torque_off_error.json',dict(error='Sender shutdown timeout; Torque OFF not sent'))
                return
            if self.process is not None:self.process.join()
            self.torque_off_pending=None
            self.directory=self.root/('torque_off_'+uuid.uuid4().hex)
            self.directory.mkdir(parents=True)
            self.process=mp.get_context('spawn').Process(target=_torque_off_worker,
                args=(str(self.directory),self.profile,self.xml),daemon=False)
            self.process.start()
            return
        if self.directory:
            write_packet(self.directory/'heartbeat.json',dict(at=time.monotonic()))

    def tow3_input(self, q, received_ns, axes=None, *, shoulder_interpolation_enabled=True):
        if self.directory:
            write_packet(self.directory/'tow3_input.json',dict(q=None if q is None else list(map(float,q)),received_ns=int(received_ns),axes=None if axes is None else list(map(float,axes)),
                shoulder_interpolation_enabled=shoulder_interpolation_enabled))

    def action(self, action, stamp):
        if self.directory:
            self.events.append(dict(id=len(self.events)+1,action=action,stamp=stamp))
            write_packet(self.directory/'actions.json',dict(events=self.events))

    def tow3_control(self, enabled):
        state=self.snapshot()['status']
        if state!='WAIT_TOW3_ENABLE' and not state.startswith('TOW3_'):
            raise RuntimeError('READY-to-TOW3 session is not waiting/running')
        write_packet(self.directory/'tow3_control.json',dict(enabled=bool(enabled)))

    def snapshot(self):
        if self.torque_off_pending is not None:
            return dict(status='STOPPING_FOR_TORQUE_OFF',error='',at=time.monotonic())
        packet=read_packet(self.directory/'status.json') if self.directory else None
        off_error=read_packet(self.directory/'torque_off_error.json') if self.directory else None
        if off_error:return dict(status='FAULT',**off_error)
        if self.process and not self.process.is_alive() and (not packet or packet['status'] not in ('ENDED','FAULT','CANCELLED','TORQUE_OFF_CONFIRMED','TORQUE_ON_CONFIRMED','HOME_CONFIRMED','WALK_STANDBY_CONFIRMED','SENDER_DETACHED_NO_GLOBAL_HOLD','ARM_HOLD_UNAVAILABLE')):
            return dict(status='FAULT',error=f'worker exited {self.process.exitcode}; hold acknowledgement unknown')
        return packet or dict(status='DISABLED',error='')

    def stop(self):
        if self.directory:(self.directory/'stop').touch()

    def request_torque_off(self):
        if self.torque_off_pending is not None:return
        if self.directory and self.directory.name.startswith('torque_off_') and self.process and self.process.is_alive():
            raise RuntimeError('Torque OFF already in progress')
        self.stop()
        self.torque_off_pending=time.monotonic()

    def request_preset(self, packet, preset):
        if preset not in ('HOME','WALK_STANDBY','TORQUE_ON'):raise ValueError('unknown manufacturer preset')
        if self.torque_off_pending is not None or (self.process and self.process.is_alive()):
            raise RuntimeError('먼저 제어 종료 후 프로세스 종료를 기다리세요')
        if not preset_ready(packet,torque_on=preset=='TORQUE_ON'):raise RuntimeError('초기화 / Torque 상태 / STOP 또는 standby / 송신 정지 확인 필요')
        if self.process:self.process.join()
        self.directory=self.root/('preset_'+uuid.uuid4().hex)
        self.directory.mkdir(parents=True)
        self.process=mp.get_context('spawn').Process(target=_preset_worker,
            args=(str(self.directory),self.profile,self.xml,preset),daemon=False)
        self.process.start()

    def close(self):
        self.torque_off_pending=None
        self.stop()
        if self.process:self.process.join(timeout=5)
        # Never forcibly kill a command owner; retain evidence if it cannot exit.
