"""Manufacturer WALK_LOW: TOW3 arms and joystick waist yaw.

Attachment captures measured waist coordinates; no recorded HOME reference.
The existing manufacturer-internal LowCmd composition remains unchanged.
"""
import json
import logging
import multiprocessing as mp
import os
import time
import uuid
from pathlib import Path

from .simulator_ipc import read_packet, write_packet


def record_telemetry_fault(directory, error):
    """Persist the rejecting Core snapshot, never a post-cleanup status read."""
    diagnostics = getattr(error, 'telemetry_diagnostics', None)
    if diagnostics is None:
        return
    try:
        write_packet(Path(directory)/'telemetry_fault.json', dict(
            pid=os.getpid(), at=time.monotonic(), wall_time_s=time.time(),
            error=f'{type(error).__name__}: {error}', diagnostics=diagnostics))
    except OSError:
        logging.getLogger(__name__).exception('Could not save telemetry fault diagnostics')


def policy_frame_ready(state):
    """Manufacturer runs its walking policy internally; no external frame needed."""

    if not isinstance(state, dict):
        return False
    return (state.get('fresh') is True and state.get('real') is True
            and state.get('mode')=='WALK_LOW' and state.get('initialized') is True
            and state.get('torque_on') is True and state.get('estop') is False)


def walk_low_ready(packet):
    """UI gate for attaching an arms-only overlay to a policy already running."""

    return (isinstance(packet,dict) and packet.get('kind')=='READ_ONLY'
            and 0.<=packet.get('ipc_age_s',99)<=.5
            and policy_frame_ready(packet.get('robot')))


def walk_low_prepare_ready(packet):
    """UI gate for the explicit HOME → WALK_LOW vendor transition."""

    if not isinstance(packet,dict) or packet.get('kind')!='READ_ONLY' or packet.get('ipc_age_s',99)>.5:
        return False
    state=packet.get('robot',{})
    return (state.get('fresh') is True and state.get('real') is True
            and state.get('estop') is False and state.get('other_writer') is False
            and state.get('initialized') is True and state.get('torque_on') is True
            and state.get('mode') in ('NOT_READY','IDLE','STOP','HIGH_MOTION_STANDBY',
                                      'WALK_HIGH_MOTION_STANDBY'))


def walk_standby_state_ready(state, *, standby_completed=False):
    """Generic standby also follows HOME, so it needs a completed preset receipt."""
    mode=state.get('mode')
    return ((mode=='WALK_HIGH_MOTION_STANDBY'
             or (mode=='HIGH_MOTION_STANDBY' and standby_completed is True))
            and state.get('need_to_go_home') is False
            and state.get('home_progress')==1)


def walk_low_transition_ready(packet, *, standby_completed=False):
    return (walk_low_prepare_ready(packet)
            and walk_standby_state_ready(packet['robot'],
                                         standby_completed=standby_completed))


def _policy_wait(robot, stopped, report):
    last_report=0.
    while not stopped():
        state=robot.status()
        if policy_frame_ready(state):
            report('WALK_LOW_READY')
            return True
        now=time.monotonic()
        if now-last_report>=.25:
            report('WAIT_WALK_LOW',
                   'waiting for fresh WALK_LOW robot state; no external policy frame required')
            last_report=now
        time.sleep(.05)
    # If the policy became visible before the user ended the session, return
    # only our (not-yet-created) overlay slot rather than sending global Hold.
    if policy_frame_ready(robot.status()):
        robot._release_walk_low_overlay_once()
    return False


def _worker(directory, profile, xml, ready, transition, enable_walk=False, from_standby=False, run_ready=False):
    from .walk_low_authority import PolicyOwnedWalkRobot
    from .hoist_session import ready_tow3_trial, heartbeat_fresh
    directory=Path(directory)

    def report(status,error=''):
        write_packet(directory/'status.json',dict(status=status,error=error,at=time.monotonic()))

    def stopped():
        heart=read_packet(directory/'heartbeat.json')
        return ((directory/'stop').exists() or not heart or time.monotonic()-heart['at']>.5)

    try:
        report('CONNECTING')
        with PolicyOwnedWalkRobot(config=profile,cyclonedds_xml=xml,minimum_motion_duration_s=.01) as robot:
            deadline=time.monotonic()+5.
            while not robot.status().get('fresh') and time.monotonic()<deadline:
                if stopped():
                    return
                time.sleep(.05)
            if not robot.status().get('fresh'):
                raise RuntimeError('fresh RobotState/LowState required')
            if stopped():
                return
            if from_standby:
                report('ENTERING_WALK_LOW')
                robot.activate_from_standby()
            elif transition:
                if not robot.prepare_walk_sequence(stopped=stopped, report=report,
                                                   enable_walk=enable_walk):
                    report('CANCELLED', 'Preparation cancelled; no global STOP/Hold sent')
                    return
            else:
                report('ATTACHING_WALK_LOW')
                robot.prepare(mode='walk_low')
            if not _policy_wait(robot,stopped,report):
                report('CANCELLED')
                return
            state=robot.status()
            # Attachment is not a posture skill: seed from measured arms only.
            plan=[(list(ready['samples'][-1]['q31'][15:29]),0.)]
            if run_ready:
                from .ready_trial import plan_operator_ready as plan_ready
                plan=plan_ready(ready,state['joint_q'],robot.max_velocity_rad_s)
            write_packet(directory/'ready_plan.json',dict(
                steps=len(plan) if run_ready else 0,duration_s=sum(t for _,t in plan),skipped=not run_ready,
                ownership='arms and waist yaw/roll/pitch; manufacturer handles gait internally',
            ))
            qp=None  # Real WALK_LOW operator flow is continuous TOW3, not Object-QP.
            requested_motion=robot.motion(owned_joints=['arms','waist_yaw','waist_roll','waist_pitch'],exit_policy='release_overlay',
                                          tracking_error_gate=False, sender_gap_gate=False)
            # A saved HOME pose is not a prerequisite for attaching arms. Do
            # not turn the optional Core HOME latch into a roll/pitch command.
            with requested_motion as motion:
                last_boundary_log=-float('inf')
                boundary_count=0
                def record_boundary(result):
                    import json
                    nonlocal last_boundary_log, boundary_count
                    boundary_count+=1
                    now=time.monotonic()
                    if now-last_boundary_log < 1.:return
                    last_boundary_log=now
                    event=dict(at=now,boundary_count=boundary_count,**result)
                    event['last_trace']=motion.trace[-1] if motion.trace else None
                    with (directory/'boundary_events.jsonl').open('a') as log:
                        log.write(json.dumps(event)+'\n')
                motion._boundary_result_observer=record_boundary
                result=ready_tow3_trial(motion,plan,directory,lambda:(directory/'stop').exists(),report,
                    qp=qp,held_q=state['joint_q'],allow_waist=True,skip_ready=not run_ready,
                    continuous_tow3=True,recording=ready,heartbeat_ok=lambda:heartbeat_fresh(directory))
            report('OVERLAY_STOPPED_NO_MODE_COMMAND' if result in ('ENDED','CANCELLED') else result)
    except Exception as exc:
        record_telemetry_fault(directory, exc)
        report('FAULT',f'{type(exc).__name__}: {exc}')


class WalkLowSession:
    """Mailbox-driven REAL WALK_LOW arms overlay; server start remains inert."""

    def __init__(self, profile, xml, root, ready):
        self.profile=str(Path(profile).resolve());self.xml=str(Path(xml).resolve())
        self.root=Path(root);self.ready=ready
        self.directory=None;self.process=None;self.events=[]

    def start(self, packet, *, transition=False, enable_walk=False, from_standby=False, run_ready=False):
        if self.process is not None:
            if self.process.is_alive():
                raise RuntimeError('A WALK_LOW session is already active')
            self.process.join();self.process=None;self.events=[]
        eligible=(walk_low_prepare_ready(packet) and packet['robot'].get('mode')=='WALK_HIGH_MOTION_STANDBY') if from_standby else (walk_low_prepare_ready(packet) if transition else walk_low_ready(packet))
        if not eligible:
            raise RuntimeError(
                'fresh initialized torque-ON telemetry required: active WALK_LOW for attach, quiet state for preparation'
            )
        self.directory=self.root/('walk_low_overlay_'+uuid.uuid4().hex)
        self.directory.mkdir(parents=True)
        from .tow_load_governor import write_session_config
        write_session_config(self.directory, getattr(self, 'load_governor_config', None))
        self.heartbeat()
        self.process=mp.get_context('spawn').Process(target=_worker,
            args=(str(self.directory),self.profile,self.xml,self.ready,bool(transition),bool(enable_walk),bool(from_standby),bool(run_ready)),daemon=False)
        self.process.start()

    def heartbeat(self):
        if self.directory:
            write_packet(self.directory/'heartbeat.json',dict(at=time.monotonic()))

    def tow3_input(self, q, received_ns, axes=None, *, shoulder_interpolation_enabled=True):
        if self.directory:
            write_packet(self.directory/'tow3_input.json',dict(
                q=None if q is None else list(map(float,q)),received_ns=int(received_ns),
                axes=None if axes is None else list(map(float,axes)),
                shoulder_interpolation_enabled=shoulder_interpolation_enabled))

    def action(self, action, stamp):
        if self.directory:
            self.events.append(dict(id=len(self.events)+1,action=action,stamp=stamp))
            write_packet(self.directory/'actions.json',dict(events=self.events))

    def tow3_control(self, enabled):
        state=self.snapshot()['status']
        if state!='WAIT_TOW3_ENABLE' and not state.startswith('TOW3_'):
            raise RuntimeError('WALK_LOW arms overlay is not waiting/running')
        write_packet(self.directory/'tow3_control.json',dict(enabled=bool(enabled)))

    def snapshot(self):
        packet=read_packet(self.directory/'status.json') if self.directory else None
        if self.process and not self.process.is_alive() and (not packet or packet['status'] not in ('OVERLAY_RELEASED_TO_POLICY','OVERLAY_STOPPED_NO_MODE_COMMAND','FAULT','CANCELLED')):
            return dict(status='FAULT',error=f'worker exited {self.process.exitcode}; policy handover unknown')
        return packet or dict(status='DISABLED',error='')

    def stop(self):
        if self.directory:
            (self.directory/'stop').touch()

    def close(self):
        self.stop()
        if self.process:
            self.process.join(timeout=5)
        # Never kill a live LowCmd owner; preserve its mailbox evidence.
