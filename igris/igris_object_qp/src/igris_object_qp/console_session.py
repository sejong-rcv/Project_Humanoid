"""Explicit operator requests over the existing hoist/walking sessions."""
import multiprocessing as mp
import math
import time
import tomllib
import uuid
from pathlib import Path

from .hoist_session import HoistSession, prepare_ready, hold_ready
from .walk_low_session import (WalkLowSession, walk_low_ready, walk_low_prepare_ready,
                               walk_low_transition_ready)
from .simulator_ipc import read_packet, write_packet


def lowcmd_resume_ready(packet):
    state = (packet or {}).get('robot', {})
    return ((hold_ready(packet) or walk_low_ready(packet))
            and state.get('other_writer') is False and state.get('input_lowcmd_hz') == 0)


def _source_observed_after(packet, source, completed_at):
    state=packet.get('robot',{})
    ages=state.get('snapshot_ages_s',state.get('ages_s'))
    if ages is None:
        # Compatibility with snapshots that do not carry source ages.
        return packet.get('at',float('inf'))>completed_at
    age=ages.get(source)
    at=packet.get('at')
    if not isinstance(age,(int,float)) or not isinstance(at,(int,float)):
        return False
    return math.isfinite(at) and math.isfinite(age) and age>=0 and at-age>completed_at


def _source_current(packet, source, source_budget_s):
    state=packet.get('robot',{})
    ipc_age=packet.get('ipc_age_s',0.)
    ipc_current=(isinstance(ipc_age,(int,float)) and not isinstance(ipc_age,bool)
                 and math.isfinite(ipc_age) and 0<=ipc_age<=.5)
    snapshot_ages=state.get('snapshot_ages_s')
    aggregate_ages=state.get('ages_s')
    if snapshot_ages is not None:
        age=snapshot_ages.get(source)
        limit=source_budget_s
    elif aggregate_ages is not None:
        age=aggregate_ages.get(source)
        limit=source_budget_s+ipc_age if ipc_current else source_budget_s
    else:
        # Compatibility only for packets which genuinely predate source ages.
        return state.get('fresh') is True and ipc_current
    return (ipc_current and isinstance(age,(int,float)) and not isinstance(age,bool)
            and math.isfinite(age) and 0<=age<=limit)


def _source_age_limits(profile):
    with Path(profile).open('rb') as stream:
        robot=tomllib.load(stream).get('robot',{})
    stale=float(robot.get('stale_after_s',.25))
    return {
        'robotstate':float(robot.get('robotstate_stale_after_s',stale)),
        'status':float(robot.get('status_stale_after_s',stale)),
    }


def execute_console_command(robot, command, *, standby_completed=False):
    if command == 'activate_walk_low':
        state = robot.activate_from_standby(standby_completed=standby_completed)
        if not isinstance(state, dict) or state.get('fresh') is not True or state.get('mode') != 'WALK_LOW':
            raise RuntimeError('WALK_LOW telemetry confirmation failed after walk command')
        return 'WALK_LOW_READY'
    if command == 'walk_standby':
        def check():
            state=robot.status()
            if not walk_low_prepare_ready(dict(kind='READ_ONLY',ipc_age_s=0,robot=state)) or not robot._home_confirmed(state):
                raise RuntimeError('Walk Standby: 먼저 HOME 완료 및 비활성 상태 확인 필요')
        check(); robot._backend.require_quiet(3); check()
        response_at=robot._backend.command('standby')
        robot._backend.wait_walk_standby(after=response_at)
        return 'WALK_STANDBY_READY'
    if command == 'initialize_home':
        if not prepare_ready(dict(kind='READ_ONLY', ipc_age_s=0, robot=robot.status())):
            raise RuntimeError('초기 준비: fresh REAL / 송신 정지 / 비활성 모드 필요')
        robot.initialize()  # Deliberately no prepare()/LOW/LowCmd.
        return 'HOME_READY'
    if command == 'joint_hold':
        state = robot.status()
        if not state.get('fresh') or state.get('real') is not True:
            raise RuntimeError('Joint Hold: fresh REAL 상태 확인 필요; 물리 E-stop은 별도')
        # This is an explicit user request, never an exception handler.
        robot.hold_position()
        return 'JOINT_HOLD_REQUESTED'
    raise ValueError('unknown console command')


def _command_worker(directory, profile, xml, command, standby_completed=False):
    if command == 'activate_walk_low':
        from .walk_low_authority import PolicyOwnedWalkRobot as Robot
    else:
        from igris_core import Robot
    path = Path(directory)/'status.json'
    try:
        write_packet(path, dict(status=command.upper(), at=time.monotonic()))
        with Robot(config=profile, cyclonedds_xml=xml) as robot:
            deadline = time.monotonic()+5
            while not robot.status().get('fresh') and time.monotonic()<deadline:
                time.sleep(.05)
            result = execute_console_command(robot, command,
                                             standby_completed=standby_completed)
            if command == 'initialize_home':
                from .home_waist_reference import robot_identity, save_home_waist
                reference = save_home_waist(Path(directory).parent/'home_waist_reference.json',
                                            robot.status(), robot_identity(profile))
                write_packet(Path(directory)/'home_waist_reference.json', reference)
        write_packet(path, dict(status=result, at=time.monotonic()))
    except Exception as exc:
        write_packet(path, dict(status='FAULT', error=f'{type(exc).__name__}: {exc}', at=time.monotonic()))


class ConsoleSession:
    def __init__(self, profile, xml, root, ready):
        self.root = Path(root)
        walk_profile = Path(profile).with_name('ig17.walk_low_object_qp.toml')
        if not walk_profile.is_file():
            raise ValueError(f'보행 프로파일 없음: {walk_profile}')
        self.hoist = HoistSession(profile, xml, root, ready=ready)
        self.walk = WalkLowSession(walk_profile, xml, root, ready)
        self._standby_source_age_limits = _source_age_limits(walk_profile)
        # Each mode owns a separate next-session snapshot. Explicit GUI ON/OFF
        # settings take precedence over inherited shell environment variables.
        from .tow_load_governor import default_console_config
        self.hoist.load_governor_config = default_console_config()
        self.walk.load_governor_config = default_console_config()
        self.mode = '호이스트'
        self.shoulder_interpolation_enabled = True
        self.command_process = None
        self.command_directory = None
        self.pending = None
        self.error = ''
        self._standby_invalidated = False
        self._standby_invalidated_reason = ''
        self._standby_monitor_confirmed = False

    @property
    def active(self): return self.hoist if self.mode == '호이스트' else self.walk
    @property
    def process(self): return self.command_process or self.active.process
    @property
    def directory(self): return self.active.directory

    def busy(self):
        return bool(self.pending or any(p and p.is_alive() for p in
            (self.command_process, self.hoist.process, self.walk.process)))

    def select_mode(self, mode):
        if mode not in ('호이스트','보행 모드'): raise ValueError('unknown mode')
        if mode == self.mode: return
        if self.busy(): raise RuntimeError('제어 종료 후 모드를 선택하세요')
        self.mode = mode

    def configure_load_governor(self, config):
        if self.busy():
            raise RuntimeError('제어 종료 후 부하 필터를 설정하세요. 실행 중 변경은 지원하지 않습니다.')
        from copy import deepcopy
        from .tow_load_governor import validate_session_config
        config = validate_session_config(config)
        self.hoist.load_governor_config = deepcopy(config)
        self.walk.load_governor_config = deepcopy(config)

    def _launch(self, command):
        # Capture only this console's current completed preset, before replacing
        # its command directory. Never recover a receipt from historical runs.
        standby_completed = (command=='activate_walk_low'
                             and self._standby_monitor_confirmed
                             and not self._standby_invalidated)
        if self.command_process: self.command_process.join()
        self.command_directory = self.root/('console_'+uuid.uuid4().hex)
        self.command_directory.mkdir(parents=True)
        self._standby_invalidated = False
        self._standby_invalidated_reason = ''
        self._standby_monitor_confirmed = False
        self.command_process = mp.get_context('spawn').Process(target=_command_worker,
            args=(str(self.command_directory), self.active.profile, self.active.xml,
                  command, standby_completed), daemon=False)
        self.command_process.start()

    def walk_standby_completed(self, packet=None):
        if self.error or self._standby_invalidated or self.command_directory is None:
            return False
        result=read_packet(self.command_directory/'status.json') or {}
        if result.get('status')!='WALK_STANDBY_READY':
            return False
        if packet is None:
            return self._standby_monitor_confirmed
        state=packet.get('robot',{})
        completed_at=result.get('at',0.)
        reason=''
        # A new IPC snapshot can contain a pre-completion DDS or web sample.
        # Only the relevant source's post-completion observation can revoke
        # the receipt. Live transition guards still reject that old bad sample.
        robot_current = (_source_observed_after(packet,'robotstate',completed_at)
                         and _source_current(packet,'robotstate',
                             self._standby_source_age_limits['robotstate']))
        status_current = (_source_observed_after(packet,'status',completed_at)
                          and _source_current(packet,'status',
                              self._standby_source_age_limits['status']))
        mode=state.get('mode')
        if robot_current:
            transitional = mode == 'HIGH_MOTION_ACTIVE'
            if mode not in ('HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY') and (
                    self._standby_monitor_confirmed or not transitional):
                reason=f"RobotState mode={mode}"
        if not reason and status_current:
            for key,expected in (('initialized',True),('torque_on',True),
                                 ('estop',False),('need_to_go_home',False)):
                if state.get(key) is not expected:
                    reason=f"status {key}={state.get(key)}";break
            if (not reason and self._standby_monitor_confirmed
                    and state.get('home_progress')!=1):
                reason=f"status home_progress={state.get('home_progress')}"
        if reason:
            self._standby_invalidated=True
            self._standby_invalidated_reason=reason
            return False
        if not self._standby_monitor_confirmed:
            ipc_age=packet.get('ipc_age_s')
            self._standby_monitor_confirmed = bool(
                packet.get('kind') == 'READ_ONLY'
                and isinstance(ipc_age,(int,float)) and not isinstance(ipc_age,bool)
                and math.isfinite(ipc_age) and 0<=ipc_age<=.5
                and state.get('fresh') is True and state.get('real') is True
                and robot_current and status_current
                and mode in ('HIGH_MOTION_STANDBY','WALK_HIGH_MOTION_STANDBY')
                and state.get('home_progress') == 1
                and state.get('need_to_go_home') is False
                and state.get('initialized') is True
                and state.get('torque_on') is True
                and state.get('estop') is False)
        return self._standby_monitor_confirmed

    def initialize_home(self, packet):
        if self.busy() or not prepare_ready(packet):
            raise RuntimeError('제어 종료 및 초기 준비 가능한 REAL 상태 확인 필요')
        self.error = ''; self._launch('initialize_home')

    def standby(self, packet):
        if self.busy() or self.mode!='보행 모드' or not walk_low_prepare_ready(packet):
            raise RuntimeError('제어 종료 후 보행 모드에서 Walk Standby를 실행하세요')
        self.error=''; self._launch('walk_standby')

    def activate_walk_low(self, packet):
        eligible = walk_low_transition_ready(packet,
                        standby_completed=self.walk_standby_completed(packet))
        if self.busy() or self.mode != '보행 모드' or not eligible:
            raise RuntimeError('WALK_LOW 전환: Walk Standby, HOME, fresh REAL 안전 상태를 다시 확인하세요')
        self.error = ''
        self._launch('activate_walk_low')

    def ready_move(self, packet):
        if self.active.process and self.active.process.is_alive():
            self.action('ready',time.monotonic_ns())
        else:
            if self.busy(): raise RuntimeError('준비 작업이 진행 중입니다')
            self.command_process=None; self.command_directory=None
            state=(packet or {}).get('robot',{})
            if state.get('mode')=='WALK_LOW' and walk_low_ready(packet):
                self.select_mode('보행 모드')
                self.walk.start(packet,run_ready=True)
            elif state.get('mode')=='LOW' and hold_ready(packet):
                self.select_mode('호이스트')
                self.hoist.start(packet,trial='ready_tow3')
            else:
                raise RuntimeError('READY: 유효한 LOW/WALK_LOW telemetry가 필요합니다')

    def test(self, packet, trial):
        if self.busy() or self.mode != '호이스트' or trial not in ('hold','shoulder'):
            raise RuntimeError('시험은 종료된 호이스트 LOW 세션에서만 가능합니다')
        self.command_process=None; self.command_directory=None
        self.hoist.start(packet,trial=trial)

    def goto_home(self):
        if not self.active.process or not self.active.process.is_alive():
            raise RuntimeError('GoTOHome: 먼저 LowCmd/TOW3 연결로 제어 세션을 연결하세요')
        self.action('goto_home',time.monotonic_ns())

    def post_grasp_pose(self):
        if not self.active.process or not self.active.process.is_alive():
            raise RuntimeError('post grasp pose: 먼저 LowCmd/TOW3 연결로 제어 세션을 연결하세요')
        status=self.snapshot().get('status','')
        if self.pending is not None or not (status=='WAIT_TOW3_ENABLE' or status.startswith('TOW3_')):
            raise RuntimeError('post grasp pose: 준비 동작 완료 후 다시 실행하세요')
        self.action('post_grasp_pose',time.monotonic_ns())

    def pre_grasp_pose(self):
        if not self.active.process or not self.active.process.is_alive():
            raise RuntimeError('pre grasp pose: 먼저 LowCmd/TOW3 연결로 제어 세션을 연결하세요')
        status=self.snapshot().get('status','')
        if self.pending is not None or not (status=='WAIT_TOW3_ENABLE' or status.startswith('TOW3_')):
            raise RuntimeError('pre grasp pose: 준비 동작 완료 후 다시 실행하세요')
        self.action('pre_grasp_pose',time.monotonic_ns())

    def start_mode(self, packet):
        if self.busy(): raise RuntimeError('이미 준비/제어 중입니다')
        self.error = ''; self.command_process = None; self.command_directory = None
        state = (packet or {}).get('robot', {})
        if self.mode == '호이스트':
            if state.get('mode') == 'LOW':
                self.hoist.start(packet, trial='resume')
            else:
                if state.get('need_to_go_home') is not False or state.get('home_progress') != 1:
                    raise RuntimeError('먼저 초기 준비에서 HOME을 완료하세요')
                self.hoist.start(packet, prepare='current', trial='resume')
        else:
            if not walk_low_ready(packet):
                raise RuntimeError('WALK_LOW 전환을 먼저 완료한 뒤 TOW3를 연결하세요')
            self.walk.start(packet)

    def joint_hold(self):
        if self.pending: return
        # Serialize with local publisher teardown; never create competing writers.
        self.hoist.stop(); self.walk.stop()
        self.error = ''; self.pending = time.monotonic()

    def stop_lowcmd(self):
        if self.pending is not None or (self.command_process and self.command_process.is_alive()):
            raise RuntimeError('준비/모드 전환 완료 후 LowCmd 송신을 정지하세요')
        # Existing worker cleanup releases its writer without HOME, Hold or Torque commands.
        self.stop()

    def resume_lowcmd(self, packet):
        if self.busy() or not lowcmd_resume_ready(packet):
            raise RuntimeError('송신 재개: 기존 세션 종료, fresh LOW/WALK_LOW 및 다른 LowCmd 송신 정지 필요')
        self.select_mode('보행 모드' if packet['robot']['mode'] == 'WALK_LOW' else '호이스트')
        self.start_mode(packet)

    def heartbeat(self):
        self.hoist.heartbeat(); self.walk.heartbeat()
        if self.pending is not None:
            if any(p and p.is_alive() for p in (self.command_process,self.hoist.process,self.walk.process)):
                if time.monotonic()-self.pending > 10:
                    self.pending = None; self.error = '송신 종료 확인 실패: Joint Hold 미전송. 물리 E-stop은 별도입니다.'
                return
            self.pending = None; self._launch('joint_hold')

    def snapshot(self):
        if self.error: return dict(status='FAULT', error=self.error)
        if self.pending is not None: return dict(status='WAIT_SENDER_EXIT_FOR_JOINT_HOLD')
        if self.command_directory:
            packet=read_packet(self.command_directory/'status.json')
            if self.command_process and not self.command_process.is_alive() and (
                    not packet or packet['status'] not in ('HOME_READY','WALK_STANDBY_READY','WALK_LOW_READY','JOINT_HOLD_REQUESTED','FAULT')):
                return dict(status='FAULT',error=f'command worker exited {self.command_process.exitcode}; completion unconfirmed')
            return packet or dict(status='CONNECTING')
        return self.active.snapshot()

    def tow3_input(self, q, received_ns, axes=None):
        self.active.tow3_input(q,received_ns,axes,
            shoulder_interpolation_enabled=self.shoulder_interpolation_enabled)

    def action(self, action, stamp): self.active.action(action,stamp)
    def tow3_control(self, enabled):
        # Right C toggles all input targets; left A remains TOW3 IMU reset.
        if enabled:
            self.active.tow3_control(True)
            self.action('tow3_reconnect',time.monotonic_ns())
        else:
            self.active.tow3_control(False)
    def connect_tow(self, packet):
        if self.busy():
            if self.active.snapshot()['status']!='WAIT_TOW3_ENABLE' and not self.active.snapshot()['status'].startswith('TOW3_'):
                raise RuntimeError('제어 연결 준비 중입니다')
            self.arm_hold()
            return
        state=(packet or {}).get('robot',{})
        if state.get('mode')=='WALK_LOW' and walk_low_ready(packet):
            self.select_mode('보행 모드')
        elif state.get('mode')=='LOW' and hold_ready(packet):
            self.select_mode('호이스트')
        else:
            raise RuntimeError('LOW/WALK_LOW 상태와 유효한 telemetry가 필요합니다')
        self.start_mode(packet)

    def reconnect(self):
        self.tow3_control(True)
    def arm_hold(self): self.action('arm_hold_on',time.monotonic_ns())
    def stop(self):
        self._standby_invalidated = True
        self._standby_invalidated_reason = '제어 종료 요청'
        self.pending = None
        self.hoist.stop(); self.walk.stop()
    def close(self):
        self.stop(); self.hoist.close(); self.walk.close()
        if self.command_process: self.command_process.join(timeout=5)
