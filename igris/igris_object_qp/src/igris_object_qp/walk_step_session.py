"""Spawn-isolated step sender, independent of the arm overlay and GUI drawing."""
from dataclasses import asdict
import json
import math
import multiprocessing as mp
from pathlib import Path
import threading
import time
import uuid

from .simulator_ipc import read_packet, write_packet

PERIOD_S = .05
ZERO_FLUSH_S = 1.
HEARTBEAT_S = .75


def log_value(value):
    """Missing/nonfinite diagnostic torque must not crash valid FK logging."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key:log_value(item) for key,item in value.items()}
    if isinstance(value, (list,tuple)):
        return [log_value(item) for item in value]
    return value


def _fresh_age(value, maximum):
    return (type(value) in (int, float) and math.isfinite(value)
            and 0 <= value <= maximum)


def walking_readiness(packet):
    """Classify monitor telemetry without treating stale flags as revocations."""
    robot = packet.get('robot') if isinstance(packet, dict) else None
    robot = robot if isinstance(robot, dict) else {}
    ages = robot.get('ages_s') if isinstance(robot.get('ages_s'), dict) else {}
    result = dict(allowed=False, transient=True, reason='monitor packet unavailable',
                  monitor_kind=None if not isinstance(packet, dict) else packet.get('kind'),
                  ipc_age_s=None if not isinstance(packet, dict) else packet.get('ipc_age_s'),
                  robotstate_age_s=ages.get('robotstate'), status_age_s=ages.get('status'),
                  mode=robot.get('mode'), real=robot.get('real'),
                  torque_on=robot.get('torque_on'), estop=robot.get('estop'))
    if not isinstance(packet, dict) or packet.get('kind') != 'READ_ONLY':
        return result
    if not _fresh_age(result['ipc_age_s'], .5):
        result['reason'] = 'monitor IPC missing/stale/future'
        return result
    mode_fresh = _fresh_age(result['robotstate_age_s'], 2.)
    status_fresh = _fresh_age(result['status_age_s'], 2.)
    # A fresh source may revoke even when another source is missing. Never
    # turn an observed E-stop/Torque OFF into recoverable telemetry loss.
    if status_fresh and result['estop'] is True:
        result.update(transient=False, reason='fresh E-stop active')
        return result
    if status_fresh and result['torque_on'] is False:
        result.update(transient=False, reason='fresh Torque OFF')
        return result
    if mode_fresh and result['mode'] is not None and result['mode'] != 'WALK_LOW':
        result.update(transient=False, reason=f"fresh mode revoked: {result['mode']}")
        return result
    # Core's aggregate real flag combines DDS environment and web source.
    # The child also independently checks the raw DDS environment.
    if mode_fresh and status_fresh and result['real'] is False:
        result.update(transient=False, reason='fresh environment is not REAL')
        return result
    if not mode_fresh:
        result['reason'] = 'monitor RobotState missing/stale/future'
        return result
    if not status_fresh:
        result['reason'] = 'monitor status missing/stale/future'
        return result
    if (result['mode'] is None or any(type(result[key]) is not bool
                                    for key in ('real', 'torque_on', 'estop'))):
        result['reason'] = 'monitor safety flags incomplete'
        return result
    result.update(allowed=True, transient=False, reason='allowed')
    return result


def walking_permission(packet):
    """Compatibility boolean for the panel; details live in walking_readiness."""
    return walking_readiness(packet)['allowed']


def heartbeat_readiness(packet, now):
    if not isinstance(packet, dict):
        return dict(allowed=False, transient=True, reason='heartbeat missing',
                    heartbeat_age_s=None)
    stamp = packet.get('captured_at', packet.get('at'))
    age = now-stamp if type(stamp) in (int, float) and math.isfinite(stamp) else None
    if age is None or not 0 <= age <= HEARTBEAT_S:
        return dict(allowed=False, transient=True,
                    reason='heartbeat stale/future/invalid', heartbeat_age_s=age)
    decision = packet.get('readiness')
    if isinstance(decision, dict):
        def advanced(key):
            value = decision.get(key)
            return value + age if _fresh_age(value, math.inf) else None
        # Heartbeat freshness cannot renew its enclosed telemetry snapshot.
        # Re-evaluate source ages at consumption time using the same policy.
        current = walking_readiness(dict(
            kind=decision.get('monitor_kind'), ipc_age_s=advanced('ipc_age_s'),
            robot=dict(mode=decision.get('mode'), real=decision.get('real'),
                       torque_on=decision.get('torque_on'), estop=decision.get('estop'),
                       ages_s=dict(robotstate=advanced('robotstate_age_s'),
                                   status=advanced('status_age_s')))))
        return {**current, 'heartbeat_age_s':age}
    if packet.get('permitted') is True:
        return dict(allowed=True, transient=False, reason='legacy heartbeat allowed',
                    heartbeat_age_s=age)
    return dict(allowed=False, transient=True,
                reason='legacy heartbeat unavailable', heartbeat_age_s=age)


def heartbeat_permission(packet, now):
    return heartbeat_readiness(packet, now)['allowed']


def raw_mode_readiness(mode, now):
    age = (now-mode.get('at') if isinstance(mode, dict)
           and type(mode.get('at')) in (int, float) and math.isfinite(mode.get('at')) else None)
    result = dict(allowed=False, transient=True, reason='raw RobotState unavailable',
                  raw_mode_age_s=age,
                  raw_walk_low=None if not isinstance(mode, dict) else mode.get('walk_low'),
                  raw_real=None if not isinstance(mode, dict) else mode.get('real'))
    if age is None or not 0 <= age <= 2.:
        result['reason'] = 'raw RobotState stale/future/invalid'
    elif result['raw_walk_low'] is not True:
        result.update(transient=False, reason='fresh raw mode revoked')
    elif result['raw_real'] is not True:
        result.update(transient=False, reason='fresh raw environment is not REAL')
    else:
        result.update(allowed=True, transient=False, reason='allowed')
    return result


def run_step_loop(directory, controller, fk, transport, *, clock=time.monotonic,
                  sleep=time.sleep, startup_timeout_s=5.):
    """CPU-testable loop. The caller owns transport lifetime and final cleanup."""
    directory = Path(directory)
    started = clock()
    last_sample_at = None
    sample = None
    flush_until = None
    last_request = None
    next_tick = started
    with (directory/'steps.jsonl').open('x', buffering=1) as log:
        def record(event, **fields):
            log.write(json.dumps(log_value(dict(at=clock(), event=event, **fields)),
                                 allow_nan=False) + '\n')
        record('config', config=asdict(controller.config))
        controller.enable(started)
        record('enabled', reason='enabled zero; awaiting fresh stable input')
        while True:
            tick_at = clock()
            if tick_at < next_tick:
                sleep(next_tick-tick_at)
                tick_at = clock()
            # Never send catch-up bursts after a scheduler stall.
            next_tick = tick_at + PERIOD_S
            low, mode = transport.read(clock())
            heartbeat = read_packet(directory/'heartbeat.json')
            stop = read_packet(directory/'stop.json')
            # Compare only after reads: a concurrently replaced packet is not
            # falsely classified as future-dated against a pre-read clock.
            decision_at = clock()
            heartbeat_decision = heartbeat_readiness(heartbeat, decision_at)
            raw_decision = raw_mode_readiness(mode, decision_at)
            low_age = (decision_at-low.get('at') if isinstance(low, dict)
                       and type(low.get('at')) in (int, float)
                       and math.isfinite(low.get('at')) else None)
            low_fresh = low_age is not None and 0 <= low_age <= controller.config.max_sample_age_s
            sample_error = ''
            if low is not None and low['at'] != last_sample_at:
                last_sample_at = low['at']
                try:
                    sample = fk.sample(low['joint_q'], low['imu_wxyz'], low['at'])
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    sample = None
                    sample_error = f'FK invalid: {exc}'

            terminal_reason = None
            for decision in (heartbeat_decision, raw_decision):
                if not decision.get('allowed') and not decision.get('transient', True):
                    terminal_reason = decision.get('reason') or 'explicit permission revoked'
                    break
            transient_reasons = []
            if not heartbeat_decision.get('allowed'):
                transient_reasons.append(heartbeat_decision.get('reason', 'heartbeat unavailable'))
            if not raw_decision.get('allowed'):
                transient_reasons.append(raw_decision.get('reason', 'raw RobotState unavailable'))
            if not low_fresh:
                transient_reasons.append('LowState missing/stale/future')
            input_available = (terminal_reason is None and not sample_error
                               and heartbeat_decision.get('allowed')
                               and raw_decision.get('allowed') and low_fresh and sample is not None)
            unavailable_reason = '; '.join(transient_reasons) or 'input unavailable'

            if stop and flush_until is None:
                controller.stop(str(stop.get('reason', 'user_stop')), decision_at)
                flush_until = decision_at + ZERO_FLUSH_S
                record('stop', reason=stop.get('reason'))
            elif sample_error and flush_until is None:
                controller.fault(sample_error, decision_at)
                flush_until = decision_at + ZERO_FLUSH_S
            elif terminal_reason and flush_until is None:
                controller.stop(terminal_reason, decision_at)
                flush_until = decision_at + ZERO_FLUSH_S

            requests = sorted((directory/'requests').glob('*.json'))
            for path in requests:
                request = read_packet(path)
                request_now = clock()
                accepted = False
                if (request and flush_until is None and input_available
                        and type(request.get('at')) in (float, int)
                        and 0 <= request_now-request['at'] <= HEARTBEAT_S):
                    accepted = controller.request(request.get('direction'), request_now)
                last_request = dict(request=request, accepted=accepted,
                                    reason=None if accepted else
                                    (unavailable_reason if not input_available else 'controller not ready'))
                record('request', **last_request)
                # Keep original click evidence, but never process it twice.
                path.rename(directory/'processed'/path.name)

            now = clock()
            if flush_until is None:
                command = controller.update(sample if input_available else None, now,
                    input_available=bool(input_available), unavailable_reason=unavailable_reason)
                if controller.snapshot()['state'] in ('FAULT', 'DISABLED'):
                    flush_until = now + ZERO_FLUSH_S
            else:
                command = (0., 0., 0.)
            # A stale GUI lease, mode loss, cancellation or detector failure
            # withdraws velocity only. Never issue global STOP/Joint Hold.
            if flush_until is not None:
                command = (0., 0., 0.)
            before_write = clock()
            transport.write(command)
            sent_at = clock()
            state = controller.snapshot()
            combined = dict(allowed=bool(input_available),
                transient=terminal_reason is None and not input_available and not sample_error,
                reason=('allowed' if input_available else sample_error or terminal_reason or unavailable_reason),
                heartbeat=heartbeat_decision, raw_mode=raw_decision,
                lowstate_age_s=low_age, invalid_fk_reason=sample_error or None)
            result = {**state, 'at':now, 'command':list(command),
                      'gate':bool(input_available), 'input_decision':combined,
                      'heartbeat_age_s':heartbeat_decision.get('heartbeat_age_s'),
                      'heartbeat_permission_reason':heartbeat_decision.get('reason'),
                      'raw_mode_age_s':raw_decision.get('raw_mode_age_s'),
                      'raw_walk_low':raw_decision.get('raw_walk_low'),
                      'raw_real':raw_decision.get('raw_real'),
                      'lowstate_age_s':low_age, 'invalid_fk_reason':sample_error or None,
                      'error':sample_error, 'log_path':str(directory/'steps.jsonl'),
                      'sent_at':sent_at, 'publish_ms':1000*(sent_at-before_write),
                      'last_request':last_request}
            record('tick', **{k:v for k,v in result.items() if k != 'at'}, lowstate=low)
            write_packet(directory/'state.json', result)
            if flush_until is not None and now >= flush_until:
                break
        record('closed')


def _step_worker(directory, profile, xml, settings):
    """Only this process touches walking DDS; no body control API is constructed."""
    from .walk_step_engine import StepConfig, StepController
    from .walk_step_fk import FootKinematics
    from .walk_step_transport import WalkDdsTransport
    from igris_core.core.config import load_config
    from igris_pyroki.assets import urdf_path
    directory = Path(directory)
    transport = None
    try:
        controller = StepController(StepConfig(**settings))
        endpoint = load_config(profile)['robot']
        with urdf_path() as path:
            fk = FootKinematics(path)
            write_packet(directory/'manifest.json', dict(
                schema='igris.walk_steps.v1', profile=profile, xml=xml,
                domain_id=endpoint.get('domain_id', 0), namespace=endpoint['namespace'],
                urdf=str(path), settings=settings,
                note='FK contact estimate; flat ground; no exact footfall guarantee'))
            transport = WalkDdsTransport(endpoint.get('domain_id', 0), endpoint['namespace'], xml)
            run_step_loop(directory, controller, fk, transport)
    except BaseException as exc:
        error = f'{type(exc).__name__}: {exc}'
        # Best effort zero burst even for malformed FK/log/IPC or writer errors.
        # DDS failure cannot guarantee that zeros are delivered.
        if transport is not None:
            deadline = time.monotonic() + ZERO_FLUSH_S
            while time.monotonic() < deadline:
                try: transport.write((0., 0., 0.))
                except Exception: break
                time.sleep(PERIOD_S)
        write_packet(directory/'state.json', dict(at=time.monotonic(), state='FAULT',
            enabled=False, command=[0.,0.,0.], reason=error, pending=0, error=error))
    finally:
        if transport is not None:
            transport.close()


class WalkStepSession:
    """Idle construction is command-free. enable() requires an explicit GUI click."""
    def __init__(self, profile, xml, log_dir):
        self.profile = str(Path(profile).resolve())
        self.xml = str(Path(xml).resolve())
        self.log_dir = Path(log_dir)
        self.directory = None
        self.process = None
        self._lock = threading.RLock()
        self._sequence = 0

    def alive(self):
        return self.process is not None and self.process.is_alive()

    def enable(self, packet, settings):
        with self._lock:
            if self.alive():
                raise RuntimeError('보행 송신이 이미 실행 중입니다')
            if not walking_permission(packet):
                raise RuntimeError('fresh WALK_LOW · Torque ON · E-stop 해제 상태가 필요합니다')
            from .walk_step_engine import StepConfig
            config = StepConfig(**settings)
            self.directory = self.log_dir/f'walk_steps_{time.strftime("%Y%m%d_%H%M%S")}_{uuid.uuid4().hex[:8]}'
            self.directory.mkdir(parents=True)
            (self.directory/'requests').mkdir()
            (self.directory/'processed').mkdir()
            self.heartbeat(packet)
            self.process = mp.get_context('spawn').Process(target=_step_worker,
                args=(str(self.directory),self.profile,self.xml,asdict(config)),daemon=True)
            self.process.start()

    def heartbeat(self, packet):
        with self._lock:
            if self.directory is not None:
                captured_at = time.monotonic()
                decision = walking_readiness(packet)
                write_packet(self.directory/'heartbeat.json', dict(
                    at=captured_at, captured_at=captured_at,
                    permitted=decision['allowed'], readiness=decision))

    def request(self, direction):
        with self._lock:
            if not self.alive():
                raise RuntimeError('먼저 보행 버튼 입력을 켜세요')
            self._sequence += 1
            write_packet(self.directory/'requests'/f'{self._sequence:08d}.json',
                         dict(at=time.monotonic(), direction=direction, id=self._sequence))

    def stop(self, reason='user_zero'):
        with self._lock:
            if self.directory is not None and self.alive():
                write_packet(self.directory/'stop.json', dict(reason=reason, at=time.monotonic()))

    def snapshot(self):
        with self._lock:
            if self.directory is None:
                return dict(state='DISABLED', enabled=False, reason='보행 입력 OFF')
            state = read_packet(self.directory/'state.json') or dict(
                state='CONNECTING',enabled=False,reason='DDS / FK 준비 중')
            if not self.alive():
                state = dict(state,enabled=False,worker_exited=True)
                if state.get('state') not in ('DISABLED','FAULT'):
                    state.update(state='FAULT',reason=f'walking worker exited: {self.process.exitcode}')
            return state

    def close(self):
        self.stop('gui_closed')
        if self.process is not None:
            self.process.join(timeout=ZERO_FLUSH_S+2.)
            # Do not kill a command owner before its zero flush. On a parent
            # crash the heartbeat lease expires; manufacturer timeout remains.
