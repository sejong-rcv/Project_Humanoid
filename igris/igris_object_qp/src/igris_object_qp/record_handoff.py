"""Record Studio requests run inside the existing Viser/Core LowCmd owner."""
import os
import re
import secrets
import time

from .record_motion import fresh, validate_request
from .simulator_ipc import read_packet, write_packet

KIND = 'igris-record-handoff-v2'
AUTO_ENABLE_DELAY_S = .2


class RecordHandoff:
    def __init__(self, session, *, clock=time.monotonic):
        self.session, self.clock = session, clock
        self.directory = session.root/'record_handoff'/str(os.getpid())
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.directory.chmod(0o700)
        self.token = secrets.token_hex(32)
        self.lease = None
        self.phase = 'idle'
        self.reply = self.request = self.worker_directory = None
        self.motion = None
        self.seen = set()
        self.deadline = 0.
        self.publish()

    @property
    def busy(self):
        return self.lease is not None

    def publish(self):
        state = self.session.snapshot().get('status', '')
        process = self.session.active.process
        active = bool(process and process.is_alive())
        write_packet(self.directory/'status.json', dict(
            kind=KIND, pid=os.getpid(), token=self.token, at=self.clock(),
            auto_resume=True, persistent_motion=True,
            phase=self.phase, lease=self.lease, reply=self.reply, active=active, motion=self.motion,
            eligible=active and self.phase != 'closed' and self.session.pending is None and
                (state == 'WAIT_TOW3_ENABLE' or state.startswith('TOW3_')),
            session_status=state, mode=self.session.mode))

    def acknowledge(self, ok, error=''):
        self.reply = dict(id=self.request['id'], lease=self.request['lease'],
                          ok=ok, error=error, phase=self.phase)

    def cancel(self, reason, *, release_sender=False):
        if self.busy:
            if release_sender:
                self.session.stop_lowcmd()
            elif self.session.active.directory == self.worker_directory:
                write_packet(self.worker_directory/'record_motion_cancel.json', dict(
                    id=self.request['id'], lease=self.lease, reason=reason, at=self.clock()))
                write_packet(self.worker_directory/'tow3_control.json', dict(enabled=False))
            self.phase = 'error'
            self.acknowledge(False, reason)
            self.lease = None

    def poll(self, telemetry, *, tow_fresh=False):
        command = read_packet(self.directory/'command.json')
        if isinstance(command, dict):
            identity = command.get('id')
            if (isinstance(identity, str) and re.fullmatch('[0-9a-f]{32}', identity)
                    and identity not in self.seen and command.get('token') == self.token):
                self.seen.add(identity)
                try:
                    if not fresh(command, self.clock(), 1.):
                        raise ValueError('expired handoff command')
                    lease = command.get('lease')
                    if not isinstance(lease, str) or not re.fullmatch('[0-9a-f]{32}', lease):
                        raise ValueError('invalid handoff lease')
                    if command.get('action') == 'motion':
                        state = self.session.snapshot().get('status', '')
                        process = self.session.active.process
                        if self.busy or self.session.pending is not None or not process or not process.is_alive() or not (
                                state == 'WAIT_TOW3_ENABLE' or state.startswith('TOW3_')):
                            raise RuntimeError('먼저 Viser에서 LowCmd/TOW3를 한 번 연결하세요')
                        validate_request(command.get('motion'))
                        automatic = command['motion']['action'] in ('pre_pick', 'post_grasp_place')
                        if command.get('auto_resume') is not automatic:
                            raise ValueError('invalid automatic TOW resume rule')
                        heartbeat = read_packet(self.directory/'lease.json')
                        if not fresh(heartbeat, self.clock(), 2.) or heartbeat.get('lease') != lease:
                            raise ValueError('Record Studio heartbeat missing')
                        self.request, self.lease = command, lease
                        self.worker_directory = self.session.active.directory
                        self.phase, self.deadline = 'moving', self.clock()+65.
                        self.motion = None
                        self.session.tow3_control(False)
                        write_packet(self.worker_directory/'record_motion_request.json',
                                     dict(command, lease_directory=str(self.directory)))
                    elif command.get('action') == 'abort' and (lease == self.lease or (
                            self.phase in ('enabled', 'wait_c') and self.request and lease == self.request['lease'])):
                        self.request, self.lease = command, lease
                        self.cancel('Record Studio cancelled; automatic TOW resume cancelled', release_sender=True)
                    else:
                        raise ValueError('handoff action does not own this motion')
                except (ValueError, RuntimeError, OSError) as exc:
                    if self.busy and self.request is command:
                        self.cancel(str(exc))
                    else:
                        self.reply = dict(id=identity, lease=command.get('lease'),
                                          ok=False, error=str(exc), phase=self.phase)
        try:
            if self.busy:
                heartbeat = read_packet(self.directory/'lease.json')
                snapshot = self.session.snapshot()
                state = snapshot.get('status', '')
                result = read_packet(self.worker_directory/'record_motion_status.json')
                matching = (isinstance(result, dict) and result.get('id') == self.request['id']
                            and result.get('lease') == self.lease)
                if matching:
                    self.motion = result
                if not fresh(heartbeat, self.clock(), 2.) or heartbeat.get('lease') != self.lease:
                    self.cancel('Record Studio heartbeat lost; automatic TOW resume cancelled')
                elif self.clock() > self.deadline:
                    self.cancel('Viser recording motion timed out')
                elif (self.session.active.directory != self.worker_directory
                      or not self.session.active.process.is_alive()
                      or state in ('FAULT', 'CANCELLED', 'ENDED', 'OVERLAY_STOPPED_NO_MODE_COMMAND')):
                    reason = (self.motion or {}).get('error') or snapshot.get('error') or state
                    self.cancel('Viser recording motion worker stopped: '+reason)
                else:
                    if matching:
                        if result.get('phase') == 'error':
                            self.cancel(result.get('error', 'recording motion failed'))
                        elif result.get('phase') == 'completed' and state == 'WAIT_TOW3_ENABLE':
                            if self.phase != 'waiting_tow':
                                self.phase, self.deadline = 'waiting_tow', self.clock()+30.
                            automatic = self.request['auto_resume']
                            if not automatic or (tow_fresh and self.clock() >= result['completed_at']+AUTO_ENABLE_DELAY_S):
                                if automatic:
                                    self.session.tow3_control(True)
                                self.phase = 'enabled' if automatic else 'wait_c'
                                self.acknowledge(True)
                                self.lease = None
        except (ValueError, RuntimeError, OSError) as exc:
            self.cancel(str(exc))
        self.publish()

    def close(self):
        self.cancel('Viser closed during recording motion', release_sender=True)
        self.phase = 'closed'
        self.publish()
