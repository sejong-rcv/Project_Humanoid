"""User-selected DDS telemetry recording; never obtains motion authority."""
import multiprocessing as mp
from pathlib import Path
from queue import SimpleQueue
import time
import uuid

from .simulator_ipc import read_packet, write_packet
from .upper_body_recording import recording_options, recording_health


def _record_worker(directory, profile, xml):
    from igris_core import Robot
    directory=Path(directory);robot=None
    def report(state, error=''):
        write_packet(directory/'status.json',dict(status=state,error=error,
            at=time.monotonic(),recording=recording_health(robot)))
    try:
        report('CONNECTING')
        # Subscribers/client only. No initialize, attach_low, motion, or publish.
        with Robot(config=profile,cyclonedds_xml=xml,**recording_options(directory)) as robot:
            while not (directory/'stop').exists():
                heartbeat=read_packet(directory/'heartbeat.json')
                if not heartbeat or time.monotonic()-heartbeat['at']>3.:
                    break
                state=robot.status()
                age=state.get('ages_s',{}).get('lowstate')
                report('RECORDING' if age is not None and 0<=age<.5 else 'WAITING_LOWSTATE')
                time.sleep(.2)
        report('SAVED')
    except Exception as exc:
        report('ERROR',f'{type(exc).__name__}: {exc}')


class TelemetryRecording:
    def __init__(self, profile, xml, root):
        self.profile=str(Path(profile).resolve());self.xml=str(Path(xml).resolve())
        self.root=Path(root);self.process=None;self.directory=None;self.stopping=False

    def busy(self):
        return self.process is not None and self.process.is_alive()

    def start(self):
        if self.busy():raise RuntimeError('녹화가 이미 진행 중입니다')
        if self.process is not None:self.process.join(timeout=0)
        self.directory=self.root/('telemetry_'+uuid.uuid4().hex)
        self.directory.mkdir(parents=True)
        write_packet(self.directory/'heartbeat.json',dict(at=time.monotonic()))
        self.stopping=False
        self.process=mp.get_context('spawn').Process(target=_record_worker,
            args=(str(self.directory),self.profile,self.xml),daemon=True)
        self.process.start()

    def stop(self):
        if self.busy():
            self.stopping=True
            (self.directory/'stop').touch()

    def snapshot(self):
        if self.busy() and not self.stopping:
            write_packet(self.directory/'heartbeat.json',dict(at=time.monotonic()))
        packet=read_packet(self.directory/'status.json') if self.directory else None
        if self.process and not self.busy() and (not packet or packet['status'] not in ('SAVED','ERROR')):
            return dict(status='ERROR',error=f'Recorder exited {self.process.exitcode}; recording may be incomplete')
        if self.stopping and self.busy():return dict(status='SAVING',error='')
        return packet or dict(status='CONNECTING' if self.busy() else 'IDLE',error='')

    def close(self):
        self.stop()
        if self.process is not None:
            self.process.join(timeout=2.)
            if self.process.is_alive():
                # Only this read-only recorder is terminated, never a controller.
                self.process.terminate();self.process.join(timeout=.5)
                write_packet(self.directory/'status.json',dict(status='ERROR',
                    error='Recorder shutdown timed out; file may be incomplete'))


class TelemetryRecordingPanel:
    def __init__(self,server,profile,xml,root,*,mock=False):
        self.session=TelemetryRecording(profile,xml,root)
        self.requests=SimpleQueue();self.mock=mock;self.last=0.;self.error=''
        with server.gui.add_folder('상지 telemetry 녹화',expand_by_default=True):
            self.start_button=server.gui.add_button('녹화 시작 — 상태/명령',disabled=mock)
            self.stop_button=server.gui.add_button('녹화 중지 / 저장',disabled=True)
            self.status=server.gui.add_text('녹화 상태','IDLE',disabled=True)
            self.path=server.gui.add_text('저장 경로','--',disabled=True)
            server.gui.add_markdown('읽기 전용 녹화입니다. 시작/중지는 로봇 제어·Torque를 변경하지 않습니다. '
                'pos / vel / τ / °C / err · pos* / vel* / τ* / kp / kd')
        self.start_button.on_click(lambda _:self.requests.put('start'))
        self.stop_button.on_click(lambda _:self.requests.put('stop'))

    def update(self,now):
        while not self.requests.empty():
            request=self.requests.get()
            try:
                if request=='start':
                    if self.mock:raise RuntimeError('MOCK GUI에서는 실기 녹화를 시작하지 않습니다')
                    self.session.start()
                else:self.session.stop()
                self.error=''
            except Exception as exc:self.error=str(exc)
        if now-self.last<.2:return
        self.last=now
        try:packet=self.session.snapshot()
        except Exception as exc:packet=dict(status='ERROR',error=str(exc))
        health=packet.get('recording') or {}
        self.start_button.disabled=self.mock or self.session.busy()
        self.stop_button.disabled=not self.session.busy() or self.session.stopping
        faults=sum(health.get(k,0) for k in ('dropped_queue_full','capture_errors',
            'serialization_errors','write_errors','flush_errors'))
        self.status.value=(f"{packet['status']} | records={health.get('written',0)} "
            f"loss/errors={faults} | {self.error or packet.get('error','') or health.get('last_error','') or ''}")
        if self.session.directory:self.path.value=str(self.session.directory/'robot_telemetry.jsonl')

    def close(self):
        try:self.session.close()
        except Exception as exc:self.error=str(exc)  # Do not strand controller cleanup.
