"""Read-only robot telemetry in a spawned process. No motion/service commands."""
import multiprocessing as mp
import json
import time
from pathlib import Path
import shutil
import tempfile


def latest_put(path, value):
    # Atomic file replacement has no shared mutex that a crashing DDS child can strand.
    path=Path(path);pending=path.with_suffix('.pending')
    pending.write_text(json.dumps(value,default=str))
    pending.replace(path)


def age_snapshot(packet, now=None):
    if packet is None:return None
    now=time.monotonic() if now is None else now
    age=max(0.,now-packet['at'])
    result={**packet,'ipc_age_s':age}
    for key in ('robot','lowstate'):
        value=packet.get(key)
        if value is not None:
            result[key]={**value,'snapshot_ages_s':dict(value.get('ages_s',{})),'ages_s':{
                k:None if v is None else float(v)+age for k,v in value.get('ages_s',{}).items()}}
    return result


def _monitor_worker(mailbox, stop_path, profile, xml_path, mock):
    def emit(**values):latest_put(mailbox,dict(at=time.monotonic(),**values))
    def stopped():
        time.sleep(.1)
        return Path(stop_path).exists()
    robot=None;reader=None
    try:
        if mock:
            while not stopped():
                emit(kind='MOCK',robot=dict(mode='MOCK',fresh=True,real=False,
                    initialized=False,torque_on=False,estop=None,other_writer=False,
                    joint_q=[0.]*31,ages_s={'lowstate':0.,'robotstate':0.}),
                    lowstate=dict(joint_q=[0.]*31,joint_tau_est=[None]*31,
                        motor_tau_est=[None]*31,ages_s={'lowstate':0.}))
            return
        from igris_core import Robot
        from .imu_preview import LowStatePreview
        with tempfile.TemporaryDirectory(prefix='igris-monitor-',dir='/tmp') as tmp:
            xml=Path(tmp)/'dds.xml';shutil.copyfile(xml_path,xml)
            robot=Robot(config=profile,cyclonedds_xml=str(xml))
            emit(kind='CONNECTING')
            robot.__enter__()  # Subscribers/service client only; never initialize/prepare/motion.
            reader=LowStatePreview();reader.start(robot.domain_id,robot.namespace)
            while not stopped():
                emit(kind='READ_ONLY',robot=robot.status(),lowstate=reader.snapshot(),error=reader.error)
    except Exception as exc:
        emit(kind='ERROR',error=f'{type(exc).__name__}: {exc}')
    finally:
        if reader is not None:reader.close()
        # No motion lifecycle has been entered, so this cannot request hold/STOP.
        if robot is not None and getattr(robot,'_connected',False):
            robot.__exit__(None,None,None)


class OperatorMonitor:
    def __init__(self,profile,xml_path,*,mock=False):
        self.profile=str(profile);self.xml_path=str(xml_path);self.mock=mock
        self.ctx=mp.get_context('spawn');self.process=None;self.packet=None
        self.maildir=None;self.mailbox=None;self.stop_path=None;self.error='Not connected'

    def connect(self):
        if self.process is not None and self.process.is_alive():return
        self.close()
        self.packet=None;self.error='Connecting'
        self.maildir=tempfile.TemporaryDirectory(prefix='igris-monitor-ipc-',dir='/tmp')
        self.mailbox=Path(self.maildir.name)/'snapshot.json'
        self.stop_path=Path(self.maildir.name)/'stop'
        self.process=self.ctx.Process(target=_monitor_worker,
            args=(str(self.mailbox),str(self.stop_path),self.profile,self.xml_path,self.mock),daemon=True)
        self.process.start()

    def snapshot(self):
        if self.mailbox is not None:
            try:self.packet=json.loads(self.mailbox.read_text())
            except FileNotFoundError:pass
        if self.process is not None and not self.process.is_alive():
            self.error=f'Monitor exited: code {self.process.exitcode}; GUI remains active'
        elif self.packet is not None:self.error=self.packet.get('error','')
        return age_snapshot(self.packet)

    def close(self):
        if self.process is not None:
            self.stop_path.touch();self.process.join(timeout=.5)
            if self.process.is_alive():
                # The child owns telemetry readers only, never robot command authority.
                self.process.terminate();self.process.join(timeout=.5)
            self.process=None
        if self.maildir is not None:
            self.maildir.cleanup();self.maildir=None;self.mailbox=None
        self.packet=None;self.error='Disconnected'
