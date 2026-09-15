"""Read the native subscriber pipe independently of WebSocket/UI scheduling."""
from __future__ import annotations
import json
import os
from pathlib import Path
import subprocess
import threading
import time


class Tow3MasterArmSource:
    def __init__(self, callback, *, binary: Path, xml: Path, log_path: Path,
                 domain=0, namespace='igris_c_IG18'):
        self.callback=callback
        self.binary=Path(binary);self.xml=Path(xml);self.log_path=Path(log_path)
        self.domain=domain;self.namespace=namespace
        self.process=None;self.thread=None;self.log=None
        self._lock=threading.Lock()
        self._state=dict(received=0, parse_errors=0, callback_errors=0,
                         last_error=None, last_receive_monotonic_ns=None,
                         native_queue_dropped_total=0, state=None)

    def connect(self):
        if self.process is not None:
            raise RuntimeError('Source already started')
        if not self.binary.is_file() or not self.xml.is_file():
            raise FileNotFoundError('Build native TOW3 feed and supply its DDS XML first')
        env=os.environ.copy();env['CYCLONEDDS_URI']=self.xml.resolve().as_uri()
        self.log_path.parent.mkdir(parents=True,exist_ok=True)
        self.log=self.log_path.open('ab')
        try:
            self.process=subprocess.Popen([str(self.binary),str(self.domain),self.namespace],
                env=env,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=self.log,
                text=True,bufsize=1)
        except BaseException:
            self.log.close();self.log=None
            raise
        self.thread=threading.Thread(target=self._read,name='tow3-dds-pipe',daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.process.stdout:
            try:
                sample=json.loads(line)
                if sample.get('stream')!='tow3_masterarmstate':
                    raise ValueError('Unexpected stream on native pipe')
                with self._lock:
                    self._state['received']+=1
                    self._state['last_receive_monotonic_ns']=sample['host_receive_monotonic_ns']
                    self._state['native_queue_dropped_total']=sample['native_queue_dropped_total']
                    self._state['state']=sample['data']['state']
            except (ValueError,KeyError,TypeError,AttributeError) as exc:
                with self._lock:
                    self._state['parse_errors']+=1;self._state['last_error']=str(exc)
                continue
            try:
                self.callback(sample)
            except Exception as exc:
                with self._lock:
                    self._state['callback_errors']+=1;self._state['last_error']=repr(exc)
        self.process.stdout.close()

    def snapshot(self):
        with self._lock: state=dict(self._state)
        state['pid']=self.process.pid if self.process else None
        state['exit_code']=self.process.poll() if self.process else None
        age=(time.monotonic_ns()-state['last_receive_monotonic_ns'])/1e9 if state['last_receive_monotonic_ns'] is not None else None
        state.update(age_s=age, fresh=age is not None and age<.5,
                     topic=f'{self.namespace}/rt/masterarmstate',domain=self.domain)
        return state

    def close(self):
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=2)
        if self.thread:self.thread.join(timeout=5)
        if self.thread and self.thread.is_alive():raise RuntimeError('DDS pipe reader did not stop')
        if self.log:self.log.close();self.log=None
