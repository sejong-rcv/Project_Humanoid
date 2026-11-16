"""Read-only LowState subscriber for a visualization, no backend or writer."""
from collections import deque
import threading
import time


class LowStatePreview:
    def __init__(self):
        self._lock=threading.Lock()
        self._stop=threading.Event()
        self._thread=None
        self._value=None
        self._received_at=0.
        self.received=0
        self.error=""
        self._receive_times=deque()
        self._first_received_at=None
        self._rate_window_s=1.

    def _trim_receive_times(self, now):
        # Called under _lock. Count actual callbacks in (now - 1 s, now],
        # not GUI refreshes or the inverse of the latest sample's age.
        while self._receive_times and self._receive_times[0]<=now-self._rate_window_s:
            self._receive_times.popleft()

    def put(self, message):
        value={"imu_quaternion":list(message.imu_state.quaternion),
               "joint_q":[float(j.q) for j in message.joint_state],
               "joint_tau_est":[getattr(j,'tau_est',None) for j in message.joint_state],
               "motor_tau_est":[getattr(m,'tau_est',None) for m in getattr(message,'motor_state',[])],
               "motor_temperature_c":[getattr(m,'temperature',getattr(m,'temp',None))
                                      for m in getattr(message,'motor_state',[])]}
        with self._lock:
            self._value=value
            self._received_at=time.monotonic()
            self.received+=1
            if self._first_received_at is None:
                self._first_received_at=self._received_at
            self._receive_times.append(self._received_at)
            self._trim_receive_times(self._received_at)

    def snapshot(self):
        with self._lock:
            if self._value is None:
                return None
            now=time.monotonic()
            self._trim_receive_times(now)
            count=len(self._receive_times)
            ready=now-self._first_received_at>=self._rate_window_s
            return {**self._value,"ages_s":{"lowstate":now-self._received_at},
                    "receive_stats":dict(received_count=self.received,
                        window_s=self._rate_window_s,window_count=count,
                        hz=count/self._rate_window_s if ready else None)}

    def start(self, domain, namespace):
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from cyclonedds.qos import Qos, Policy
        from cyclonedds.util import duration
        from igris_core.transport.cyclone.types import LowState
        self._participant=DomainParticipant(domain)
        self._topic=Topic(self._participant,f"{namespace}/rt/lowstate",LowState)
        self._reader=DataReader(self._participant,self._topic,qos=Qos(
            Policy.Reliability.BestEffort,Policy.Durability.Volatile,Policy.History.KeepLast(1)))
        def receive():
            try:
                while not self._stop.is_set():
                    for message in self._reader.take_iter(timeout=duration(milliseconds=100)):
                        if self._stop.is_set():
                            return
                        self.put(message)
            except Exception as exc:
                self.error=f"{type(exc).__name__}: {exc}"
        self._thread=threading.Thread(target=receive,daemon=True,name="preview-lowstate-read-only")
        self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.)
            if self._thread.is_alive():
                return  # retain DDS entities while the reader thread still owns them
        self._reader=None
        self._topic=None
        self._participant=None
