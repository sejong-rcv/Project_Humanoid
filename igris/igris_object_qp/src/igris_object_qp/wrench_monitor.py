"""Read-only LowState -> isolated CPU estimator -> latest-only shared packet.

No Robot/backend/client/DataWriter or control authority. The DDS reader belongs
only to the child. Packet age is a visualization validity rule, not robot safety.
"""
import os
import multiprocessing as mp
import threading
import time
from pathlib import Path


class LowStateSource:
    def __init__(self, xml, domain, namespace):
        # Must be set before Cyclone's first participant in this spawned child.
        # Cyclone does not decode percent-escaped file URI paths on this build.
        # Inline XML also supports checkout paths containing spaces.
        os.environ['CYCLONEDDS_URI'] = Path(xml).resolve().read_text()
        from cyclonedds.domain import DomainParticipant
        from cyclonedds.sub import DataReader
        from cyclonedds.topic import Topic
        from cyclonedds.qos import Qos, Policy
        from igris_core.transport.cyclone.types import LowState
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.latest = None
        self.received = 0
        self.error = ''
        self.participant = DomainParticipant(domain)
        self.topic = Topic(self.participant, f'{namespace}/rt/lowstate', LowState)
        self.reader = DataReader(self.participant, self.topic, qos=Qos(
            Policy.Reliability.BestEffort, Policy.Durability.Volatile,
            Policy.History.KeepLast(1)))
        self.thread = threading.Thread(target=self._receive, daemon=True)
        self.thread.start()

    def _receive(self):
        from cyclonedds.util import duration
        try:
            while not self.stop.is_set():
                for message in self.reader.take_iter(timeout=duration(milliseconds=50)):
                    if self.stop.is_set():
                        return
                    received_at = time.monotonic()
                    self.received += 1
                    item = dict(sample_id=self.received, source_sequence=getattr(message.header, 'seq', None),
                                sample_at=received_at,
                                q=[float(j.q) for j in message.joint_state],
                                tau=[float(j.tau_est) for j in message.joint_state])
                    with self.lock:
                        self.latest = item
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'

    def snapshot(self):
        if not self.lock.acquire(blocking=False):
            return None
        try:
            return self.latest
        finally:
            self.lock.release()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=.3)
        # Do not tear down DDS entities beneath a running callback. The isolated
        # child exits; no controller participant shares its lifetime.


class ReplaySource:
    """Recorded LowState at 1x wall time, newest sample only, no DDS imported."""
    def __init__(self, path):
        import numpy as np
        data = np.load(path)
        self.times = data['time']
        if 'joint' in data:
            self.q = data['joint'][:, :, 0]
            self.tau = data['joint'][:, :, 2]
        else:
            self.q, self.tau = data['q_sdk_rad'], data['tau_joint_Nm']
        if (len(self.times) < 2 or self.q.shape != (len(self.times), 31)
                or self.tau.shape != self.q.shape or not np.isfinite(self.times).all()
                or not np.all(np.diff(self.times) > 0)):
            raise ValueError('recorded time / q31 / joint tau31 contract failed')
        self.times = self.times-self.times[0]
        self.start = time.monotonic()
        self.error = ''
        self.received = 0
        self.finished = False

    def snapshot(self):
        import numpy as np
        elapsed = time.monotonic()-self.start
        if elapsed > self.times[-1]:
            self.finished = True
            return None
        i = max(0, int(np.searchsorted(self.times, elapsed, side='right')-1))
        self.received = i+1
        return dict(sample_id=i+1, source_sequence=None, sample_at=self.start+float(self.times[i]),
                    recording_time_s=float(self.times[i]), q=self.q[i].tolist(), tau=self.tau[i].tolist())

    def close(self):
        pass


def _worker(packet, stop, options):
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['JAX_PLATFORMS'] = 'cpu'
    # Bound JAX's CPU pool to this read-only child; do not alter controller affinity.
    if hasattr(os, 'sched_getaffinity'):
        allowed = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, set(allowed[-2:]))
    if hasattr(os, 'nice'):
        os.nice(5)
    source = None
    count = errors = busy = overruns = 0
    def status(state, **extra):
        packet.write(dict(status=state, published_at=time.monotonic(), **extra))
    try:
        started = time.monotonic()
        status('WARMING_UP')
        from .endpoint_wrench import EndpointWrenchEstimator
        estimator = EndpointWrenchEstimator()
        estimator.estimate([0.]*31, [0.]*31)
        warmup = time.monotonic()-started
        if stop.is_set():
            return
        source = (ReplaySource(options['replay_npz']) if options.get('replay_npz') else
                  LowStateSource(options['dds_xml'], options['domain'], options['namespace']))
        period = 1./options['rate_hz']
        last_id = None
        started = time.monotonic()
        cpu_start = time.process_time()
        while not stop.is_set():
            tick = time.monotonic()
            parent = mp.parent_process()
            if parent is not None and not parent.is_alive():
                return
            if source.error:
                raise RuntimeError(source.error)
            item = source.snapshot()
            if getattr(source, 'finished', False):
                status('REPLAY_FINISHED', computed=count, invalid_samples=errors, ipc_busy=busy)
                return
            if item is None or tick-item['sample_at'] > options['stale_s']:
                status('WAITING_LOWSTATE' if item is None else 'STALE_LOWSTATE', received=source.received)
            elif item['sample_id'] != last_id:
                last_id = item['sample_id']
                begin = time.monotonic()
                try:
                    result = estimator.estimate(item['q'], item['tau'])
                    elapsed_ms = (time.monotonic()-begin)*1000
                    count += 1
                    result.update(status='LIVE' if not options.get('replay_npz') else 'PACED_REPLAY',
                        sample_id=last_id, source_sequence=item.get('source_sequence'), sample_at=item['sample_at'],
                        recording_time_s=item.get('recording_time_s'), published_at=time.monotonic(),
                        compute_ms=elapsed_ms, warmup_s=warmup, received=source.received, computed=count,
                        invalid_samples=errors, ipc_busy=busy, overruns=overruns,
                        worker_cpu_s=time.process_time()-cpu_start, worker_elapsed_s=time.monotonic()-started)
                    if not packet.write(result):
                        busy += 1
                except (ValueError, FloatingPointError) as exc:
                    errors += 1
                    status('INVALID_SAMPLE', error=str(exc), invalid_samples=errors, sample_id=last_id)
            work = time.monotonic()-tick
            if work > period:
                overruns += 1
            stop.wait(max(0., period-work))  # No catch-up burst / no accumulating queue.
    except Exception as exc:
        status('ERROR', error=f'{type(exc).__name__}: {exc}', computed=count, invalid_samples=errors)
    finally:
        if source is not None:
            source.close()


class WrenchMonitor:
    def __init__(self, *, dds_xml=None, domain=0, namespace='igris_c_IG17',
                 replay_npz=None, rate_hz=20., stale_s=.25):
        if not 1 <= rate_hz <= 50 or not .05 <= stale_s <= 2:
            raise ValueError('rate must be 1..50 Hz and display stale age .05..2 s')
        if bool(dds_xml) == bool(replay_npz):
            raise ValueError('choose exactly one live DDS XML or replay NPZ')
        from .latest_packet import LatestPacket
        self.ctx = mp.get_context('spawn')
        self.packet = LatestPacket(self.ctx)
        self.stop = self.ctx.Event()
        self.options = dict(dds_xml=str(dds_xml) if dds_xml else None, domain=domain, namespace=namespace,
                            replay_npz=str(replay_npz) if replay_npz else None, rate_hz=rate_hz, stale_s=stale_s)
        self.process = None
        self.cached = None

    def start(self):
        if self.process is not None:
            raise RuntimeError('monitor already started')
        # Environment inherited before child imports package/JAX.
        os.environ['JAX_PLATFORMS'] = 'cpu'
        for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[key] = '1'
        self.process = self.ctx.Process(target=_worker, args=(self.packet, self.stop, self.options), daemon=True)
        self.process.start()

    def snapshot(self):
        packet = self.packet.read()
        if packet is not None:
            self.cached = packet
        if self.process is not None and not self.process.is_alive():
            if self.cached and self.cached.get('status') in ('ERROR', 'REPLAY_FINISHED'):
                return self.cached
            return dict(status='WORKER_EXITED', error=f'exit code {self.process.exitcode}')
        return self.cached or dict(status='STARTING')

    def close(self):
        self.stop.set()
        if self.process is not None:
            self.process.join(timeout=2.)
            if self.process.is_alive():
                self.process.terminate()  # Own read-only process only.
                self.process.join(timeout=1.)


def is_fresh(packet, now, stale_s):
    """Reject stale, future, missing, errored samples; never imply zero torque."""
    return (packet.get('status') in ('LIVE', 'PACED_REPLAY')
            and 0 <= now-packet.get('sample_at', float('-inf')) <= stale_s
            and 0 <= now-packet.get('published_at', float('-inf')) <= stale_s)
