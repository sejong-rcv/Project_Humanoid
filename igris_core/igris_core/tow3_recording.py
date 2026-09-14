"""Read-only TOW3 telemetry recording, toggled by right B (side 1, sw2).

No SDK, robot publisher, WebSocket application send, or control-mode changes.
JSONL preserves the received telemetry; CSV is only a convenient derived view.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
import signal
import time
from uuid import uuid4

from .recording import JsonlRecorder


class Tow3Recorder:
    def __init__(self, output: Path, url: str):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.url = url
        self.writer = None
        self.previous = None
        self.last_toggle_ns = -10**18
        self.last_receive_ns = None
        self.last_summary = None
        self.directory = None
        self.started_ns = None

    @property
    def recording(self):
        return self.writer is not None

    def consume(self, telemetry, *, now_ns=None):
        if telemetry.get('type') != 'telemetry':
            return
        now_ns = time.monotonic_ns() if now_ns is None else now_ns
        if self.last_receive_ns is not None and now_ns-self.last_receive_ns > 3_000_000_000:
            self.disconnected()
        self.last_receive_ns = now_ns
        try:
            controller = telemetry['controllerProc']
            side = controller['sides'][1]
            valid = controller['connected'] is True and side['online'] is True and not side['fault']
            button = side['sw2']
            valid = valid and type(button) in (bool, int) and button in (0, 1)
        except (KeyError, IndexError, TypeError):
            valid = False
        if not valid:
            self.previous = None
            self.stop('controller_unavailable')
            return
        pressed = bool(button)
        rising = self.previous is False and pressed
        self.previous = pressed
        toggled = rising and now_ns-self.last_toggle_ns >= 250_000_000
        stopping = toggled and self.recording
        if toggled:
            self.last_toggle_ns = now_ns
            if not self.recording:
                self.directory = self.output / ('episode_' + datetime.now().astimezone().strftime('%Y%m%d_%H%M%S_%f') + '_' + uuid4().hex[:6])
                self.directory.mkdir()
                self.started_ns = now_ns
                self.writer = JsonlRecorder(self.directory/'raw.jsonl', metadata={
                    'source': 'tow3_websocket_telemetry', 'url': self.url,
                    'button': 'controllerProc.sides[1].sw2',
                    'actuation_commands_sent': 0,
                    'time_basis': 'host receive monotonic ns; source t retained without clock alignment',
                    'data_scope': 'TOW3 telemetry, not full-rate DDS LowCmd/LowState',
                })
                print(f'RECORDING {self.directory}', flush=True)
        if self.writer:
            self.writer.record({'record_type': 'tow3_telemetry',
                                'host_receive_monotonic_ns': now_ns,
                                'host_receive_wall_time_ns': time.time_ns(),
                                'telemetry': telemetry})
        if stopping:
            self.stop('right_b')

    def stop(self, reason='shutdown'):
        if not self.writer:
            return
        writer, self.writer = self.writer, None
        health = writer.close()
        summary = self._export(reason, health)
        self.last_summary = summary
        print(f"SAVED {self.directory} samples={summary['samples']} duration={summary['duration_s']:.2f}s reason={reason}", flush=True)

    def disconnected(self):
        self.previous = None
        self.last_receive_ns = None
        self.stop('connection_lost')

    def _export(self, reason, health):
        groups = [('dxl', 'id', 14), ('dxl', 'jointCmd', 14),
                  ('dxl', 'position', 14), ('dxl', 'velocity', 14),
                  ('dxl', 'motorPosition', 14), ('dxl', 'motorVelocity', 14),
                  ('imu', 'quat', 4), ('imu', 'gyro', 3),
                  ('imu', 'accel', 3), ('imu', 'waistCmd', 3), ('robot', 'q', 31)]
        count = valid_robot = valid_dxl = 0
        first = last = None
        gaps = []
        with (self.directory/'joints.csv').open('x', newline='') as out, (self.directory/'raw.jsonl').open() as raw:
            csvout = csv.writer(out)
            csvout.writerow(['elapsed_s', 'host_receive_monotonic_ns', 'source_t',
                             'dxl_valid', 'dxl_fresh', 'robot_valid', 'publish_state'] +
                            [f'{section}_{key}_{i}' for section, key, size in groups for i in range(size)])
            for line in raw:
                record = json.loads(line)
                if record['record_type'] != 'tow3_telemetry':
                    continue
                f = record['telemetry']
                ns = record['host_receive_monotonic_ns']
                first = ns if first is None else first
                if last is not None:
                    gaps.append((ns-last)/1e9)
                last = ns
                count += 1
                dxl = f.get('dxl', {})
                robot = f.get('robot', {})
                valid_dxl += bool(dxl.get('valid') and dxl.get('fresh'))
                valid_robot += bool(robot.get('valid'))
                values = [(ns-first)/1e9, ns, f.get('t'), dxl.get('valid'), dxl.get('fresh'),
                          robot.get('valid'), f.get('bridge', {}).get('publishState')]
                for section, key, size in groups:
                    array = f.get(section, {}).get(key, [])
                    if not isinstance(array, list):
                        array = []
                    values.extend((array+[None]*size)[:size])
                csvout.writerow(values)
        duration = (last-first)/1e9 if count else 0.0
        summary = dict(reason=reason, samples=count, duration_s=duration,
                       observed_hz=(count-1)/duration if duration else None,
                       max_gap_s=max(gaps, default=0),
                       dxl_fresh_valid_samples=valid_dxl, robot_valid_samples=valid_robot,
                       recorder_health=health, source=self.url, actuation_commands_sent=0,
                       raw_path=str(self.directory/'raw.jsonl'),
                       csv_path=str(self.directory/'joints.csv'))
        (self.directory/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
        return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='ws://192.168.99.30:8765')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    from websockets.sync.client import connect
    from websockets.exceptions import ConnectionClosed

    args.output.mkdir(parents=True, exist_ok=True)
    # Hold this file descriptor for the entire process to prevent duplicate captures.
    lock = (args.output/'.recorder.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.exit(1, 'A recorder is already running for this output directory.\n')
    recorder = Tow3Recorder(args.output, args.url)
    running = True
    connected = False
    received = 0
    last_status = 0.0
    error = None

    def terminate(*_):
        nonlocal running
        running = False

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, terminate)

    def status():
        state = dict(running=running, connected=connected, recording=recorder.recording,
                     right_b=recorder.previous, telemetry_frames=received,
                     updated_wall_time_ns=time.time_ns(),
                     last_receive_monotonic_ns=recorder.last_receive_ns,
                     directory=str(recorder.directory) if recorder.directory else None,
                     last_summary=recorder.last_summary, error=error,
                     recorder_health=recorder.writer.health() if recorder.writer else None)
        temporary = args.output/'status.tmp'
        temporary.write_text(json.dumps(state, indent=2)+'\n')
        temporary.replace(args.output/'status.json')

    print(f'WAITING: right B starts/stops recording; output={args.output}', flush=True)
    try:
        while running:
            try:
                with connect(args.url, open_timeout=3, proxy=None) as ws:
                    connected = True
                    error = None
                    status()
                    while running:
                        try:
                            payload = ws.recv(timeout=1)
                        except TimeoutError:
                            if recorder.last_receive_ns is None or time.monotonic_ns()-recorder.last_receive_ns > 3_000_000_000:
                                raise TimeoutError('No fresh telemetry for 3 seconds')
                            continue
                        frame = json.loads(payload)
                        if not isinstance(frame, dict):
                            continue
                        if frame.get('type') == 'telemetry':
                            received += 1
                        was_recording = recorder.recording
                        recorder.consume(frame)
                        if time.monotonic()-last_status >= 1 or was_recording != recorder.recording:
                            status()
                            last_status = time.monotonic()
            except (OSError, TimeoutError, ConnectionClosed) as exc:
                connected = False
                error = f'{type(exc).__name__}: {exc}'
                recorder.disconnected()
                status()
                print(f'RECONNECT: {error}', flush=True)
                if running:
                    time.sleep(1)
    finally:
        running = connected = False
        recorder.stop('shutdown')
        status()
        lock.close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
