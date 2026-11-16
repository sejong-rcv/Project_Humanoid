"""Bounded, read-only correlation of Core faults, monitor IPC and UDP sockets.

No DDS participant, publisher, robot service, or process restart is created.
Run in the host process namespace to associate UDP sockets with GUI children.
"""
import argparse
import ipaddress
import json
import os
from pathlib import Path
import time
import uuid


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def monitor_observations(now):
    result = []
    for path in Path('/tmp').glob('igris-monitor-ipc-*/snapshot.json'):
        value = read_json(path)
        if not value or not isinstance(value.get('at'), (int, float)):
            continue
        age = now - value['at']
        robot = value.get('robot') or {}
        low = value.get('lowstate') or {}
        def aged(source, key):
            stamp = (source.get('ages_s') or {}).get(key)
            return None if stamp is None else stamp + age
        result.append(dict(path=str(path), ipc_age_s=age, kind=value.get('kind'),
            core_lowstate_age_s=aged(robot, 'lowstate'),
            independent_lowstate_age_s=aged(low, 'lowstate'),
            robotstate_age_s=aged(robot, 'robotstate'), error=value.get('error'),
            core_status_error=robot.get('status_error')))
    return result


def udp_sockets(server_pid):
    pids = [server_pid]
    try:
        pids += [int(v) for v in Path(f'/proc/{server_pid}/task/{server_pid}/children').read_text().split()]
    except OSError:
        pass
    owners = {}
    for pid in pids:
        try:
            for path in Path(f'/proc/{pid}/fd').iterdir():
                try:
                    link = os.readlink(path)
                    if link.startswith('socket:['):
                        owners.setdefault(link[8:-1], []).append(pid)
                except OSError:
                    pass
        except OSError:
            pass
    result = []
    try:
        for line in Path('/proc/net/udp').read_text().splitlines()[1:]:
            fields = line.split()
            if fields[9] not in owners:
                continue
            address, port = fields[1].split(':')
            result.append(dict(pids=owners[fields[9]], inode=fields[9],
                address=str(ipaddress.IPv4Address(int(address, 16).to_bytes(4, 'little'))),
                port=int(port, 16), rx_queue_bytes=int(fields[4].split(':')[1], 16),
                drops=int(fields[-1])))
    except (OSError, ValueError, IndexError):
        pass
    return result


def network_counters():
    try:
        lines = Path('/proc/net/snmp').read_text().splitlines()
        result = {}
        for header, row in zip(lines[::2], lines[1::2]):
            names, values = header.split(), row.split()
            if names[0] not in ('Udp:', 'Ip:'):
                continue
            selected = {'InErrors', 'RcvbufErrors', 'ReasmFails', 'ReasmOKs', 'ReasmTimeout'}
            result[names[0][:-1]] = {k: int(v) for k, v in zip(names[1:], values[1:]) if k in selected}
        return result
    except (OSError, ValueError):
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--server-pid', type=int, required=True)
    parser.add_argument('--duration', type=float, default=90.)
    parser.add_argument('--root', type=Path, default=Path('artifacts/operator_events'))
    parser.add_argument('--output-root', type=Path, default=Path('artifacts/diagnostics'))
    args = parser.parse_args()
    if args.server_pid <= 1 or not 0 < args.duration <= 300:
        parser.error('Require server PID > 1 and duration in (0, 300] seconds')
    directory = args.output_root / ('lowstate_delivery_' + time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    known = set(args.root.glob('walk_low_overlay_*/telemetry_fault.json'))
    frames = []
    fault = None
    started = time.monotonic()
    last_system = -float('inf')
    system = {}
    print(f'READ_ONLY watching monitor/Core fault correlation: {directory}', flush=True)
    with (directory/'timeline.jsonl').open('w') as log:
        while time.monotonic() - started < args.duration:
            now = time.monotonic()
            if now - last_system >= .5:
                system = dict(udp_sockets=udp_sockets(args.server_pid), network_counters=network_counters())
                last_system = now
                new = set(args.root.glob('walk_low_overlay_*/telemetry_fault.json')) - known
                for path in sorted(new):
                    packet = read_json(path)
                    if packet:
                        fault = dict(path=str(path), packet=packet)
                        break
            frame = dict(at=now, wall_time_s=time.time(), monitors=monitor_observations(now),
                         system_sample_at=last_system, **system)
            log.write(json.dumps(frame, allow_nan=False)+'\n')
            log.flush()
            frames.append(frame)
            if fault:
                break
            time.sleep(.05)
    summary = dict(read_only=True, server_pid=args.server_pid, polls=len(frames),
                   duration_s=time.monotonic()-started, fault=fault)
    if fault:
        stamp = fault['packet']['diagnostics']['captured_at_monotonic_s']
        before = [f for f in frames if f['at'] <= stamp]
        nearest = before[-1] if before else min(frames, key=lambda f: abs(f['at']-stamp))
        summary['observation_near_fault'] = nearest
        summary['observation_offset_s'] = nearest['at']-stamp
        pid = fault['packet']['pid']
        summary['receiver_sockets_near_fault'] = [s for s in nearest['udp_sockets'] if pid in s['pids']]
    (directory/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
