"""Subscribe only: native SDK identity, state cadence and competing LowCmd traffic."""
import argparse
import json
import math
import os
import threading
import time


def summarize(stamps):
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return dict(samples=len(stamps), hz=(len(gaps) / sum(gaps) if gaps and sum(gaps) else None),
                gap_p95_ms=(sorted(gaps)[math.ceil(.95 * len(gaps))-1] * 1000 if gaps else None),
                gap_max_ms=(max(gaps) * 1000 if gaps else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--namespace', required=True)
    parser.add_argument('--domain-id', type=int, default=0)
    parser.add_argument('--seconds', type=float, default=15.)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or args.seconds < 1:
        parser.error('--seconds must be finite and >= 1')
    import igris_c_sdk as sdk
    if not hasattr(sdk, 'ChannelFactory'):
        raise RuntimeError('ROS message package shadows native SDK; clear PYTHONPATH')
    stamps = {name: [] for name in ('lowstate', 'robotstate', 'lowcmd')}
    latest, lock = {}, threading.Lock()

    def receive(name, msg):
        with lock:
            stamps[name].append(time.monotonic())
            if name == 'robotstate':
                latest['mode'] = msg.state().name
            if name == 'lowstate':
                latest['seq'] = int(msg.header().seq())
                latest['q'] = [float(j.q()) for j in msg.joint_state()]
                latest['imu_quat'] = list(msg.imu_state().quaternion())

    factory = sdk.ChannelFactory.Instance()
    factory.Init(args.domain_id, args.namespace)
    subscribers = [sdk.LowStateSubscriber('rt/lowstate', sdk.QosProfile.SensorData()),
                   sdk.RobotStateSubscriber('rt/robotstate'),
                   sdk.LowCmdSubscriber('rt/lowcmd', sdk.QosProfile.SensorData())]
    try:
        for name, subscriber in zip(stamps, subscribers):
            if not subscriber.init(lambda msg, name=name: receive(name, msg)):
                raise RuntimeError(f'{name} subscriber initialization failed')
        time.sleep(args.seconds)
    finally:
        for subscriber in subscribers:
            subscriber.stop()
        factory.Release()
    now = time.monotonic()
    report = dict(sdk_version=sdk.__version__, sdk_file=sdk.__file__,
                  namespace=args.namespace, domain_id=args.domain_id,
                  lowcmd_topic=f'{args.namespace}/rt/lowcmd',
                  cyclonedds_uri=os.environ.get('CYCLONEDDS_URI'),
                  streams={name: summarize(values) for name, values in stamps.items()}, latest=latest,
                  robot_commands_sent=0, services_called=0)
    report['state_received'] = all(stamps[name] and now-stamps[name][-1] < .3
                                   for name in ('lowstate', 'robotstate'))
    report['existing_native_lowcmd_traffic'] = bool(stamps['lowcmd'])
    report['walk_low_observed'] = latest.get('mode') == 'ROBOT_STATE_WALK_LOW'
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)
    return 0 if report['state_received'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
