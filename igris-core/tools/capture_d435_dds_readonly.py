"""Bounded subscription to an existing D435 publisher; no camera/control commands."""
import argparse
import json
from pathlib import Path
import sys
import threading
import time

SDK_ROOT = Path('/home/tjkim/workspaces/Project2026.Humanoid/igris/igris_c_sdk_public')
sys.path.insert(0, str(SDK_ROOT/'python'))
import cv2
import numpy as np
import igris_c_sdk as sdk
from sensor_viewer import decode_raw_frame


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--domain-id', type=int, required=True)
    p.add_argument('--namespace', required=True)
    p.add_argument('--xml', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not hasattr(sdk, 'CompressedMessageSubscriber'):
        raise SystemExit('Installed Python SDK lacks CompressedMessageSubscriber; use the C++ read-only receiver. DDS was not initialized.')
    args.out.mkdir(parents=True, exist_ok=False)
    channel = sdk.ChannelFactory.Instance()
    assert not channel.IsInitialized()
    latest = {}
    count = 0
    lock = threading.Lock()
    sub = None

    def receive(msg):
        nonlocal count, latest
        record = dict(payload=bytes(msg.image_data()), format=msg.format(),
                      received_unix_s=time.time())
        if hasattr(msg, 'header'):
            h = msg.header()
            record['source_header'] = dict(seq=int(h.seq()), sec=int(h.sec()), nanosec=int(h.nanosec()))
        with lock:
            count += 1
            latest = record

    try:
        channel.Init(args.domain_id, args.namespace, args.xml.read_text())
        if not channel.IsInitialized():
            raise RuntimeError('DDS initialization failed')
        sub = sdk.CompressedMessageSubscriber('sensor/d435_color', sdk.QosProfile.SensorData())
        sub.init(receive)
        deadline = time.monotonic() + 6.
        while time.monotonic() < deadline:
            time.sleep(.05)
    finally:
        if sub is not None:
            sub.stop()
        if channel.IsInitialized():
            channel.Release()
    report = dict(topic=args.namespace+'/sensor/d435_color', domain_id=args.domain_id,
                  xml=str(args.xml), frames_received=count, commands_sent=0,
                  camera_settings_changed=False, synchronized_with_joints=False)
    if latest:
        payload = latest.pop('payload')
        (args.out/'frame_payload.bin').write_bytes(payload)
        try:
            bgr = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        except cv2.error:
            bgr = None
        if bgr is None:
            bgr = decode_raw_frame(payload, latest['format'])
        report.update(latest)
        report['decoded'] = bgr is not None
        if bgr is not None:
            if not cv2.imwrite(str(args.out/'color.png'), bgr):
                raise RuntimeError('Image write failed')
            report['shape'] = list(bgr.shape)
    (args.out/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    if not count:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
