"""READ ONLY TOW3 LowCmd subscriber -> loopback right-arm input, no DDS writer.

Run in the SDK Python environment. GUI/IK remains in its own Python process.
"""
import argparse
import json
import math
import socket
import threading
import time
from uuid import uuid4


def make_packet(message, *, source, sequence, sent_at):
    motors = message.motors()
    if len(motors) < 29:
        raise ValueError('expected SDK-order motors')
    right = [float(m.q()) for m in motors[22:29]]
    if not all(math.isfinite(v) for v in right):
        raise ValueError('nonfinite right arm')
    return dict(version=1, source=source, sequence=sequence, sent_at=sent_at, right_q=right)


def subscribe(sdk, domain, namespace, callback):
    channel = sdk.ChannelFactory.Instance()
    channel.Init(domain,namespace)
    if not channel.IsInitialized():
        raise RuntimeError('DDS participant unavailable')
    subscriber = sdk.LowCmdSubscriber('rt/lowcmd',sdk.QosProfile.SensorData())
    if not subscriber.init(callback):
        raise RuntimeError('LowCmd reader unavailable')
    return channel, subscriber


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--domain-id',type=int,default=0)
    parser.add_argument('--namespace',default='igris_c_IG18')
    parser.add_argument('--port',type=int,default=19095)
    parser.add_argument('--duration',type=float,default=0.,help='0 = until Ctrl-C')
    args = parser.parse_args()
    import igris_c_sdk as sdk
    source = 'tow3:'+uuid4().hex
    lock = threading.Lock()
    latest = None
    sequence = 0
    def receive(message):
        nonlocal latest, sequence
        stamp = time.monotonic()
        try:
            with lock:
                latest = make_packet(message,source=source,sequence=sequence,sent_at=stamp)
                sequence += 1
        except ValueError:
            pass
    channel, subscriber = subscribe(sdk,args.domain_id,args.namespace,receive)
    sock = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
    print(f'READ ONLY: domain={args.domain_id} /{args.namespace}/rt/lowcmd -> '
          f'127.0.0.1:{args.port}; no DDS publisher/streamer',flush=True)
    begin = last_log = time.monotonic()
    sent_sequence = -1
    try:
        while not args.duration or time.monotonic()-begin < args.duration:
            with lock:
                packet = latest
            if packet is not None and packet['sequence'] != sent_sequence:
                sock.sendto(json.dumps(packet,allow_nan=False).encode(),('127.0.0.1',args.port))
                sent_sequence = packet['sequence']
            now = time.monotonic()
            if now-last_log >= 5:
                age = None if packet is None else round(now-packet['sent_at'],3)
                print(f'LowCmd received={sequence} | age_s={age}',flush=True)
                last_log = now
            time.sleep(1/90)
    except KeyboardInterrupt:
        pass
    finally:
        print(f'Observer stopped: LowCmd received={sequence}; no DDS commands sent',flush=True)
        subscriber.stop()
        del subscriber
        sock.close()
        channel.Release()


if __name__ == '__main__':
    main()
