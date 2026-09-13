"""Right B controls recording; motion arrives only from native CycloneDDS."""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import math
from pathlib import Path
import signal
import time

from .tow3_dds_recording import DdsTow3Recorder
from .tow3_dds_transport import Tow3MasterArmSource

ROOT=Path(__file__).resolve().parents[2]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='ws://192.168.99.30:8765')
    parser.add_argument('--output',type=Path,default=ROOT/'artifacts/tow3_recordings')
    parser.add_argument('--binary',type=Path,default=ROOT/'artifacts/tow3_dds_runtime/tow3_masterarm_feed')
    parser.add_argument('--xml',type=Path,default=ROOT/'igris_core/config/tow3_cyclonedds.xml')
    parser.add_argument('--domain',type=int,default=0)
    parser.add_argument('--namespace',default='igris_c_IG18')
    parser.add_argument('--probe-seconds',type=float,help='Finite read-only DDS verification capture, without WebSocket/button input')
    args=parser.parse_args(argv)
    if args.probe_seconds is not None and (not math.isfinite(args.probe_seconds) or args.probe_seconds<=0):
        parser.error('--probe-seconds must be finite and positive')
    args.output.mkdir(parents=True,exist_ok=True)
    lock=(args.output/'.recorder.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:parser.exit(1,'A recorder already owns this output directory.\n')
    metadata=dict(source='cyclonedds',topic=f'{args.namespace}/rt/masterarmstate',
        namespace=args.namespace,domain=args.domain,dds_xml=str(args.xml),
        dds_xml_sha256=hashlib.sha256(args.xml.read_bytes()).hexdigest(),
        binary_sha256=hashlib.sha256(args.binary.read_bytes()).hexdigest(),
        scope='TOW3 exoskeleton MasterArmState; not robot LowState or LowCmd',
        joint_order='IGRIS SDK 31-index order; left arm 15:22, right arm 22:29; unused axes retain source values',
        button_source='WebSocket controllerProc.sides[1].sw2',actuation_commands_sent=0)
    recorder=DdsTow3Recorder(args.output,args.url,metadata=metadata)
    source=Tow3MasterArmSource(recorder.consume_masterarm,binary=args.binary,xml=args.xml,
                              log_path=args.output/'dds_feed.log',domain=args.domain,namespace=args.namespace)
    running=True;connected=False;error=None;last_status=0.;received=0
    def terminate(*_):
        nonlocal running
        running=False
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,terminate)
    def status():
        state=recorder.snapshot()
        state.update(running=running,connected=connected,telemetry_frames=received,
                     right_b=recorder.previous,updated_wall_time_ns=time.time_ns(),
                     directory=str(recorder.directory) if recorder.directory else None,
                     last_summary=recorder.last_summary,error=error,
                     motion_source='cyclonedds_masterarmstate',dds=source.snapshot())
        state['ready']=state['dds']['fresh'] and connected and running
        temporary=args.output/'status.tmp';temporary.write_text(json.dumps(state,indent=2)+'\n')
        temporary.replace(args.output/'status.json')
    result=0
    try:
        source.connect()
        if args.probe_seconds is not None:
            deadline=time.monotonic()+5
            while running and not source.snapshot()['fresh'] and time.monotonic()<deadline:
                if source.snapshot()['exit_code'] is not None:raise RuntimeError('Native DDS feed exited')
                time.sleep(.05)
            if not source.snapshot()['fresh']:raise RuntimeError('No fresh MasterArmState within 5 seconds')
            recorder.start('dds_readonly_probe')
            deadline=time.monotonic()+args.probe_seconds
            while running and time.monotonic()<deadline:
                status();time.sleep(.1)
            recorder.stop('probe_complete')
            if not recorder.last_summary or not recorder.last_summary.get('samples'):result=2
        else:
            from websockets.sync.client import connect
            from websockets.exceptions import ConnectionClosed
            print('WAITING: right B starts/stops CycloneDDS MasterArmState recording.',flush=True)
            while running:
                if source.snapshot()['exit_code'] is not None:raise RuntimeError('Native DDS feed exited; see dds_feed.log')
                try:
                    with connect(args.url,open_timeout=3,proxy=None) as ws:
                        connected=True;error=None;status()
                        while running:
                            if source.snapshot()['exit_code'] is not None:raise RuntimeError('Native DDS feed exited')
                            try:payload=ws.recv(timeout=1)
                            except TimeoutError:
                                status()
                                if recorder.last_receive_ns is None or time.monotonic_ns()-recorder.last_receive_ns>3_000_000_000:
                                    raise TimeoutError('No button telemetry for 3 seconds')
                                continue
                            frame=json.loads(payload)
                            if not isinstance(frame,dict):continue
                            if frame.get('type')=='telemetry':received+=1
                            before=recorder.recording;recorder.consume(frame)
                            if before!=recorder.recording:
                                if recorder.recording:
                                    print('RECORDING DDS:',recorder.directory,flush=True)
                                else:
                                    summary=recorder.last_summary or {}
                                    print('SAVED DDS:',recorder.directory,
                                          'samples=',summary.get('samples'),
                                          'hz=',summary.get('observed_hz'),flush=True)
                            if time.monotonic()-last_status>=1 or before!=recorder.recording:
                                status();last_status=time.monotonic()
                except (OSError,TimeoutError,ConnectionClosed) as exc:
                    connected=False;error=f'{type(exc).__name__}: {exc}'
                    recorder.disconnected();status()
                    print('Button WebSocket reconnect:',error,flush=True)
                    if running:time.sleep(1)
    except Exception as exc:
        error=repr(exc);result=1
        print('ERROR:',error,flush=True)
    finally:
        running=connected=False
        source.close();recorder.stop('shutdown');status();lock.close()
    return result


if __name__=='__main__':raise SystemExit(main())
