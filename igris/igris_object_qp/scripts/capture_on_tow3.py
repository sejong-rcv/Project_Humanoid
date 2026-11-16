"""Read-only watcher: record robot telemetry after fresh TOW3 input is observed."""
import argparse
import json
import signal
import time
from pathlib import Path

from igris_object_qp.telemetry_recording_panel import TelemetryRecording


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts/operator_events"
PROFILE = ROOT / "config/ig17.walk_low_object_qp.toml"
XML = ROOT / "config/preview_tow3_ig17.xml"
FRESH_S = 0.5
stop_requested = False


def request_stop(_signum, _frame):
    global stop_requested
    stop_requested = True


def read_input(path, *, now_ns=None):
    try:
        packet = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(packet, dict):
            return None
        stamp = packet.get("received_ns")
        q = packet.get("q")
        if type(stamp) is not int or not isinstance(q, list) or len(q) != 31:
            return None
        age = ((time.monotonic_ns() if now_ns is None else now_ns) - stamp) / 1e9
        if age < 0 or age > FRESH_S:
            return None
        return stamp
    except (OSError, ValueError, TypeError):
        return None


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True,help='Active session tow3_input.json')
    parser.add_argument('--profile',type=Path,default=PROFILE)
    parser.add_argument('--dds-xml',type=Path,default=XML)
    parser.add_argument('--output',type=Path,default=ARTIFACTS)
    args=parser.parse_args(argv)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    recorder = TelemetryRecording(args.profile, args.dds_xml, args.output)
    latest = None
    previous = None
    contiguous = 0
    started = False
    last_report = 0.0
    print(f"WAITING_TOW3: {args.input}", flush=True)
    try:
        while not stop_requested:
            stamp = read_input(args.input)
            if stamp is None:
                latest = previous = None
                contiguous = 0
            elif stamp != latest:
                latest = stamp
                if previous is not None and 0 < (stamp - previous) / 1e9 <= FRESH_S:
                    contiguous += 1
                else:
                    contiguous = 1
                previous = stamp
                if not started and contiguous >= 3:
                    recorder.start()
                    started = True
                    print(f"TOW3_LIVE: recording_started={recorder.directory / 'robot_telemetry.jsonl'}", flush=True)
            if started and time.monotonic() - last_report >= 1.0:
                packet = recorder.snapshot()
                health = packet.get("recording") or {}
                print(f"RECORDER: {packet.get('status')} written={health.get('written', 0)} error={packet.get('error', '')}", flush=True)
                last_report = time.monotonic()
            time.sleep(0.05)
    finally:
        if started:
            recorder.close()
            packet = recorder.snapshot()
            print(f"RECORDER_CLOSED: {packet.get('status')} path={recorder.directory / 'robot_telemetry.jsonl'} error={packet.get('error', '')}", flush=True)
        else:
            print("STOPPED_BEFORE_TOW3_LIVE: no recording started", flush=True)


if __name__ == "__main__":
    main()
