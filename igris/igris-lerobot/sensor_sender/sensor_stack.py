#!/usr/bin/env python3
"""Run capture and synchronized ROS publishing together, with coordinated shutdown."""

import argparse
from datetime import datetime, timezone
import fcntl
import logging
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import uuid

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("sensor_stack")


def commands_for(args):
    common = ["--config", str(args.config.resolve())]
    if args.domain_id is not None:
        common += ["--domain-id", str(args.domain_id)]
    capture = [sys.executable, "-u", str(ROOT / "sensor_dds.py"), *common]
    sync = [sys.executable, "-u", str(ROOT / "sensor_sync.py"), *common]
    sync += ["--report", str(args.report.resolve())]
    if args.record_root:
        # Each service restart must use a fresh directory, never overwrite a bag.
        label = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ") + "_" + uuid.uuid4().hex[:8]
        bag = args.record_root.resolve() / label
        sync += ["--record", str(bag)]
        LOG.info("Recording directory: %s", bag)
        if getattr(args, "record_all", False):
            sync += ["--record-all"]
    commands = [("capture", capture), ("sync", sync)]
    if args.web:
        commands.append(("web", [sys.executable, "-u", str(ROOT / "sensor_dds_web.py"), *common]))
    return commands


def signal_group(process, sig):
    # Each child owns its process group; never signal unrelated host processes.
    try:
        os.killpg(process.pid, sig)
    except ProcessLookupError:
        pass


def stop_children(children, grace_seconds=25.0):
    for _, process in children:
        signal_group(process, signal.SIGINT)
    deadline = time.monotonic() + grace_seconds
    for name, process in children:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            LOG.warning("%s did not finish cleanup; sending SIGTERM", name)
            signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + 3
    for name, process in children:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            LOG.error("%s remains blocked; sending SIGKILL", name)
            signal_group(process, signal.SIGKILL)
            process.wait(timeout=2)


def supervise(commands, stop, duration=None, grace_seconds=25.0):
    children = []
    try:
        # Start the synchronizer as well as capture immediately. It can wait for
        # discovery/calibration; no fixed startup sleep or device-ready race.
        for name, command in commands:
            if stop.is_set():
                return 0
            process = subprocess.Popen(command, cwd=ROOT, start_new_session=True)
            children.append((name, process))
            LOG.info("Started %s pid=%d", name, process.pid)
        deadline = time.monotonic() + duration if duration else float("inf")
        while not stop.wait(0.1):
            for name, process in children:
                code = process.poll()
                if code is not None:
                    LOG.error("%s exited unexpectedly (status=%d); stopping the stack", name, code)
                    return 1  # systemd restarts the complete stack, including exit(0).
            if time.monotonic() >= deadline:
                LOG.info("Requested duration reached")
                return 0
        return 0
    finally:
        stop_children(children, grace_seconds)


def acquire_lock(path):
    handle = path.open("a+")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError("Sensor stack is already running. Stop five-sensors.service before running manually.") from None
    handle.seek(0)
    handle.truncate()
    handle.write(str(os.getpid()) + "\n")
    handle.flush()
    return handle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "sensors.yaml")
    parser.add_argument("--domain-id", type=int)
    parser.add_argument("--record-root", type=Path, help="Create a new timestamped MCAP directory inside this folder")
    parser.add_argument("--record-all", action="store_true", help="Record individual topics in addition to bundles")
    parser.add_argument("--report", type=Path, default=ROOT / "sensor_timing.json")
    parser.add_argument("--web", action="store_true", help="Also run the web monitor on port 8088")
    parser.add_argument("--duration", type=float, help="Stop all processes after this many seconds")
    parser.add_argument("--check", action="store_true", help="Check config/dependencies without opening sensors or DDS")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s STACK %(levelname)s %(message)s")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("duration must be positive and finite")
    if args.record_all and not args.record_root:
        parser.error("--record-all requires --record-root")
    # Validate both nodes before acquiring devices or creating recordings.
    from sensor_dds import domain_for, load_config
    from sensor_sync import sync_options
    config = load_config(args.config)
    domain = domain_for(config, args.domain_id)
    options = sync_options(config)
    from sensor_sources import av
    if any(s["kind"] == "gopro" for s in config["sensors"]) and av is None:
        raise RuntimeError("GoPro needs PyAV; install requirements-sensors.txt into .sensor-deps")
    from sensor_transport import configure_sender_transport
    configure_sender_transport()
    LOG.info("Config=%s; domain=%d; target=%.1fHz", args.config.resolve(), domain, options["target_hz"])
    if args.check:
        LOG.info("Config and ROS dependencies OK; hardware connectivity has not been tested")
        return 0
    try:
        lock = acquire_lock(ROOT / ".sensor_stack.lock")
    except RuntimeError as exc:
        LOG.error("%s", exc)
        return 75
    stop = threading.Event()
    previous = {sig: signal.signal(sig, lambda signum, frame: stop.set())
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        return supervise(commands_for(args), stop, args.duration)
    except Exception:
        LOG.exception("Sensor stack failed")
        return 1
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
