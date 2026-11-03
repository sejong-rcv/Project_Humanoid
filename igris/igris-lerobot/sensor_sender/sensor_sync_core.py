"""Configuration, pacing and timing diagnostics shared by capture and ROS filters."""

from collections import deque
from copy import deepcopy
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np


def stamp_ns(message):
    stamp = message.header.stamp
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError("Invalid nanoseconds")
    value = stamp.sec * 1_000_000_000 + stamp.nanosec
    if value <= 0:
        raise ValueError("Source timestamp must be positive")
    return value


def sync_options(config):
    options = dict(target_hz=15.0, reference=config["sensors"][0]["name"],
                   max_skew_ms=40.0, queue_size=20, stale_ms=500.0,
                   startup_buffer_ms=80.0, ready_queue_size=2, max_bundle_age_ms=200.0,
                   time_offsets_ms={})
    supplied = config.get("sync", {})
    if not isinstance(supplied, dict) or set(supplied) - (set(options) | {"wait_ms"}):
        raise ValueError("Invalid sync settings")
    supplied = dict(supplied)
    supplied.pop("wait_ms", None)  # Accept old bag configs; message_filters does not wait for this deadline.
    options.update(supplied)
    names = {s["name"] for s in config["sensors"]}
    if options["reference"] not in names:
        raise ValueError("sync.reference must name a configured sensor")
    for key in ("target_hz", "max_skew_ms", "stale_ms", "startup_buffer_ms", "max_bundle_age_ms"):
        value = options[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"sync.{key} must be positive and finite")
    if not options["max_skew_ms"] < options["max_bundle_age_ms"] <= options["stale_ms"] <= 10000:
        raise ValueError("Require max_skew_ms < max_bundle_age_ms <= stale_ms <= 10000")
    if not 1 <= options["target_hz"] <= 100:
        raise ValueError("sync.target_hz must be in [1, 100]")
    if type(options["queue_size"]) is not int or not 5 <= options["queue_size"] <= 1000:
        raise ValueError("sync.queue_size must be an integer in [5, 1000]")
    if type(options["ready_queue_size"]) is not int or not 1 <= options["ready_queue_size"] <= 5:
        raise ValueError("sync.ready_queue_size must be in [1, 5]")
    if not options["startup_buffer_ms"] < options["max_bundle_age_ms"] <= options["stale_ms"]:
        raise ValueError("Require startup_buffer_ms < max_bundle_age_ms <= stale_ms")
    offsets = options["time_offsets_ms"]
    if not isinstance(offsets, dict) or set(offsets) - names:
        raise ValueError("sync.time_offsets_ms must map configured sensor names")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
           or abs(v) >= options["max_bundle_age_ms"] for v in offsets.values()):
        raise ValueError("Time offsets must be finite and smaller than max_bundle_age_ms")
    return options


class TimingStats:
    def __init__(self):
        self.count = self.duplicates = self.out_of_order = 0
        self.first_stamp = self.last_stamp = self.first_arrival = self.last_arrival = None
        self.intervals = deque(maxlen=3000)
        self.arrival_intervals = deque(maxlen=3000)
        self.events = deque(maxlen=3000)

    def add(self, stamp, now):
        if self.last_stamp is not None and stamp <= self.last_stamp:
            if stamp == self.last_stamp:
                self.duplicates += 1
            else:
                self.out_of_order += 1
            return False
        if self.count:
            self.intervals.append((stamp - self.last_stamp) / 1e6)
            self.arrival_intervals.append((now - self.last_arrival) * 1000)
        else:
            self.first_stamp, self.first_arrival = stamp, now
        self.last_stamp, self.last_arrival = stamp, now
        self.count += 1
        self.events.append((stamp, now))
        return True

    def snapshot(self, now):
        # A lifetime average hid outages after hours of healthy operation.
        recent = [(stamp, arrived) for stamp, arrived in self.events if now - arrived <= 10]
        values = np.asarray([(b[0] - a[0]) / 1e6 for a, b in zip(recent, recent[1:])])
        arrivals = np.asarray([(b[1] - a[1]) * 1000 for a, b in zip(recent, recent[1:])])
        age = None if self.last_arrival is None else max(0, now - self.last_arrival) * 1000
        return dict(
            frames=self.count, duplicates=self.duplicates, out_of_order=self.out_of_order,
            age_ms=age, window_seconds=10,
            source_hz=(len(recent) - 1) * 1e9 / (recent[-1][0] - recent[0][0]) if len(recent) > 1 else 0.0,
            received_hz=(len(recent) - 1) / (now - recent[0][1])
            if len(recent) > 1 and now > recent[0][1] else 0.0,
            lifetime_source_hz=(self.count - 1) * 1e9 / (self.last_stamp - self.first_stamp) if self.count > 1 else 0.0,
            lifetime_received_hz=(self.count - 1) / (self.last_arrival - self.first_arrival)
            if self.count > 1 and self.last_arrival > self.first_arrival else 0.0,
            period_mean_ms=float(values.mean()) if len(values) else None,
            period_p95_ms=float(np.percentile(values, 95)) if len(values) else None,
            period_max_ms=float(values.max()) if len(values) else None,
            period_jitter_std_ms=float(values.std()) if len(values) else None,
            arrival_period_mean_ms=float(arrivals.mean()) if len(arrivals) else None,
            arrival_period_p95_ms=float(np.percentile(arrivals, 95)) if len(arrivals) else None,
            arrival_period_max_ms=float(arrivals.max()) if len(arrivals) else None,
            arrival_jitter_std_ms=float(arrivals.std()) if len(arrivals) else None,
        )


@dataclass(frozen=True)
class Sample:
    name: str
    stamp: int
    arrived: float
    image: object
    pressure: object = None
    time_offset_ns: int = 0

    @property
    def aligned_stamp(self):
        return self.stamp + self.time_offset_ns

    @property
    def header(self):
        header = (self.image if self.image is not None else self.pressure).header
        if not self.time_offset_ns:
            return header
        # Only the filter's comparison clock changes; original ROS payloads stay intact.
        header = deepcopy(header)
        header.stamp.sec, header.stamp.nanosec = divmod(self.aligned_stamp, 1_000_000_000)
        return header



class PeriodicGate:
    """Fixed phase, at most one action per poll; never replay missed deadlines."""

    def __init__(self, hz):
        self.period = 1.0 / hz
        self.next_due = None

    def due(self, now):
        return self.next_due is None or now + 1e-9 >= self.next_due

    def advance(self, now):
        if self.next_due is None:
            self.next_due = now + self.period
            return 0
        skipped = max(0, math.floor((now - self.next_due + 1e-9) / self.period))
        self.next_due += (skipped + 1) * self.period
        return skipped


def write_report(path, report):
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)
