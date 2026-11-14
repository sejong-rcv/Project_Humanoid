"""ROS message_filters performs all matching; a bounded FIFO only paces complete sets.

Used in one executor thread. Expiry runs outside filter callbacks/locks. Original
headers are never replaced with arrival time or an artificial common timestamp.
"""

from collections import deque
import time

from message_filters import ApproximateTimeSynchronizer, SimpleFilter, TimeSynchronizer
import numpy as np

from sensor_sync_core import PeriodicGate, Sample, stamp_ns


class MessageFilterMatcher:
    def __init__(self, sensors, options, clock=time.monotonic, wall_clock=time.time_ns,
                 tactile_images=True):
        self.names = [s["name"] for s in sensors]
        self.options, self.clock, self.wall_clock = options, clock, wall_clock
        self.reference = options["reference"]
        self.offsets_ns = {name: round(options.get("time_offsets_ms", {}).get(name, 0) * 1e6)
                           for name in self.names}
        self.pressure_only = {s['name'] for s in sensors if s['kind'] == 'tactile' and not tactile_images}
        self.inputs = {(s["name"], pressure): SimpleFilter() for s in sensors
                       for pressure in ([True] if s['name'] in self.pressure_only else
                                        [False, True] if s["kind"] == "tactile" else [False])}
        self.sources = {name: SimpleFilter() for name in self.names}
        self.exact = {}
        self.last_matched = {name: 0 for name in self.names}
        self.ready = deque()
        self.pacer = PeriodicGate(options["target_hz"])
        self.started = False
        self.matched = self.bundles = self.thinned = self.overflow = self.stale = 0
        self.unmatched = self.unpaired_evicted = self.rejected = self.empty_ticks = self.timer_skips = 0
        self.spans_ms, self.ages_ms = deque(maxlen=3000), deque(maxlen=3000)
        self.raw_spans_ms = deque(maxlen=3000)
        self.sync = ApproximateTimeSynchronizer(
            [self.sources[name] for name in self.names], options["queue_size"],
            slop=options["max_skew_ms"] / 1000, allow_headerless=False)
        self.sync.registerCallback(self._matched)
        for sensor in sensors:
            name = sensor["name"]
            if name in self.pressure_only:
                self.inputs[name, True].registerCallback(self.sources[name].signalMessage)
            elif sensor["kind"] == "tactile":
                exact = TimeSynchronizer([self.inputs[name, False], self.inputs[name, True]],
                                         options["queue_size"])
                exact.registerCallback(self._pair)
                self.exact[name] = exact
            else:
                self.inputs[name, False].registerCallback(self.sources[name].signalMessage)

    def _pair(self, image, pressure):
        self.sources[image.name].signalMessage(Sample(
            image.name, image.stamp, min(image.arrived, pressure.arrived), image.image, pressure.image,
            image.time_offset_ns))

    def add(self, name, message, now, pressure=False):
        self.prune(now)
        # Count capacity eviction before the library performs its own bounded insertion.
        q = (self.exact[name].queues[int(pressure)] if name in self.exact
             else self.sync.queues[self.names.index(name)])
        if len(q) >= self.options["queue_size"]:
            self.overflow += 1
        sample = (Sample(name, stamp_ns(message), now, None, message, self.offsets_ns[name])
                  if name in self.pressure_only else
                  Sample(name, stamp_ns(message), now, message, time_offset_ns=self.offsets_ns[name]))
        self.inputs[name, pressure].signalMessage(sample)

    def _fresh(self, samples, now):
        limit = self.options["max_bundle_age_ms"]
        wall = self.wall_clock()
        return all(now - s.arrived <= limit / 1000 and
                   -50_000_000 <= wall - s.stamp <= limit * 1e6 for s in samples)

    def _matched(self, *samples):
        # This callback runs under the library's lock: do not mutate its queues here.
        if any(s.stamp <= self.last_matched[s.name] for s in samples):
            self.rejected += 1
            return
        now = self.clock()
        if not self._fresh(samples, now):
            self.stale += 1
            return
        self.last_matched.update({s.name: s.stamp for s in samples})
        self.matched += 1
        if len(self.ready) >= self.options["ready_queue_size"]:
            self.ready.popleft()
            self.thinned += 1  # Deliberate rate reduction, not missing sensor input.
        self.ready.append(samples)
        if not self.started:
            self.pacer.next_due = now + self.options["startup_buffer_ms"] / 1000
            self.started = True

    def prune(self, now):
        # Header and monotonic age bounds also reject delayed transport/reconnect data.
        for name, q in zip(self.names, self.sync.queues):
            for stamp, sample in list(q.items()):
                if sample.stamp <= self.last_matched[name] or not self._fresh([sample], now):
                    del q[stamp]
                    if sample.stamp > self.last_matched[name]:
                        self.stale += 1
                        if name == self.reference:
                            self.unmatched += 1
        for exact in self.exact.values():
            for q in exact.queues:
                for stamp, sample in list(q.items()):
                    if not self._fresh([sample], now):
                        del q[stamp]
                        self.unpaired_evicted += 1
        while self.ready and not self._fresh(self.ready[0], now):
            self.ready.popleft()
            self.stale += 1

    def poll(self, now):
        self.prune(now)
        if not self.started or not self.pacer.due(now):
            return []
        self.timer_skips += self.pacer.advance(now)
        if not self.ready:
            self.empty_ticks += 1
            return []
        samples = self.ready.popleft()
        stamp = next(s.stamp for s in samples if s.name == self.reference)
        self.bundles += 1
        self.spans_ms.append(
            (max(s.aligned_stamp for s in samples) - min(s.aligned_stamp for s in samples)) / 1e6)
        self.raw_spans_ms.append((max(s.stamp for s in samples) - min(s.stamp for s in samples)) / 1e6)
        self.ages_ms.append((self.wall_clock() - min(s.stamp for s in samples)) / 1e6)
        return [(stamp, samples)]

    def snapshot(self):
        spans, ages = np.asarray(self.spans_ms), np.asarray(self.ages_ms)
        return dict(engine="message_filters.ApproximateTimeSynchronizer",
                    tactile_pairing="message_filters.TimeSynchronizer" if self.exact else "pressure_only",
                    matched_sets=self.matched,
                    bundles=self.bundles, unmatched_anchors=self.unmatched,
                    rate_thinned_anchors=self.thinned, queue_overflow=self.overflow,
                    stale_discarded=self.stale, out_of_order=self.rejected,
                    empty_publish_ticks=self.empty_ticks, timer_skips=self.timer_skips,
                    ready_queue_length=len(self.ready),
                    skew_mean_ms=float(spans.mean()) if len(spans) else None,
                    skew_p95_ms=float(np.percentile(spans, 95)) if len(spans) else None,
                    skew_max_ms=float(spans.max()) if len(spans) else None,
                    raw_header_span_p95_ms=float(np.percentile(self.raw_spans_ms, 95))
                    if self.raw_spans_ms else None,
                    time_offsets_ms=self.options.get("time_offsets_ms", {}),
                    oldest_sample_age_p95_ms=float(np.percentile(ages, 95)) if len(ages) else None,
                    oldest_sample_age_max_ms=float(ages.max()) if len(ages) else None,
                    queue_lengths={n: len(q) for n, q in zip(self.names, self.sync.queues)})
