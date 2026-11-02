"""Causal sensor IO and independent commands for offline replay and simulation.

No robot SDK, network transport, or physical publisher is present. ``run`` is a
best-effort Python timer, not a hard realtime controller; simulator callers use
``step`` with their own monotonic clock. Every timestamp must use that clock.
"""

import math
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from .contracts import JointGoal, SemanticState, SensorFrame
from .motion import CommandLimiter


def _finite_vector(value, size):
    array = np.asarray(value, dtype=float)
    if array.shape != (size,) or not np.isfinite(array).all():
        raise ValueError(f"Expected a finite {size}D joint vector")
    return array.copy()


class SensorAssembler:
    """Latest causal q17 + five images; freshness is checked for every stream.

    Device timestamps must already be converted to ``clock_domain``. A bounded
    history permits causal selection when a replay source has supplied a future
    sample. Neither missing images nor stale streams are silently filled in.
    """

    def __init__(
        self, camera_shapes, max_age_s=0.25, max_skew_s=0.08, clock_domain="host_monotonic", history_size=8
    ):
        """Configure the five image shapes and clock-aligned freshness bounds."""
        if len(camera_shapes) != 5 or "q" in camera_shapes:
            raise ValueError("Exactly five named camera streams are required")
        if not np.isfinite([max_age_s, max_skew_s]).all() or min(max_age_s, max_skew_s) <= 0:
            raise ValueError("Freshness and skew limits must be positive and finite")
        if not clock_domain or history_size < 2:
            raise ValueError("An explicit clock domain and history size >= 2 are required")
        self.camera_shapes = {name: tuple(shape) for name, shape in camera_shapes.items()}
        if any(len(shape) != 3 or shape[0] != 3 or min(shape) <= 0 for shape in self.camera_shapes.values()):
            raise ValueError("Camera shapes must be positive RGB CHW dimensions")
        self.max_age_s, self.max_skew_s = max_age_s, max_skew_s
        self.clock_domain = clock_domain
        self._streams = {name: deque(maxlen=history_size) for name in ("q", *camera_shapes)}
        self._lock = threading.Lock()
        self.last_metadata = {}
        self.rejected_samples = Counter()

    def push(self, stream, value, timestamp, sequence, *, clock_domain="host_monotonic"):
        """Copy an ordered stream sample, rejecting malformed or foreign-clock input."""
        with self._lock:
            reason = ""
            if stream not in self._streams:
                reason = "unknown_stream"
            elif clock_domain != self.clock_domain:
                reason = "clock_domain"
            elif not math.isfinite(timestamp):
                reason = "nonfinite_timestamp"
            elif not isinstance(sequence, (int, np.integer)) or isinstance(sequence, bool) or sequence < 0:
                reason = "invalid_sequence"
            elif self._streams[stream] and (
                timestamp <= self._streams[stream][-1][0] or sequence <= self._streams[stream][-1][1]
            ):
                reason = "out_of_order"
            if not reason:
                try:
                    if stream == "q":
                        array = _finite_vector(value, 17)
                    else:
                        array = np.asarray(value)
                        if array.shape != self.camera_shapes[stream] or not np.isfinite(array).all():
                            raise ValueError("Invalid image shape or values")
                        if array.dtype != np.uint8 and not (
                            np.issubdtype(array.dtype, np.floating) and np.all((array >= 0) & (array <= 1))
                        ):
                            raise ValueError("Images must be uint8 or normalized floating point")
                        array = array.copy()
                except (TypeError, ValueError):
                    reason = "invalid_array"
            if reason:
                self.rejected_samples[reason] += 1
                return False
            self._streams[stream].append((float(timestamp), int(sequence), array))
            return True

    def assemble(self, now, semantics=None, *, command_q=None, execution_stopped=None):
        """Return a causal snapshot with an explicit invalid reason when incomplete."""
        if not math.isfinite(now):
            raise ValueError("Assembly time must be finite")
        with self._lock:
            selected = {
                name: next((sample for sample in reversed(samples) if sample[0] <= now), None)
                for name, samples in self._streams.items()
            }
            missing = [name for name, sample in selected.items() if sample is None]
            times = {name: sample[0] for name, sample in selected.items() if sample is not None}
            ages = {name: now - timestamp for name, timestamp in times.items()}
            stale = [name for name, age in ages.items() if age > self.max_age_s]
            skew = max(times.values()) - min(times.values()) if times else math.inf
            self.last_metadata = {
                "clock_domain": self.clock_domain,
                "assembled_at": now,
                "timestamps": times,
                "ages": ages,
                "skew": skew,
                "sequences": {name: sample[1] for name, sample in selected.items() if sample is not None},
            }
            reasons = []
            if missing:
                reasons.append("missing_causal:" + ",".join(missing))
            if stale:
                reasons.append("stale:" + ",".join(stale))
            if skew > self.max_skew_s:
                reasons.append("sensor_skew")
            q_sample = selected["q"]
            return SensorFrame(
                timestamp=q_sample[0] if q_sample is not None else now,
                q=q_sample[2].copy() if q_sample is not None else np.full(17, np.nan),
                images={
                    name: sample[2].copy()
                    for name, sample in selected.items()
                    if name != "q" and sample is not None
                },
                semantics=semantics if semantics is not None else SemanticState(),
                valid=not reasons,
                reason=";".join(reasons),
                command_q=None if command_q is None else _finite_vector(command_q, 17),
                execution_stopped=execution_stopped,
            )


@dataclass(frozen=True)
class InferenceRequest:
    """An inference input valid for one skill generation and time interval."""

    generation: int
    timestamp: float
    expires_at: float
    payload: object


@dataclass(frozen=True)
class InferenceResult:
    """A result or inference error retaining the input's generation and deadline."""

    generation: int
    timestamp: float
    expires_at: float
    value: object = None
    error: str = ""


class LatestInferenceWorker:
    """One in-flight inference and one replaceable pending observation.

    Generation changes invalidate pending and completed output immediately; an
    already running function is not forcibly cancelled. Its late result cannot
    enter the next skill. The inference function owns policy-specific reset and
    input tensor preparation; no model or GPU is imported here.
    """

    def __init__(self, infer, *, clock=time.monotonic, on_generation=None):
        """Start one daemon worker around the supplied CPU or policy callable."""
        self._infer, self._clock = infer, clock
        self._on_generation = on_generation
        self._condition = threading.Condition()
        self._generation = 0
        self._applied_generation = -1
        self._lifecycle_error = ""
        self.lifecycle_errors = []
        self._pending = self._result = None
        self._closed = False
        self._last_timestamp = -math.inf
        self.discarded = Counter()
        self.completed_count = 0
        self._thread = threading.Thread(target=self._work, name="skill-inference", daemon=True)
        self._thread.start()

    def set_generation(self, generation):
        """Invalidate buffered work when a new skill instance starts."""
        with self._condition:
            if (
                not isinstance(generation, int)
                or isinstance(generation, bool)
                or generation < self._generation
            ):
                raise ValueError("Generation must be a monotonic nonnegative integer")
            if generation != self._generation:
                self._generation = generation
                self._pending = self._result = None
                self._last_timestamp = -math.inf
                self._condition.notify_all()

    def submit(self, request, now=None):
        """Replace pending work without waiting for an active inference call."""
        now = self._clock() if now is None else now
        with self._condition:
            if self._closed or request.generation != self._generation:
                self.discarded["generation_or_closed"] += 1
                return False
            if (
                not np.isfinite([now, request.timestamp, request.expires_at]).all()
                or not request.timestamp <= now <= request.expires_at
                or request.timestamp < self._last_timestamp
            ):
                self.discarded["timestamp"] += 1
                return False
            if self._pending is not None:
                self.discarded["replaced_pending"] += 1
            self._pending = request
            self._last_timestamp = request.timestamp
            self._condition.notify()
            return True

    def _work(self):
        while True:
            with self._condition:
                self._condition.wait_for(
                    lambda: self._closed or self._pending is not None
                    or self._generation != self._applied_generation
                )
                closing = self._closed
                lifecycle = closing or self._generation != self._applied_generation
                generation = None if closing else self._generation
                if not lifecycle:
                    request, self._pending = self._pending, None
                    now = self._clock()
                    if not math.isfinite(now) or not request.timestamp <= now <= request.expires_at:
                        self.discarded["expired_pending"] += 1
                        continue
            if lifecycle:
                error = ""
                try:
                    if self._on_generation is not None:
                        self._on_generation(generation)
                except Exception as exc:
                    error = f"{type(exc).__name__}: {exc}"
                with self._condition:
                    self._applied_generation = generation
                    self._lifecycle_error = error
                    if error:
                        self.lifecycle_errors.append((generation, error))
                if closing:
                    return
                continue
            try:
                if self._lifecycle_error:
                    raise RuntimeError(self._lifecycle_error)
                result = InferenceResult(
                    request.generation,
                    request.timestamp,
                    request.expires_at,
                    value=self._infer(request.payload),
                )
            except Exception as exc:
                result = InferenceResult(
                    request.generation,
                    request.timestamp,
                    request.expires_at,
                    error=f"{type(exc).__name__}: {exc}",
                )
            with self._condition:
                self.completed_count += 1
                now = self._clock()
                if self._closed or request.generation != self._generation:
                    self.discarded["late_generation"] += 1
                elif not math.isfinite(now) or not request.timestamp <= now <= request.expires_at:
                    self.discarded["expired_result"] += 1
                else:
                    self._result = result

    def poll(self, now=None):
        """Consume the latest result only if its generation and deadline remain valid."""
        now = self._clock() if now is None else now
        with self._condition:
            result, self._result = self._result, None
            if result is None:
                return None
            if (
                not math.isfinite(now)
                or result.generation != self._generation
                or not result.timestamp <= now <= result.expires_at
            ):
                self.discarded["expired_poll"] += 1
                return None
            return result

    def close(self, timeout=0.1):
        """Request shutdown; return False if an active callable exceeds the timeout."""
        with self._condition:
            self._closed = True
            self._pending = self._result = None
            self._condition.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()


class AsyncPolicyAdapter:
    """Nonblocking PolicyBank interface with worker-owned lifecycle and history.

    Construct the resident bank before this adapter. The supervisor may call
    ``activate``, ``act`` and ``deactivate`` from its own loop; all bank mutations
    occur in the single inference thread. Snapshots contain copied, read-only
    arrays. Action deadlines use the provided monotonic clock, and ``None`` means
    no result is currently available. The supervisor must bound that wait.
    """

    def __init__(self, backend, *, clock=time.monotonic, result_ttl_s=0.25):
        """Wrap an already constructed policy bank without loading any models."""
        if not math.isfinite(result_ttl_s) or result_ttl_s <= 0:
            raise ValueError("Result TTL must be finite and positive")
        self.backend = backend
        self.clock, self.result_ttl_s = clock, result_ttl_s
        self.active = None
        self.generation = 0
        self._closed = False
        self._backend_skill = None
        self._backend_generation = -1
        self._lock = threading.RLock()
        self.worker = LatestInferenceWorker(
            self._infer, clock=clock, on_generation=self._apply_generation,
        )

    def _apply_generation(self, generation):
        with self._lock:
            if generation is not None and generation != self.generation:
                return
            skill = None if generation is None else self.active
        if self._backend_skill is not None:
            self.backend.deactivate()
            self._backend_skill = None
        if skill is not None:
            self.backend.activate(skill)
            self._backend_skill = skill
        self._backend_generation = generation

    def _infer(self, payload):
        generation, skill, q, images = payload
        if self._backend_generation != generation or self._backend_skill != skill:
            raise RuntimeError("Policy generation is not active")
        return _finite_vector(self.backend.act(skill, q, images), 17)

    def activate(self, skill):
        """Start a new policy instance without waiting for old inference to finish."""
        with self._lock:
            if self._closed or skill not in ("pick", "place"):
                raise ValueError("An open adapter and pick/place skill are required")
            self.active = skill
            self.generation += 1
            self.worker.set_generation(self.generation)

    def deactivate(self):
        """Invalidate output immediately and serialize backend cleanup afterward."""
        with self._lock:
            if self._closed:
                return
            self.active = None
            self.generation += 1
            self.worker.set_generation(self.generation)

    def act(self, skill, q, images):
        """Queue an isolated observation and consume only a fresh current result."""
        with self._lock:
            if self._closed or self.active != skill:
                raise RuntimeError("Call activate before requesting this skill")
            now = self.clock()
            if not math.isfinite(now):
                raise ValueError("Inference clock must be finite")
            result = self.worker.poll(now)
            if result is not None and result.error:
                raise RuntimeError("Asynchronous policy inference failed: " + result.error)
            snapshot_q = _finite_vector(q, 17)
            snapshot_q.setflags(write=False)
            snapshot_images = {}
            for name, value in images.items():
                image = np.array(value, copy=True)
                if not np.isfinite(image).all():
                    raise ValueError("Inference images must be finite")
                image.setflags(write=False)
                snapshot_images[name] = image
            request = InferenceRequest(
                self.generation, now, now + self.result_ttl_s,
                (self.generation, skill, snapshot_q, MappingProxyType(snapshot_images)),
            )
            if not self.worker.submit(request, now):
                raise RuntimeError("Inference request was rejected")
            return None if result is None else _finite_vector(result.value, 17)

    def close(self, timeout=0.1):
        """Invalidate frontend use and request serialized backend shutdown."""
        with self._lock:
            self._closed = True
            self.active = None
        return self.worker.close(timeout)


class MemorySink:
    """Bounded telemetry only. There is deliberately no transport callback."""

    physical_commands = 0

    def __init__(self, max_samples=10000):
        """Retain at most max_samples telemetry records in memory."""
        if max_samples <= 0:
            raise ValueError("Memory sink size must be positive")
        self.samples = deque(maxlen=max_samples)
        self.total_samples = 0

    def write(self, now, joints):
        """Append a copied read-only command; no IO side effect occurs."""
        value = _finite_vector(joints, 17)
        value.setflags(write=False)
        self.samples.append((now, value))
        self.total_samples += 1


UPPER_BODY_INDICES = np.array([0, 1, 2, *range(15, 29)])
UPPER_BODY_INDICES.setflags(write=False)


def map17_to31(joints, reference):
    """Return joint values and ownership mask, retaining all unowned axes."""
    result = _finite_vector(reference, 31)
    result[UPPER_BODY_INDICES] = _finite_vector(joints, 17)
    mask = np.zeros(31, dtype=bool)
    mask[UPPER_BODY_INDICES] = True
    return result, mask


class CommandExecutor:
    """Independent 100 Hz target limiter with latched, bounded braking.

    A stop or expired goal prevents same-generation movement from resuming.
    A new generation may move only after braking finishes. ``stop`` ignores the
    supplied goal pose: selection of a subsequent load-preserving posture is the
    supervisor's responsibility. A missed command timer cannot be reconstructed;
    a gap latches braking and emits one bounded step, never retroactive samples.
    """

    def __init__(
        self,
        limits,
        initial_q,
        start_time=0.0,
        rate_hz=100,
        max_velocity=0.5,
        max_acceleration=1.0,
        sink=None,
        max_step_s=0.05,
    ):
        """Initialize bounded command motion from a finite pose and monotonic clock."""
        if (
            not np.isfinite([start_time, rate_hz, max_step_s]).all()
            or rate_hz <= 0
            or not 1 / rate_hz <= max_step_s <= 0.25
        ):
            raise ValueError("Invalid command clock or rate")
        if sink is not None and type(sink) is not MemorySink:
            raise TypeError("This offline executor accepts only MemorySink")
        self.limiter = CommandLimiter(
            np.array(limits, dtype=float, copy=True), max_velocity, max_acceleration
        )
        self.limiter.reset(initial_q)
        self.period = 1 / rate_hz
        self.max_step_s = max_step_s
        self.sink = sink if sink is not None else MemorySink()
        self._last_time = start_time
        self._last_goal_time = -math.inf
        self._goal = None
        self._braking = False
        self._halted_generation = -1
        self._lock = threading.RLock()
        self.generation = -1
        self.state = "HOLD"
        self.last_reason = "initial_hold"
        self.brake_target = self.limiter.q.copy()
        self.rejected_goals = Counter()
        self.accepted_goals = 0

    @property
    def q(self):
        """Return the latest commanded joints as an isolated copy."""
        with self._lock:
            return self.limiter.q.copy()

    @property
    def command_q(self):
        """Return commanded joints for attaching to a SensorFrame."""
        return self.q

    @property
    def velocity(self):
        """Return commanded joint velocity, not measured robot velocity."""
        with self._lock:
            return self.limiter.velocity.copy()

    @property
    def stopped(self):
        """Report whether commanded velocity is zero within numerical tolerance."""
        with self._lock:
            return bool(np.max(np.abs(self.limiter.velocity)) < 1e-9)

    def _brake(self, reason):
        if not self._braking:
            velocity = self.limiter.velocity
            self.brake_target = np.clip(
                self.limiter.q + velocity * np.abs(velocity) / (2 * self.limiter.max_acceleration),
                self.limiter.limits[:, 0],
                self.limiter.limits[:, 1],
            )
        self._braking = True
        self._goal = None
        self._halted_generation = max(self._halted_generation, self.generation)
        self.state = "HOLD" if self.stopped else "BRAKING"
        self.last_reason = reason

    def submit(self, goal: JointGoal, now):
        """Accept a fresh goal or stop request without executing a command tick."""
        with self._lock:
            if math.isfinite(now) and self._goal is not None and now > self._goal.expires_at:
                self._brake("goal_expired")
            reason = ""
            if (
                not np.isfinite([now, goal.timestamp, goal.expires_at]).all()
                or not goal.timestamp <= now <= goal.expires_at
                or now < self._last_time
            ):
                reason = "invalid_timestamp"
            elif (
                not isinstance(goal.generation, (int, np.integer))
                or isinstance(goal.generation, bool)
                or goal.generation < 0
            ):
                reason = "invalid_generation"
            elif goal.generation < self.generation:
                reason = "old_generation"
            elif goal.generation == self.generation and goal.timestamp <= self._last_goal_time:
                reason = "old_timestamp"
            elif not goal.stop and goal.generation <= self._halted_generation:
                reason = "halted_generation"
            elif not goal.stop and self._braking and not self.stopped:
                reason = "braking"
            elif not isinstance(goal.source, str) or not goal.source:
                reason = "invalid_source"
            try:
                joints = _finite_vector(goal.joints, 17)
            except (TypeError, ValueError):
                reason = reason or "invalid_joints"
            if reason:
                self.rejected_goals[reason] += 1
                return False
            self.generation = int(goal.generation)
            self._last_goal_time = goal.timestamp
            self.accepted_goals += 1
            if goal.stop:
                self._brake("stop_requested")
            else:
                self._goal = JointGoal(goal.timestamp, goal.expires_at, goal.generation, joints, goal.source)
                self._braking = False
                self.state = "TRACKING"
                self.last_reason = goal.source
            return True

    def step(self, now):
        """Advance one independent command tick and apply deadline braking."""
        with self._lock:
            if not math.isfinite(now) or now < self._last_time:
                raise ValueError("Command clock must be finite and monotonic")
            dt = now - self._last_time
            if dt == 0:
                return self.q
            if dt > self.max_step_s:
                self._brake("control_clock_gap")
                dt = self.period
            elif self._goal is not None and now > self._goal.expires_at:
                self._brake("goal_expired")
            if self._braking:
                velocity = self.limiter.velocity
                next_velocity = np.sign(velocity) * np.maximum(
                    np.abs(velocity) - self.limiter.max_acceleration * dt,
                    0,
                )
                target = self.limiter.q + next_velocity * dt
            else:
                target = self.limiter.q if self._goal is None else self._goal.joints
            command = self.limiter.step(target, dt)
            self._last_time = now
            if self._braking and self.stopped:
                self.state = "HOLD"
            self.sink.write(now, command)
            return command

    def run(self, stop_event, *, clock=time.monotonic):
        """Best-effort independent CPU timer; initialize start_time using clock."""
        deadline = clock()
        while not stop_event.is_set():
            now = clock()
            self.step(now)
            deadline = max(deadline + self.period, now)
            stop_event.wait(max(0, deadline - clock()))
