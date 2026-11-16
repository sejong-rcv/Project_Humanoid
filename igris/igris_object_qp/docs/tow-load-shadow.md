# Offline TOW3 load-increment shadow review

This is an offline decision filter with **no actuator output or command authority**.
It does not change QP, publishers, gains, DDS, READY, hold, or relative tracking.
Its purpose is to preserve load-supporting tracking error while examining whether
an additional recorded reference increment aligns with already excessive observed
load. All bands and freshness cutoffs are explicit exploratory scenarios, **not
safe ratings**. Neither unit tests nor replay demonstrate physical torque reduction.

## Scalar rule

`assess_increment` in `src/igris_object_qp/tow_load_shadow.py` takes previous
reference, candidate reference, measured position, estimated torque, positive gain,
an `ExploratoryBand(onset, full)`, and explicit freshness, mode, validity and
coupling metadata. It returns candidate/proposed deltas, proposed reference, scale,
reason, eligibility, unknown status, and the observed-load label.

* Zero increment preserves the prior reference exactly, including large nonzero
  support error above the band: `high_load_hold_not_relieved`. No relief is claimed.
* At or below onset, valid increments pass exactly, including load-building motion.
* Above onset, `kp * candidate_delta` is only a local nominal direction proxy.
  For aligned worsening increments, scale is `(full - abs(tau_est))/(full - onset)`
  between onset/full, and zero at/above full. Only the increment is scaled.
* Same-sign unloading passes unchanged. Crossing/touching zero position error,
  or an opposing nominal step as large as the measured torque magnitude, is
  explicitly ambiguous. The latter is an overshoot guard, not a prediction of
  resulting physical torque. Torque/error sign disagreement is also unassessed.
* Missing, stale, invalid/nonfinite values, nonpositive gain, unsupported signs or
  mappings, unknown modes and coupled PJS are unassessed. A finite candidate
  remains unchanged; pass-through is **not** an assertion of safety. Invalid
  numbers appear as JSON null, never as invented zero torque.

Serial indices 15..19 and 22..26 are provisional scalar proxies only. Coupled
wrists 20,21,27,28 cannot be enabled by scalar metadata; joint and motor load
observations remain separate. No motor transform is invented. No error clipping,
retreat, gain reduction, or automatic rising-load baseline is implemented.

## Replay by recorder reception order

`scripts/analyze_tow_load_shadow.py` understands `igris-observation-jsonl` schema
version 1. It streams raw input and retains compact records for selected serial
axes and wrist observations. Every LowCmd interval uses its **previous recorded
reference** and current recorded candidate. Proposed outputs are never fed back
into later intervals using frozen measured positions/torques.

The join selects the newest LowState host reception **strictly before the previous
LowCmd host reception**, therefore also before the current command. There is no
fallback to a state between the two commands. Freshness is measured at current
command reception. Each decision reports both reception gaps, command interval,
chosen source lines/timestamps, and latest state strictly before the current
command (diagnostic only). This deliberately conservative selection can exclude
intervals where a less conservative join would have found a state.

This is **recorder-observer reception-order causality only**. It does not prove
causality relative to producer publication or hardware application: a command may
already have been published or applied before its reception at the recorder.
The `causal_fresh_interval` count refers only to this observer ordering and the
supplied freshness cutoff.

Cross-stream file interleaving is supported. Nonincreasing reception timestamps
within LowState, LowCmd, or RobotState, inconsistent write/reception timestamps,
and unknown schemas abort with a line-numbered error and exit 2. They are not
silently sorted into a fabricated chronology. Equal state/command reception times
are never selected at that boundary. Source clocks are not hardware apply times.

Normal schema-version-1 `health` records, including the closing trailer, are
accepted and counted separately. `recorder_health_records` preserves every source
line number and full health record in the summary, including written, dropped,
capture/serialization/write/flush error counters and the recorded `closed` flag.
Counters are neither reset nor summed across records. Nonzero loss/error counters
remain evidence of incomplete or impaired recording even when review completes;
an absent health record (for example in a bounded prefix) is an empty list, not a
zero-error assertion. Malformed health payloads and unknown schemas still abort.

Only `lowcmd_in` is reviewed. Its frame ID and local-frame flag are reported;
neither proves publication, ownership or application. Missing/changing frame IDs,
unknown coordinate/index mapping, missing command fields, changes in kp/kd/dq/tau,
and nonzero/unknown joint or motor status bits exclude an interval's scalar
assessment. A first command has no prior reference and is counted unassessed.
Observed RobotState is diagnostic; WALK_LOW or a stream name does not establish
normal TOW3 tracking. Default review mode is `unknown`. Explicitly choosing
`assumed_tow3_command_review` enables a hypothetical review, never verified TOW-only
statistics. Non-TOW review passes through without assessment.

## Run and verify

Use the existing interpreter; no installation or live stack is needed. The CLI
loads the owned pure file directly to avoid package/control dependencies,
independently of whether a checkout's package initializer is eager or lazy.
Replace the uppercase paths below with the assigned worktree and
original recording. The example 10/20 Nm and 100 ms are arbitrary exploratory
scenario inputs, not recommendations, certified limits, or values learned from
the recording's peak.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WORKTREE/src" \
  '/home/tjkim/Documents/ChatGPT/Robot Agent/igris_object_qp/.venv/bin/python' -P -B \
  "$WORKTREE/scripts/analyze_tow_load_shadow.py" "$RECORDING" \
  --output-dir /tmp/tow-load-shadow-new-review \
  --indices 17 24 --exploratory-onset-nm 10 --exploratory-full-nm 20 \
  --max-state-age-ms 100 --mode-review assumed_tow3_command_review \
  --max-records 12000

PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$WORKTREE/src" \
  '/home/tjkim/Documents/ChatGPT/Robot Agent/igris_object_qp/.venv/bin/python' -P -B \
  -m pytest -q -p no:cacheprovider "$WORKTREE/tests/test_tow_load_shadow.py"
```

Output directory must not exist; its parent must exist. `summary.json` and one
`decisions.jsonl` row per recorded command are written exclusively. Stdout is the
same JSON summary. Summary provenance includes input path, consumed-byte SHA-256,
whole-file versus bounded-prefix hash scope, stream counts, options and source
hashes. Omit `--max-records` to process the entire input. No huge raw dump is made.

Denominators include all selected-axis command decisions, including the first
command, unmatched, stale, invalid, unknown, mode and ownership exclusions.
Reason counts partition decisions; timing counts independently partition commands
and can overlap validity exclusions. Raw finite load observation counts/peaks
include otherwise excluded telemetry and are separated by joint versus motor;
they are not assessed-command counts. These outputs report classifications, not
counterfactual trajectories, actuator torque predictions, hard torque caps or
physical improvement.

Any later live proposal requires a separate design and authorization covering
verified mode/ownership, live-state acknowledgement, clutch behavior, acceleration
and reference continuity, stopping/recovery, and validated motor coupling/signs.
None of those mechanisms is implemented here.

## Optional live prepublication observation (future start only)

The companion `tow_load_live.py` adds observation, not intervention. It is OFF
unless `IGRIS_TOW_LOAD_LOG` is set when a future operator session starts. No
running process is patched, restarted, attached to, or given new authority by
these changes. Installation of this worktree and its matching modified core for
a future start is a separate operator action; the active GUI/controller remains
untouched. Do not copy unrelated dirty READY files into this worktree.

For a future start, set `IGRIS_TOW_LOAD_LOG` to a new absolute JSONL filename in
an existing directory, then use the normal operator launch procedure. The file
is opened exclusively on the writer thread; an existing file is never replaced.
The variable enables logging for `ready_tow3_trial`, including READY and
transition commands, which are labelled unassessed. Other entry points can
explicitly attach a `LiveLoadObserver` with `motion.set_load_observer(sink)`;
commands without the scoped TOW3 provenance remain unassessed.

Optional configuration (these are variable names, not calibrated values):

* `IGRIS_TOW_LOAD_QUEUE`: bounded capacity, default 256, accepted range 1..65536.
* `IGRIS_TOW_LOAD_ONSET_NM`, `IGRIS_TOW_LOAD_FULL_NM`, and
  `IGRIS_TOW_LOAD_MAX_AGE_S`: all three must be supplied to request assessment.
  They require finite `0 <= onset < full` and positive maximum state age. With
  none supplied, only observation runs. Partial/invalid configuration disables
  the observer, records `motion.load_observation_setup_error`, and emits a
  setup diagnostic; it does not stop motion. Bands are exploratory scenarios,
  never inferred safe torque limits.

For example, an operator may export `IGRIS_TOW_LOAD_LOG=/absolute/new-file.jsonl`
before a future ordinary start. Assessment deliberately has no default band.
Do not restart the current controller to enable this feature.

### Capture and authority contract

The pinned core `Motion._stream` still performs every existing safety/gain check,
composes its final command once, and publishes that same object. When enabled,
it copies the exact final `q/dq/tau/kp/kd/kinematic_modes` before calling
`backend.publish`. These are the command values passed to the backend, before
the DDS binding's float32 serialization; they are not web-reported gains and
are not a wire capture or proof of hardware application. The core takes no
observer result as a command, gain, validity gate, authority grant, or target.
Local backend publication success/failure is appended after the call returns or
raises, before the detached record is offered to the queue. Publication errors
retain their original propagation and safety behavior. The last-publication
clock is sampled immediately after publish as before, before observer enqueue.

The optional raw snapshot is extracted from the same LowState object and receive
time captured by the existing control snapshot under its existing lock; no
second/latest-state lookup is made. Joint and motor `q`, `dq`, `tau_est`,
temperature and status are separate. Missing values remain null, including
joint temperature if absent from the DDS type. Stale data remain visible with
their age. Joint temperature is opt-in only in the live snapshot; the existing
passive recorder retains its original joint fields even when live observation
is enabled. Stale data do not acquire invented freshness. The original control
snapshot, web-gain checks and stale-state policy are unchanged.

`send_handover_target` supplies scoped source context for each existing send:
source mode, planning time, input reception time/freshness, status, and explicit
normal-TOW3 status. Only an actual continuous TOW3 bridge with validated stream
samples, fresh input, TRACKING status and no hold/READY/reanchor/return qualifies.
Context clears on success, stop, projection and exceptions. READY, QP, pauses,
blends, stale input and unknown callers never inherit TOW3 context. Actual core
owned-axis indices and LOW/WALK_LOW mode accompany the record. LOW sessions with
unknown/other-writer state are excluded; WALK_LOW still requires explicit arm
ownership and matching control/robot mode, not an inference from the stream name.

Assessment runs only on the writer thread, initially only for shoulder yaw 17/24.
All arm axes 15..28 are labelled; wrists 20,21,27,28 always remain
`coupled_pjs_unassessed`. Assessment requires consecutive observed successful
publications, normal TOW3 on both sides, known ownership, unchanged command
terms/modes, known zero joint and motor statuses, and fresh raw DDS state.
The previous reference is always the previous actual command, never a shadow
proposal. Constant support-producing references and same-sign unloading preserve
their original values. A sequence gap, first sample, failed publication, source
transition, missing field or unsupported mapping is explicitly unassessed.

### Output and failure semantics

JSONL schema `igris-tow-load-live`, version 1, has these record types:

* `metadata`: units, pure-shadow SHA-256, queue capacity, assessed axes, explicit
  band/age settings and command/assessment semantics.
* `publication`: monotonic `sequence`, `prepublication_monotonic_ns`, full final
  `command`, `context`, `owned_axes`, `active_mode`, `robot_mode`, `other_writer`,
  cumulative `observer_errors`, `raw_state` and `publication` outcome.
  `raw_state` contains source header, host callback receive time in nanoseconds,
  accepted receive time and snapshot time in monotonic seconds, snapshot and
  prepublication ages, and separate indexed joint/motor states. Callback time can
  be null for a state accepted before enabling observation. The seconds receive
  time is the transport's existing accepted-state clock, after recorder handling;
  neither timestamp is a sensor acquisition or hardware application timestamp.
  `age_at_prepublication_s`, used for assessment, uses the earlier host callback
  time when present; `accepted_age_at_prepublication_s` separately retains the
  existing transport clock age. Before the first callback with observation enabled,
  the accepted-state age is used and the missing callback timestamp stays null.
  Nonfinite JSON values become null. `publication.success` means local backend
  return without error/explicit false only. If requested, `assessment` contains
  per-axis pure shadow fields; an `assessment_error` records worker faults.
* `health`: cumulative enqueued/written, full/contention/closed drop counters,
  assessment/I/O/core observer errors, last error, pending count, closed status
  and worker completion status. Sequence numbers advance even on capture/drop
  failures; gaps must not be joined as adjacent command intervals.

Enqueue uses a bounded deque and a nonblocking lock attempt. It never waits for
space or the consumer lock. Only the worker opens, serializes, assesses, writes
and flushes. Every publication is followed by a health record. Errors that make
the log itself unwritable remain in `motion.load_observation_health` and emit a
worker-side stderr diagnostic. Counters are diagnostic snapshots, not an atomic
cross-thread transaction. Ordinary exceptions in extraction/capture/callback are
isolated and counted; KeyboardInterrupt, SystemExit and GeneratorExit propagate,
including during provenance capture and teardown. This API expects a trusted nonblocking sink;
arbitrary user callbacks that block cannot be made hard real time by Python.

Teardown detaches observation and requests a drain without waiting on the motion
thread. The daemon worker emits a final `closed: true` health trailer after its
queue is written. An absent trailer, process exit before drain, disk failure or
nonzero loss/error counter means incomplete recording. There is no fsync or
crash-durability guarantee. `sink.close(timeout=...)` can wait outside the motion
path when appropriate; the integrated motion path never waits for disk shutdown.

### Copy provenance and CPU validation

Base application HEAD: `1cbfdcad7ba4d34692f22d3b1feed3750c01f1b6`.
Core gitlink and locally cloned core HEAD:
`f99dfbe6a99cf0dc0461907dd203f88c4cae2104`. The empty bridge submodule was
populated by a local `git clone --no-hardlinks --no-checkout` from the original
core repository, then detached at that exact pin. No network, install, sync,
commit, push or modifications to the original source were performed.

The four explicitly authorized untracked offline inputs were copied with
`apply_patch` from the original source and verified byte-for-byte before adding
this live-observation section. The pure module, tests and replay script remain
byte-identical. Original SHA-256 values:

* `src/igris_object_qp/tow_load_shadow.py`:
  `4a12b52722ba207d022b612fb243c34170ff176bdb4dc9869b91554e135700e1`
* `tests/test_tow_load_shadow.py`:
  `535c34a83431b1db7949d74cfa0a5d3f1437ce856729d1d3245eee69664386f2`
* `scripts/analyze_tow_load_shadow.py`:
  `ee37c836f393d1dbe936fe7fff0f1b6d029d025d442dca52efbaee887ab30b5d`
* Original `docs/tow-load-shadow.md` before this append:
  `2bb1cbb831bc1dbff430efe1cecb1c288d62866173eda1d270e18263dbe0e266`

Use the original `.venv/bin/python` with `PYTHONDONTWRITEBYTECODE=1`, `-B -P`,
and `PYTHONPATH="$WORKTREE/src:$WORKTREE/modules/igris_core"`; pass
`-p no:cacheprovider` to pytest. This ensures imports use the isolated tree/core
without touching the original source. Tests use only pure functions and fake
backends, never a live or simulated robot.

The pre-review synthetic CPU benchmark on Python 3.13.12/Linux x86-64 used 1,000
warmup calls, then 20,000 enqueue samples per path: available queue median
0.270 us, p99 0.440 us, max 14.650 us; full queue median 0.260 us, p99 0.510 us,
max 19.410 us; contended lock median 0.210 us, p99 0.450 us, max 5.860 us.
With 10,000 samples containing all 31 joint and 31 motor states, detached
capture plus outcome/enqueue cost median 128.250 us, p99 227.000 us, max
1693.224 us. Including raw field extraction cost median 189.679 us,
p99 321.870 us, max 3279.069 us. Queue cleanup was outside each timed interval;
full/contention drops (21,000 each including warmup) were deliberately exercised.
The writer was absent for this microbenchmark. These numbers exclude DDS,
control validation/composition, disk/GIL contention and scheduler delays. They
are not a 100 Hz deadline, hard-real-time, hardware safety or torque guarantee.

Final focused verification command (run from the isolated worktree):

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src:$PWD/modules/igris_core" \
  '/home/tjkim/Documents/ChatGPT/Robot Agent/igris_object_qp/.venv/bin/python' -B -P \
  -m pytest -q -p no:cacheprovider \
  modules/igris_core/tests/test_load_observation.py \
  tests/test_tow_load_live.py tests/test_tow3_continuous.py \
  tests/test_tow_load_shadow.py tests/test_hoist_session.py \
  tests/test_ready_tow3_session.py tests/test_hoist_command_contract.py \
  tests/test_hoist_core_integration.py \
  modules/igris_core/tests/test_sender_gap.py \
  modules/igris_core/tests/test_gain_transition.py \
  modules/igris_core/tests/test_start_tolerance.py \
  modules/igris_core/tests/test_recording.py
```

The checks cover exact enabled/disabled command/gain/trace/cadence/authority
identity, unchanged reference/tracker state, raw/missing/stale fields, callback
age despite recorder delay, explicit source transitions and unknown ownership,
support holds and unloading, observer/capture exceptions, queue full/contention,
publish failure propagation, worker-only assessment/I/O, output health and
exclusive-create disk failure. `git diff --check` is also run in both repositories.

After the interrupt/legacy-recorder correction, this command passed 192 tests
(179 focused cases plus 13 existing recorder cases), zero failures, in 2.43 s.
Added regressions preserve KeyboardInterrupt/SystemExit/GeneratorExit through
capture, callback, raw snapshot, provenance and teardown, preserve the original
logged publication interruption, and verify the legacy recorder joint schema
with observation OFF and ON. Ordinary RuntimeError failures remain isolated.
No new benchmark or live/sim execution was performed for this correction.
