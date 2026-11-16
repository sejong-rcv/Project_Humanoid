# Read-only live hand-moment monitor

This independent monitor does not import/create a `Robot`, command backend,
service client, or DDS DataWriter. It never changes modes, gains, targets,
limits, Torque ON, or the running operator GUI. It is NOT a torque limiter.

From the project root:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run python -m igris_object_qp.live_wrench \
  --dds-xml config/preview_tow3_ig17.xml \
  --namespace igris_c_IG17 --domain 0 --port 8131
```

Use the DDS XML appropriate to the currently running robot environment. No
network routes are changed. The server binds only `127.0.0.1`. Closing this
monitor terminates only its own read-only estimation child, not any controller.

## Process / rate contract

- A spawned child owns a BestEffort KeepLast(1) LowState reader and its receiver
  thread. One message supplies both the measured joint positions and joint
  estimated torques. Motor/PJS joint torques must not be interchanged.
- The child warms up its CPU-only FK/Jacobian before subscribing; no collision
  Jacobians or QP solve are run in the online estimator. It uses at most two
  available logical CPUs and a lower scheduling priority (`nice +5`) on Linux.
- Nominal calculation: 20 Hz. Only the newest received sample is processed.
  Intermediate samples are deliberately not processed; this is not packet loss.
- Child -> Viser: bounded anonymous shared-memory latest-packet slot, guarded
  with a nonblocking lock. No accumulating queue or controller dependency.
- Viser updates at most 30 Hz. Robot q, virtual TCP poses and moment vectors
  always come from the same estimation packet. This is measured q, not q*.
- Missing, stale (>250 ms by default), future-dated or failed results hide
  geometry/arrows. Rank/condition/residual flags hide the affected arrow, not
  fabricate zero torque. These are display rules only.
- Retained timing samples are capped at 6000, avoiding unbounded live-memory use.

## Meaning of the picture

The calibrated virtual-hand origin is the assumed midpoint of the two hand
contacts, using existing default `rcv_friction_clamp_frames` and
`calibrate_box_contacts` geometry. This is not a new physical calibration.

The model solves `tau_joint ≈ J_tcp.T @ [F, M]` with damped SVD, reference
length 0.1 m and damping 0.01. It does **not** subtract robot gravity, inertia,
friction or payload. The result is an apparent equivalent wrench, **not a
measured contact force/moment**. Condition >100, rank <6 or relative joint-torque
fit residual >20% marks that hand invalid; these thresholds are diagnostics,
not calibrated confidence or motor safety limits.

The arrow starts at the virtual TCP. Direction is the moment rotation axis
(right-hand rule), NOT motion direction. Length encodes moment magnitude with
a shared user-adjustable scale, capped at 30 cm for display only. Numeric Nm
values are not capped. `Mxyz` are in pelvis/base axes, not world or hand axes.
The visual pelvis height is arbitrary; no world-base tracking is present.
Rendered finger MCP 40 degrees is an assumption, not measured finger state.

## Offline paced validation (no DDS)

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run python -m igris_object_qp.live_wrench \
  --replay-npz /tmp/tow3-overload-af4d4a6f/signals.npz \
  --headless --report /tmp/wrench-performance-new.json
```

The raw recording cache has `time`, `joint[:,31,(q,dq,tau,...)]`; a sampled
analysis trace with `q_sdk_rad`/`tau_joint_Nm` is also supported. Input plays at
real wall-clock speed. Do not supply `--dds-xml` with replay.

Reports distinguish requested rate, computed/received counts, observed rate,
computation time, source-receipt-to-publication and publication-to-consumption
latencies, startup warmup, invalid samples and IPC busy events. Host receipt is
not sensor acquisition time; consumption is NOT confirmed browser render.
Offline tests do not establish hardware safety, actual force correctness or
unchanged control-loop timing on a loaded machine.

## Verified 2026-09-22

- Focused numerical/FK, spawn IPC and monitor tests: 22 passed. Run with
  `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=src IGRIS_RUN_ENDPOINT_FK=1`
  and the CPU environment above to avoid unrelated system ROS pytest plugins.
- Twelve poses spanning the recorded trace agreed with the previous offline
  damped-wrench calculation to maximum absolute difference 1.13e-6 (N / Nm).
- Full 60.4-second paced recording, headless: 1205 consumed estimates,
  19.95 Hz, calculation median 1.23 ms / p95 1.50 ms.
- 35-second paced Viser run: 699 updates, 19.94 Hz, calculation median
  1.24 ms / p95 1.75 ms; source-sample-to-consumer p95 25.46 ms, excluding
  browser rendering. Report: `artifacts/live_wrench/20260922_paced_visual.json`.
- Live LowState reception and measured-pose rendering were verified at port
  8131. The arms-down posture had condition numbers about 172 / 259, exceeding
  the diagnostic threshold; its moment arrows were correctly hidden. The
  recorded bent-arm posture displayed both arrows. No actuation was issued.
- An initial live attempt failed because this Cyclone build did not decode a
  percent-escaped space in a file URI; configuration is now passed as inline XML.
- Existing operator control latency and physical contact-wrench accuracy were
  not validated by these tests. No gain, filtering, torque cap or robot limit
  changes are included.
