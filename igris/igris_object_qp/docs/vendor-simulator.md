# Manufacturer simulator console

This is a research-only SIM connection, not the real-robot writer. The existing
real-robot operator panel stays read-only. Viser/TOW3/QP runs on the host; the
vendor ROS stack and `igris_core.Motion` run in Docker with **network none**.
Only an atomic latest-target mailbox crosses that boundary. No command DDS
publisher on the host talks to IG17.

## Start

From this repository, with the existing vendor image and local model fixture:

```bash
python3 scripts/run_vendor_sim.py --session artifacts/sim_session_01 --seconds 600
```

In another terminal:

```bash
JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
uv run python -m igris_object_qp.workflow_preview --port 8124 \
  --ready outputs/ready_pitch/REVIEW_pitch59_roll5_20260918_195223.json \
  --review-failed-ready-path --sim-session artifacts/sim_session_01
```

The session directory must be new. See `--fixture` and `--description` launcher
options if the older local manufacturer model fixture is stored elsewhere.
Add `--offline` for a GUI without a TOW3 DDS subscriber.

1. Open Viser. Green is the planned pose; blue is actual manufacturer SIM feedback.
2. Click **Enable SIM commands**. This initializes only that simulator, runs
   vendor HOME/reset, enters WALK_LOW, and attaches Core without another HOME.
3. Wait for `TRACKING` / `CATCHING_UP`, then use the existing C/A/B/QP controls.
4. **End SIM session / Joint Hold** stops this SIM sender. A new session is required
   for restart. Closing the GUI also disables sending; a crashed GUI triggers a
   stale-input hold until the bounded session deadline.

## Behavior

- Owns arms and waist yaw only. Joint values are PJS; unowned targets remain on
  the vendor input baseline and the native WALK_LOW policy controls the legs.
- Latest goals replace older goals; no queued trajectory backlog.
- Core interpolates each 20 ms segment. A shared step scale bounds its quintic
  peak speed to 0.5 rad/s; the robot may lag behind a faster green preview.
- Pause/input hold freeze the **last sent** target, not a pending distant goal.
  ARM_HOLD freezes the sent arm target while allowing waist yaw.
- Command heartbeat older than 0.5 s holds the current sent target. Fresh input
  resumes with the same bounded catch-up. A rejected QP target ends the session.
- Simulator-only minimum Core duration is 0.01 s. Research tracking guard warns
  at 0.15 rad and aborts at 0.45 rad. Scalar/wrist limits remain enabled. No real
  profile is modified. The worker rejects non-isolated network environments.

## Evidence and limits

Each session writes `samples.jsonl`, `telemetry.json`, `summary.json`, worker logs,
vendor `stack.log`, launch arguments, and exit status. Startup/service state and
Core warnings must be distinguished from actual tracking performance.

The test ROS adapter reports its last outgoing target as `command_q`; it does
not read the vendor controller's internally transformed command. The model is
the earlier vendor model fixture, not a validated RCV-hand/contact model.

The table shown in Viser is **not loaded into MuJoCo**. The saved READY path has
a known failed table-clearance check, and its review flag is for isolated SIM
inspection only. QP collision constraints are retained, but the Core SIM layer
checks limits, not continuous whole-body obstacle collision. Do not treat a
passing control-cycle test as a collision, grasp-force, or hardware certificate.

`scripts/probe_sim_workflow.py` drives the same Workflow and actual QP with
synthetic operator input through this mailbox. Its results do not establish
physical TOW3 button or live network reception.
