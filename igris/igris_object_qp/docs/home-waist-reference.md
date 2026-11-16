# HOME waist reference — explicit opt-in only

The operator WALK_LOW path does **not** apply a stored HOME waist reference.
Waist roll/pitch differences, a missing cache, or an invalid cache do not block
arm attachment. No HOME roll/pitch target is substituted into outgoing LowCmd.
The existing LowCmd composition and left joystick yaw control remain unchanged;
QP, PD gains, manufacturer HOME/mode requirements and detach behavior are not
changed. This is not a promise that the manufacturer will ignore non-arm fields.

The optional Core `set_home_waist_reference` API and previous recordings remain
available for explicitly opted-in experiments. Its guards are not relaxed. The
operator worker no longer invokes it or requires a new HOME capture. Updating
the cache cannot implicitly opt a subsequent operator session into waist hold.

## Capturing and explicitly using the reference

The explicit console `Initialize + Torque ON + HOME`, the legacy HOME preset,
and HOME preparation routes capture `joint_q[1:3]` after confirmed HOME, before
LOW/WALK STANDBY. The two values are **measured joint-space angles at confirmed
HOME**, not an invented zero pose or motor-space `command_q` relabelled as PJS.
Capture requires fresh REAL, completed HOME in `HIGH_MOTION_STANDBY`, initialized
torque-ON motors, E-stop clear, and LowState age <= 250 ms. A failed capture
does not overwrite an existing reference.

The reference is saved to `artifacts/operator_events/home_waist_reference.json`
(or the selected operator-events root). It includes schema, PJS frame, axis
names, source, timestamp, and robot namespace/domain/status endpoint identity.
It survives GUI/session restarts; a successful new HOME capture replaces it.
Ordinary operator WALK_LOW sessions neither load nor copy it.
After robot calibration/encoder-zero changes, explicitly recapture HOME.

An explicitly opted-in library caller must supply a matching reference and must
not capture the current WALK_LOW pose as HOME. This requirement does not apply
to the operator attachment path. No capture or robot motion was performed by
this code change itself.

Only for that explicitly opted-in motion, measured waist angles must be close to the stored
reference. The existing per-axis `fixed_axis_drift_limit_rad`/override is used
as the entry tolerance (default 0.05 rad). This check runs before and after
warmup and again after publisher acquisition, before any command publication.
A mismatch reports `HOME waist entry mismatch`; no automatic interpolation or
snap from a collapsed posture is added. Restore the posture using the existing
manufacturer procedure before attaching.

During an explicitly opted-in session the reference is immutable; measured sag, READY,
TOW3/QP switches and arm HOLD must not recapture it. The held axes participate
in existing joint/safe-set checks but cannot be retargeted by ordinary arm/yaw
servo callers. Gains and stop/detach behavior remain unchanged. Other library
callers and the hoist motion path retain their previous contract unless they
explicitly opt into the new WALK_LOW-only latch. No running controller was
restarted or patched.

## User-provided motor torque references

`motor_torque_reference.py` stores the user's 2026-09-23 table using zero-based
DDS motor indices; the supplied labels were one-based. This is diagnostic data,
not an enabled torque cap, derating rule, or certified continuous rating.

- #4/#7/#10/#13: 150 N·m; #5/#11: 120 N·m.
- #8/#9/#14/#15: 90 N·m.
- #1/#2/#3/#6/#12/#16–19/#23–26: 60 N·m.
- #20–22/#27–29: 8 N·m; #30/#31: 7 N·m.

Compare these only with **motor** torque estimates. Waist Left/Right are parallel
motors, not independent pitch/roll torque axes. Wrist Front/Back and ankle
Out/In likewise require their coupling transforms before joint-torque claims.
For example, recorded right wrist yaw DDS index 26 is #27: 8.568 N·m is 107.1%
of the user-provided 8 N·m reference. Neither this ratio nor the fixed HOME
reference proves that loads will decrease, grip force will be preserved, or
future motor faults will be prevented. Continuous/peak duration semantics were
not provided and remain unspecified.

Verification is CPU FakeBackend/unit testing only. Real hardware, manufacturer
final-command application, gait stability and force behavior remain untested.
