# Palm +Z horizontal by roll about the common grasp axis

## Current target: virtual palm +Z (supersedes physical +Z below)

Project the common physical fingertip direction in object coordinates onto
the box XY plane: `z_virtual = normalize([z_physical.x,z_physical.y,0])`.
This guarantees orthogonality to box +Z without changing either attachment.
The same soft roll task and robot-forward branch selector now act on this
virtual direction. Physical palm tilt is measured separately, not constrained
to zero. Projection norm below 1e-6 uses deterministic box +X; diagnostics
report `virtual_z_projection_degenerate` rather than normalizing noise.

CPU evidence: `outputs/virtual_palm_z_20260918/summary.json`; 600/600 accepted,
final virtual tilt 0.888 degrees, physical left/right tilt 39.055/42.423 degrees.
89 tests passed. Viser labels virtual +Z yellow, physical +Z magenta/cyan,
box +Z blue, with virtual-to-box angle displayed. No robot IO or actuation.
Existing hard constraints and relative-grasp hierarchy are unchanged.

Corrected requirement: level the fingertip direction (physical palm local +Z)
by rotating about the common palm-normal/grasp axis. Do not level the grasp
normal itself. The previous normal-leveling experiment is superseded.

## Existing QP extension

The decision stays `[14 arm velocities, width rate, object linear velocity,
object spatial angular velocity]`. Priority 1 still minimizes and locks the
bilateral attachment residual. Priority 2 adds the gravity scalar alongside
object tracking and continuity; priority 3 remains joint damping. All existing
joint-range, velocity, acceleration, braking and collision inequalities remain
in place. Downstream-managed mode retains its existing meaning; enabling this
feature does not change any limit or activate a robot backend.

For object rotation `R_Q_O`, use object +Y as the existing common grasp axis.
Compute each physical palm +Z in object axes through its attachment and the
MCP/DIP landmark palm frame; `z_O` is the normalized sum of these two vectors.
Do not assume physical palm +Z equals nominal object +X: the current fixed
hand/contact calibration rotates these axes considerably.

```
n = R_Q_O [0,1,0]
z = R_Q_O z_O
e = g_Q dot z
delta_omega = n * phidot
h = g_Q dot (n cross z)
edot_roll = h * phidot
A = [0_(qdot,widthdot,linear), h*n^T]
P = I - n*n^T
edot_reference = (z cross g_Q)^T P omega_reference
target = clip(-gain*e - edot_reference, +/- max_correction*abs(h))
min weight * || A x - target ||^2
```

Gravity is frozen for each differential solve and refreshed each update. No
heading estimate or TOW3-to-IGRIS yaw alignment enters this task. Along the
correction axis `n`, object orientation tracking uses
`P = I - n n^T` on **both** its Jacobian and target. Translation and the other
two angular components remain tracked. Optional old right-IMU angular tracking
uses the same projector if both tasks are supplied. The common object rotation
preserves the existing bilateral attachment hierarchy.

Defaults: weight 4, gain 4/s, requested correction at most 0.5 rad/s. These
are soft reference parameters, not new hard motion limits or a guarantee that
the physical palms are horizontal.

The task acts only along the permitted roll direction. Perpendicular angular
tracking remains soft, so joint/attachment constraints can still cause normal
tracking residuals; it is not a new hard fixed-normal constraint.

When `abs(h) < 0.05`, diagnostics flag degeneracy. The true scalar row is
retained, including zero. For a roll-reachable nonzero error, a bounded soft
angular reference (0.2 rad/s) around **n itself** seeds escape, selecting the
nearest horizontal roll analytically. A vertical grasp axis cannot change the
finger's elevation by roll: that case does not tilt the normal or invent an
escape axis. Unobservable/unreachable cases are reported explicitly.

## IMU and waist frames

### Forward-facing branch (2026-09-18 correction)

Horizontal alone permits backward fingertips. LiveObjectController now passes
QP-frame +X as robot forward (the existing frozen, zero-waist torso model).
For reachable roll, evaluate the two exact zeros of
`e(phi)=a cos(phi)+b sin(phi)+offset` and select the larger forward dot product.
The soft scalar target becomes `h * clip(gain*phi, +/-0.5)` and an additional
soft roll row `n dot omega = clip(gain*phi, +/-0.5)` chooses the directed branch,
including escape from an already-horizontal backward pose. This is not a hard
guarantee and uses no TOW3 yaw alignment. At tied forward scores choose the nearer
root; an unobservable or unreachable roll retains the existing fallback.
When expressing the QP in another frame, transform the robot-forward vector too.

Offline evidence: `outputs/palm_z_forward_20260918/summary.json`, 600/600 accepted,
no failed/not-run steps. Final common fingertip forward dot 0.9893, physical
left/right forward dots 0.9899/0.9828, horizontal errors 0.044/2.599 degrees.
85 CPU tests passed, including backward-horizontal escape and yaw covariance
with a co-transformed robot-forward reference. No real-robot execution.

`igris_core/igris_core/transport/base.py` copies raw
`LowState.imu_state.quaternion` into `Robot.status()["imu_quaternion"]` with
`joint_q` and `ages_s.lowstate`. Use joint positions, not motor positions.
The legacy `igris_pyroki/robot/sdk_transport.py` interprets raw quaternion as
world-from-IMU **wxyz** and uses torso-from-IMU `Ry(+90 degrees)`.
This mounting value is explicitly selected with `LEGACY_TORSO_IMU_WXYZ`;
it is a source-code contract, not a fresh physical calibration measurement.
Do not feed the old SDK's already-corrected pelvis quaternion as raw IMU.

The bundled pelvis-rooted URDF has an identity `base_link -> pelvis` joint,
then `Ry(-waist_pitch) Rx(-waist_roll) Rz(-waist_yaw)` to torso. The SDK index
order is yaw, roll, pitch. A test compares this transform to the actual URDF FK.

With `R_A_B` mapping B coordinates into A:

```
g_I = R_W_I^T [0,0,-1]
g_P = R_P_T(measured joint_q) R_T_I g_I
g_Q = R_Q_T(QP model q) R_P_T(measured joint_q)^T g_P
```

The last line matters: the current integration solves arms with the model's
frozen waist and sets output waist yaw afterwards. Express gravity in that
same virtual base, rather than mixing measured pelvis axes with a frozen torso
model. If measured and model waist match, Q=P. For post-blend output metrics,
gravity is re-expressed for that output q as well. This preserves the current
joint/FK convention. Global IMU yaw changes cancel in gravity; changing physical
waist yaw under a tilted pelvis can legitimately change torso gravity.

The adapter consumes a snapshot freshly taken for that update, not a cached
snapshot with a frozen age. It rejects missing/nonfinite/zero IMU quaternion,
missing joints and LowState age outside 0–0.5 s. Enabled QP with missing gravity
holds and requires mode rearm; RAW return stays available. WebSocket status and
RobotState ages are not used as IMU ages. No transport is opened by the adapter.

## Evidence and interpretation

`horizontal` records the primary `finger_error = g.z`, `finger_error_deg`,
`palm_z_error_deg_left_right`, `palm_z_alignment_error_deg`, `reachable_by_roll`,
and `control_quantity="palm_z_roll_about_grasp_axis"`. Object `g.n` and physical
palm-normal errors remain separate diagnostic fields, not control objectives.
It also records calibrated contact errors, degeneracy,
relative root-pose errors and scalar rate residual. `output_horizontal`
measures final transition-blended target joints as well; a joint-space blend
does not itself preserve a rigid grasp. Paused/stale ticks are not labeled as
fresh measurements. These are FK target metrics, not physical sensor measurements.

Physical palm frames use the existing MCP/DIP landmark definition with the configured
40-degree MCP pose. Contact frames include existing box-edge calibration. The
additional -40-degree contact-local-Y tilt means physical palm normals need not
be exactly parallel to object +Y. In the current aligned grasp, physical palm +Z
axes are 8.887 degrees apart. Common rigid rotation preserves this separation;
exactly coincident +Z axes would require a separate grasp-calibration change.
This task levels their shared direction and logs both residuals, preserving
the requested relative pose and existing hand geometry.

CPU tests cover finite-difference scalar linearization, global yaw invariance,
mount and waist removal, real URDF FK, orientation conflicts, bilateral and
variable-width attachment preservation, blocked correction under hard bounds,
near/exact vertical finger escape about n, vertical grasp-axis unobservability,
fixed grasp-normal invariance, physical versus nominal finger calibration,
missing gravity, and post-blend output logging.

`examples/verify_palm_horizontal.py` runs a matched 400-step, dt=20 ms, fixed
TOW3 joint-input A/B through the real IGRIS kinematics and existing collision
QP. It writes both per-step JSONL traces and a summary including failed/not-run
counts. It does not run dynamics, DDS or hardware. The initial contact alignment
still changes the requested relative pose as before; recorded relative error
is relative to the current requested attachments, not an assumed fixed entry pose.

Corrected CPU check: both branches accepted 400/400 steps. Common +Z error was
51.97 degrees initially; baseline ended at 57.66 degrees, roll leveling at 2.44 degrees.
Final physical palm +Z errors were 1.20 and 3.66 degrees (baseline 55.14 and
59.79). Grasp-normal tilt remained around 16 degrees, as intended. Maximum
relative position/orientation errors during entry were 4.69 mm / 1.08 degrees
in both branches. Peak arm speed/acceleration with leveling were 1.425 rad/s
and 38.03 rad/s^2, below the unchanged 3 rad/s and 60 rad/s^2 limits. This
single static-input run establishes a useful offline result, not arbitrary
motion performance or real-time/hardware readiness.
