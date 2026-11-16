# Experimental low-priority elbow clearance

## Direct bilateral spread and read-only torque panel

Preview defaults to Both elbow spread, target 20 degrees, adjustable 0–60.
Angle means signed shoulder-to-elbow inclination from torso XZ plane (left
+Y, right -Y), NOT a shoulder joint angle. The scalar target is sine(angle)
with normalized-direction Jacobian; rate capped at 0.30/s and filtered over
0.25 s. Existing priority-1/2 tasks and hard constraints are retained.
200-step default-pose smoke accepted all steps but achieved only 1.24/0.75 deg
for a 20-deg target: slider is a preference, not guaranteed realized posture.
Trace: outputs/elbow_spread20_20260918.jsonl. No physical strength claim.

LowState panel separately displays raw joint_state and motor_state tau_est
for SDK arm indices 15:29, updated at 10 Hz even while paused. Missing/nonfinite
fields show N/A; telemetry older than 0.5 s is hidden. It represents actual
IG17 telemetry, not the virtual pose or gripping force. No automatic torque
control or new recording pipeline is enabled. Receiver/UI tests: 28 passed.

## Right-arm mirror option

Preview now defaults to `Mirror right arm`; dropdown also provides the previous
outward-clearance objective and Off. Reference is the current solved right arm,
not the raw TOW3 left arm. Normalize shoulder-to-elbow vectors and reflect right
direction across torso XZ (`[x,-y,z]`). Only the left directional Jacobian is
used in priority 3; no right-arm tracking target or hard constraint is added.
Target direction rate is capped at 0.30/s and filtered with 0.25 s time constant.
This is not exact symmetry or a promise of clearance improvement.

Evidence: outputs/elbow_mirror_20260918, both variants 600/600 accepted.
Mirror final directional error 3.406 degrees; final width remained 0.329 m,
essentially the same as outward mode. Peak qdot 2.782 rad/s and acceleration
42.137 rad/s2 stayed within offline caps. 77 focused CPU tests passed. User-pose
quality still requires interactive comparison; robot actuation remains disabled.

Enabled only by the live preview; the library default remains off.
Arm/torso collision sphere distances activate each side smoothly between
10 cm and 3 cm. A 0.25 s filter requests up to 0.04 m/s outward elbow motion
(left +Y, right -Y in the existing frozen zero-waist QP frame).
Actual motion depends on redundancy and all existing hard constraints.

Priority 3 locks attachment outputs and physical priority-2 tasks, including
object twist, leveling and width. With the optional posture task, joint
regularizer outputs are no longer locked; doing so would freeze all joints.
Priority-3 joint damping/continuity remain. No joint or collision bound is relaxed.

Evidence: `outputs/elbow_clearance_20260918/summary.json`. Both baseline and
enabled runs accepted 600/600 steps. The default-pose width-shrink probe
stalled around 0.329 m in BOTH cases: this is NOT proof of small-box improvement.
Final minimum sphere distance was approximately 0.005 m. Enabled peak velocity
2.093 rad/s and acceleration 43.082 rad/s2 were within the offline 3/60 caps.
Peak attachment residual during entry was 4.656 mm / 1.087 degrees.
Synthetic redundancy test verifies unchanged object/attachment outputs and
preservation of a blocking collision inequality. Real user-pose benefit remains
to be compared with the preview checkbox. No hardware actuation was performed.
