# Right EE as an object-center handle

## Current center-mode correction

Only EE-center mode disables the virtual-palm leveling task (and its IMU freshness
gate). Relative orientation from captured box to input goal is decomposed as
`swing * twist_X`; the right-side local box-X twist is removed. Translation is
unchanged. This ignores input roll rather than adding a hard no-roll velocity
constraint; existing soft tracking and safety constraints still determine output.
The pure perpendicular 180-degree swing is singular for twist decomposition;
identity twist is used there. Right-contact mode retains prior behavior.
The 600-step results below predate this correction and are not new-mode evidence.

Preview selector `Object input (next QP entry)` defaults to the new comparison
mode. Selection is latched at capture; change with right B then right A.
Initial object pose and input right EE pose are retained:

- p_object_goal = p_object_capture + p_EE_now - p_EE_capture
- R_object_goal = R_EE_now R_EE_capture^T R_object_capture

Pure EE rotation does not orbit the center around the EE. Width changes do not
modify the captured reference. Width Jacobians are -axis/2 for left and +axis/2
for right; the object twist is now center twist, without the old right-anchor
conversion. Original mode remains available and unchanged by default in library.
No QP variables, collision limits, or hand attachment calibration were changed.
The same mirror posture and virtual-Z leveling tasks apply to both modes.

CPU evidence: outputs/object_input_center_20260918/summary.json. Same default
pose, synthetic gravity, 600 steps at 20 ms, constant shrink input, mirror mode.
Both 600/600 accepted. Final widths: right-contact 0.329013 m, EE-center
0.265274 m. Final minimum sphere distance approximately 0.005 m in both.
New virtual-Z error 0.950 degrees. Peak qdot 2.782 rad/s and acceleration
42.137 rad/s2 remain below the offline 3/60 caps. 79 focused tests passed.
This is one offline starting posture, not general tracking or hardware evidence.

Prior live-preview shutdown log also showed candidate_verification_failed with
hard_error=4.7674e-08 and latched HOLD. This pre-existing run failure was not
resolved or tolerance-relaxed by the input-mode change; live robustness remains
unverified and the same numerical rejection may recur.
