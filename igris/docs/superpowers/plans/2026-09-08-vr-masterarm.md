# Fixed-hand VR masterarm implementation plan

Goal: operate only the 14 arm axes in WALK_LOW, with fixed hands pressing the sides of a box.
Reuse the existing cuRobo solver, retargeting, monitor and command contract. Leave the sim
runner defaults unchanged. User authorized implementation and delegated tuning decisions.

- [x] Preserve the relative hand displacement while scaling common travel; preserve hand
  separation at reach limits. Test translation, squeeze and infeasible width independently.
- [x] Consume the current Unity pose-only schema and both grip triggers. Require a released
  frame before enabling; loss, STOP, tracking jump and mode changes require release/repress.
- [x] Match masterarm arm-only soft PD through the official native SDK. Keep PJS because IK
  produces wrist roll/pitch: the controller JointManager owns jointCommand2Motor and safe sets.
  Do not relabel joint angles as MS front/back angles. No HandCmd, services or WalkTwist.
- [x] Add a real VR entrypoint with explicit endpoints, manual robot mode selection, measured
  locked posture and orientation-aware hold. Test without a robot; test native SDK message
  round trips in a separate DDS domain with loopback only.
- [x] Inspect cyclo_control arm retargeting. Adopt bimanual separation priority now. Do not
  synthesize shoulder/elbow observations absent from the current Quest stream. Record the
  upstream prerequisites for elbow tasks rather than quietly claiming body tracking exists.
- [x] Run targeted CPU/GPU and local transport regressions, document exact launch sequence
  and limitations. Do not move hardware, change firmware, or modify existing user work.

Final verification: targeted CPU/GPU/transport/sim regression run: 92 passed, 3 native-only
skipped, 26 subtests passed. Native SDK container run: all 5 passed (including the 3 skipped
on the host). CLI help and git diff --check passed. Earlier broader run: 138 passed,
2 skipped, 42 subtests. No physical robot or box contact test was performed.

Runbook: `igris/docs/vr_fixed_hands.md`. Shoulder/elbow tracking deferred until the Unity
producer supplies real observations. Relative IK vector gate is 2 cm; default fixed-base
retarget frame ignores live HMD translation.

User scope correction: general HMD/controller teleoperation is primary. Added default-OFF
`--preserve-relative` mode, grouping relative scaling, pair reach correction and 2 cm IK
relative error gate. Independent mode retains per-hand reach and pose checks. Cyclo source
review confirms weighted elbow tasks and limb-length retargeting, not a rigid pair equality.

Body producer discovered in robotis_applications Vuer sg2 path. Added arms v1 contract,
clutched limb-direction retarget, optional cuRobo elbow cost and off/elbow/arm CLI modes.
Publisher adaptation request: igris/docs/vr_publisher_arm_tracking_request.md.
Initial body+monitor+transport validation: 35 passed, 19 subtests; shared IK/config/retarget regression: 79 passed + 3 subtests, one existing 11ms timing test failed.
Alternating HEAD/current-off probe: HEAD p95 10.895/11.298/11.844 ms, current 10.410/10.734/10.605 ms.
No timing threshold changes. Publisher JSON validated; actual Quest/robot testing remains external.
