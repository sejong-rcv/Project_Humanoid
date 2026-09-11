# VR box evaluation

Runs the existing `run_vr_teleop` entrypoint against the vendor IGRIS simulation. These are synthetic Quest-contract inputs, not a recording of someone wearing a headset. The evaluation uses its own HOME motion and reset keyframe with WALK_STANDBY legs and raised inward-facing palms and elbows out (shoulder pitch -0.65, elbow about -1.85, shoulder roll about +/-0.48 rad); reset is followed immediately by WALK_LOW with cached vendor arm/waist hold commands; it checks the measured arm pose after entering WALK_LOW (maximum deviation 0.35 rad), and clutch calibration uses that measured pose. Every trial restarts the dedicated `igris-sim` simulation and its command bridge, enters WALK_LOW, and pauses physics when finished. Do not run alongside another operator of this simulator.

The robot retains `floating_base`; the 15 cm cube has its own free joint. Hands retain their fixed geometry and receive no HandCmd. The cube centre starts at 0.90 m height and 0.40 m horizontal radius. New runs default to HMD-yaw coupled waist/arm IK. Use `--hold-waist` to reproduce the previous hold-only protocol; the saved nine original trials used that flag and do not validate the new HMD path. WALK_LOW owns the legs in either mode. The current synthetic publisher compensates the measured base pose each frame, and generates elbow swivel with constant segment lengths. This ideal world registration uses MuJoCo odometry; it is not a feature verified on the live Quest publisher. Mass and friction are explicit trial arguments. The current unloaded diagnostic uses 0.01 kg and sliding friction 1.2; this does not validate 0.5, 1, or 2 kg transport. Two 10 cm square support surfaces leave 2.5 cm access below each cube side and have normal robot/environment collision enabled. The evaluator fails on robot/support force above 0.5 N. Existing fixed-hand meshes are enabled for cube/support contact; hand-versus-robot self-contact remains outside this added mesh contact model. Existing robot self-collision geometry remains active.

## Run

Requires the existing `igris-sim` container, built vendor workspace, cuRobo virtual environment, and ffmpeg. Container endpoints in this local setup are `172.17.0.2:5560/5561`; synthetic inputs use `127.0.0.1:5577`. The live Quest publisher on 5557 is separate.

```bash
cd /home/rcv/workspace/Project_Humanoid
docker exec igris-sim g++ -shared -fPIC -O2 \
  /igris/sim_local/vr_box_eval/record_physics.cpp \
  -I/igris/ws/install/igris_c_mujoco/include \
  -L/igris/ws/install/igris_c_mujoco/lib/igris_c_mujoco \
  -Wl,-rpath,/igris/ws/install/igris_c_mujoco/lib/igris_c_mujoco \
  -l:libmujoco.so.3.2.7 -ldl -o /tmp/igris_record_physics_next.so
docker exec igris-sim mv /tmp/igris_record_physics_next.so /tmp/igris_record_physics.so
/home/rcv/workspace/curobo/.venv/bin/python -u \
  igris/sim_local/vr_box_eval/evaluate.py elbow 0.5
/home/rcv/workspace/curobo/.venv/bin/python \
  igris/sim_local/vr_box_eval/render_results.py \
  igris/sim_local/vr_box_eval/results/<timestamp>_box_elbow_0.5kg
```

After changing `assets.FIXED_HAND_JOINT_VALUES`, run `python igris/sim_local/vr_box_eval/bake_fixed_hands.py` to regenerate vendor hand meshes/inertia and IK hand collision spheres. Run `python igris/sim_local/vr_box_eval/test_scene.py` for the scene preflight. Repeat for off/elbow/arm and each mass. Each run creates a timestamped result directory and preserves previous trials. Use `--motion yaw` for an unloaded torso diagnostic; it is not a box-task result. `--metrics-only` on the renderer skips video encoding.

## Evidence and limits

`record_physics.cpp` interposes only `mj_step`: it calls the original vendor MuJoCo 3.2.7 function, then observes qpos, qvel, and contact forces at approximately 30 Hz wall time. It never writes robot/box state or control. The binary starts with two native int32 values (nq, nv), followed by float64 rows:

`wall_time, sim_time, qpos[nq], qvel[nv], left_box_normal, right_box_normal, other_box_normal, robot_self_contact_count, minimum_self_distance, robot_support_normal, box_environment_normal`.

The renderer uses recorded qpos, including world base pose and box pose, at 24 fps. Cyan/magenta dots show the intended world URDF end-effector goals; arm mode can retarget them further. They are not measured wrists. `ready.png` and `preflight.json` preserve the measured post-settle clearance check; both the reset keyframe and actual settled pose require at least 3 cm from every robot geom to the cube and both supports. Host MuJoCo 3.12 is used only for FK/rendering; it does not integrate an alternate trajectory. Contacts/forces are read from the vendor recording, not recalculated by the renderer. The host loader removes a redundant `kv=0` attribute where the old model also specifies dampratio. This compatibility edit does not affect vendor physics.

The open approach uses a waypoint 5 cm forward, 8 cm outward per hand, and 6 cm above the final approach pose, then lowers beside the box. Fixed hands use MCP +10 degrees, DIP 0, and thumb CMC/MCP -60 degrees. The fingers point down/forward at 45 degrees within each box face (left/right hand-root roll -45/+45 degrees). A bounded 2 mm placement grid retains the whole palm patch with 1 cm edge margin and maximizes the exposed MCP patch while excluding the projected distal tongue with a 2 mm lateral buffer. The right contact window mirrors the left window, so normal forces act at matching radial/vertical positions; independent area optima had separated the two palm centroids by about 5 cm. The palm bump (`__1_5`) touches first with the broad MCP plate (`__1_6`) nominally 5 mm behind it. The contact-driven sequence rotates each wrist about its palm contact. Nominal coplanarity is 2.65 degrees; each hand can seek contact independently up to 10.6 degrees of virtual angular preload and stops tilting once its bump and plate support the box. The palm patch and an exposed portion of the MCP plate fit the 15 cm box face. A convex-hull check places the distal link's protruding central tongue outside that face throughout the unloaded 5.3-degree geometry arc. The larger command range compensates loaded wrist deflection and is not a claim of unloaded distal-link clearance over the whole commanded arc; actual box contacts are evaluated separately. This advances the hands further and reduces the available plate area; covered surfaces are not counted as usable contact. These mesh-derived projected areas are geometric proxies, not measured pressure/contact areas. The distal fingertip (`__1_4`) is supplementary. `--timed` retains the initial contact orientation and does not perform contact-driven seating.

`physics.bin.contacts` retains its existing float64 format: wall time, left palm/tip/other, right palm/tip/other (7 values). `physics.bin.pads` adds wall time and left/right broad MCP plate normal forces (3 values). The plate remains included in the old file's `other` field for compatibility; do not add it twice when summing forces. Both files observe native vendor contact forces without modifying physics.

Task success requires a completed carry/release, no loss of balance, and at least 95% valid carry frames. New `contact_target=palm_seated` recordings require both palm bumps and both MCP plates to retain contact, with combined bump+plate support exceeding the mass/friction force threshold. Tip force is recorded as an auxiliary metric. Missing plate-force evidence cannot pass the new criterion. Historical recordings retain their metadata-specific palm-only or palm/tip criteria. None of these screening checks proves force closure; contact samples can miss brief impacts.


Controller-only IK tracks both URDF tools with position/orientation axis factors 1/0.5 and torso yaw factor 0.625, with soft roll/pitch posture factors 2.5. Retract weight is 5/64, elbow-out factor 0.05, and acceleration regularization 0.001/64. This changes the balance against feasibility penalties; it is not an equivalent rescaling of the whole objective. The required HMD task checks yaw only; roll/pitch remain soft posture preferences within the vendor joint limits. Hands retain 8 mm / 0.08 rad residual gates; torso yaw retains 0.087 rad. Local candidates are projected within the per-cycle joint step bounds and then rechecked for all pose and static constraints. The command path also checks the 0.1 rad branch guard and samples the joint corridor at <=0.01 rad increments. A rejected Cartesian waypoint can rebase to FK of the last accepted command without replacing contact preload by measured q. Only a passing configuration updates the command and warm start. No automatic global branch switch occurs during tracking. These sampled checks do not add the cube/supports to the IK collision world or prove continuous swept clearance. `test_approach.py` checks the staged waypoint, frame-correct open clearance, and unchanged final palm/tip squeeze targets.


## Contact-driven execution (default for box trials)

Box trials now use observed vendor contact forces and an IK acknowledgement for every candidate target. `--timed` reproduces the previous fixed schedule. The publisher advances its shared grasp pose only after the teleop entrypoint accepts the candidate. A rejected candidate leaves the command cache and warm start unchanged; the publisher pauses briefly and reduces its next step. A valid Cartesian waypoint still approaching its endpoint waits without this penalty. The task uses twice the original per-update trajectory increments; all Cartesian and joint rate gates still apply. Rejected candidates retain FOLLOWING while the held configuration remains feasible; missing teleop feedback for 0.5 seconds fails the evaluation. Deadman, state freshness, mode and tracking-error gates remain enabled.

`contact_carry.py` increases symmetric preload from -20 mm clearance toward at most +35 mm per hand. Each palm bump must sustain at least `max(1, 1.5 * mass * 9.81 / (2 * friction))` N for 0.3 seconds before `seat_palm` starts. During seating, only IK-acknowledged rotations accumulate; each contact pivot remains fixed. Task values are clock, preload, lift, yaw, left seating fraction, right seating fraction. A missing plate contact increases tilt, while plate-only contact reverses it. Preload increases only if the total contact force of a hand is insufficient. Auxiliary contact therefore limits additional squeeze but never qualifies the grasp as seated. Loss of a palm bump under sufficient total force reverses that hand's tilt to recover the intended contact surface. Both tilt and preload remain bounded and require an IK acknowledgement.

Once each bump and plate reaches `max(0.1, min(0.5, 0.1 * mass * 9.81))` N and each hand's combined bump+plate force exceeds that preload threshold for 0.3 seconds, a probe lift of at most 4 cm starts. The actual box must rise >12 mm, lose support contact, and retain those contacts before the 8 cm lift and 90-degree carry can proceed. Probe/lift/transport hold height and yaw while restoring a missing surface; transport fails if actual box lift falls below 5 mm. Tips do not gate progress. The base stays free and wrist PD gains are unchanged.

The evaluator reads the last complete physics, contacts and pads records with a 150 ms freshness limit. This is a simulation-only observer and synthetic publisher; no physics state is written. Live Quest input does not automatically acquire contact feedback or this staged wrist motion.

Explicitly authorized wrist comparison:

```bash
/home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/evaluate.py off 0.5 --wrist-kp 30
/home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/evaluate.py off 0.5 --wrist-kp 60
```

Both keep wrist Kd=3, other gains, collision buffers, branch guard and speed/acceleration limits identical. `contact_task.json` stores transitions and the failure/success state; `target_feedback.json` stores accepted/rejected input sequence numbers. Rendered stages and scoring use actual contact-driven transition times, including trials which never reach carry. Render each returned result folder using the command above.


For a gain comparison with the same target schedule, `evaluate_wrist_hold.py` runs the timed approach, commands 30 mm preload per hand, and holds that pose from 23 to 42 seconds. It deliberately requests no lift. Compare the 25–40 second settled window, not its task-success score:

```bash
DISPLAY=:1 /home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/evaluate_wrist_hold.py 30
DISPLAY=:1 /home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/evaluate_wrist_hold.py 60
# Render each returned output directory, then summarize the same window:
/home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/render_results.py OUTPUT_DIRECTORY
/home/rcv/workspace/curobo/.venv/bin/python igris/sim_local/vr_box_eval/compare_wrist.py KP30_OUTPUT_DIRECTORY KP60_OUTPUT_DIRECTORY
```

The evaluation starts its simulation bridge with `--sim-wrist-kp60`, allowing only the six wrist Kp ceilings to reach 60 in namespace `igris_c_001`. Without this explicit option, the existing ceiling remains 45 and a Kp 60 frame is rejected in its entirety. Kd and every other axis keep their existing ceilings. The native hardware SDK bridge is unchanged. Restart `igris/sim_local/start_dds_bridge.sh` without the option after the experiment to restore the bridge default. Normal teleop still defaults to wrist Kp 30 / Kd 3.

The box evaluation overrides `noslip_iterations` to 10 while leaving mass, friction coefficients, contact geometry, gains and timestep unchanged. This refines tangential friction after the main contact solve; it does not attach the box. Native MuJoCo 3.2.7 contact isolation with recorded stationary hand geometry showed roughly 3 mm drift in 6 seconds at 0 iterations versus 0.02 mm at 10. This is a separate contact diagnostic, not a carry result. See [MuJoCo preventing slip](https://mujoco.readthedocs.io/en/3.2.7/modeling.html#preventing-slip). Full-stack validation must also check the measured physics realtime ratio because this option adds CPU work. The general walking scene is unchanged.


## Native output-angle feedback

The native model places passive `*_backlash` joints after the SDK motor joints. The SDK's `q` is therefore not the physical link angle. A matched-state audit found 20–30 mm / about 3 degrees of hand FK error when these angles were omitted; adding motor and passive angles reproduces the native EE poses. The observer additionally writes `physics.bin.offsets`: 32 float64 values per record (`wall_time, offset[31]` in SDK order). The evaluation bridge uses `--sim-joint-offsets PATH`, restricted to namespace `igris_c_001`, and publishes only complete finite records no older than 150 ms.

`RobotState` optionally carries `joint_offsets` and `joint_offsets_t_wall` together. Teleop inserts observed offsets into cuRobo's existing joint-offset map and locked-joint transforms before FK/IK; solver variables, SDK commands, and vendor joint-limit checks remain motor angles. All global/local rollouts receive the update without rebuilding CUDA graphs. Once offset telemetry is present, stale or missing observations stop following. These are simulator observations, not a hardware backlash estimator: hardware requires equivalent output sensing or a separately validated estimate. The native passive dynamics and PD gains are unchanged.

## Prescribed waist comparison

`evaluate.py off 0.01 --friction 1.2 --separate-waist` uses the same scene, target generator, contact gates and gains with an experimental arm-only IK. `SeparatedWaistIK` prescribes motor yaw from the HMD-derived torso heading and retains the clutched motor roll/pitch. Only 14 arm joints are optimization variables; head/torso pose cost factors are zero. FK uses observed backlash for both arms and the prescribed waist. Prescribed waist and solved arms are cached together only after the original joint-step, vendor limit, branch and sampled collision-path checks pass. A rejected waypoint therefore holds both. Waist collision geometry is updated for each sampled command posture. The base remains free.

This is exposed as `--separate-waist` on the VR CLI as well, requiring tracking OFF and no `--hold-waist`. Default teleop remains the coupled 17-axis solver. The target/state contract and safety gates are unchanged; the comparison does not supply hardware output-angle or contact sensing. `metadata.json`, `teleop_summary.json`, and the rendered video identify the selected mode.
