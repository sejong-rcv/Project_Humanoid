# Web Record to TOW entry on main

The operator source now lives on the main branch of this repository.
The first valid TOW sample after gain restoration establishes only the blend
duration from the initial joint difference, not a pose the robot must visit.
Every tick blends the held entry command toward the latest conditioned TOW
input with an increasing quintic weight. TOW movement and reversals therefore
affect the target during entry, without replaying an old pose or fixed offset.

After Web Record's `Post Grasp → 적재 위치 회전` (`post_grasp_place`), the
live-input weight reaches one in 1.8 seconds for an initial joint difference of
30 degrees, 3.6 seconds for 60 degrees, and 1.28 seconds for 15 degrees (20 ms
rounding). Other Record actions retain 1.2 seconds for 30 degrees, 2.4 seconds for
60 degrees, and 0.86 seconds for 15 degrees. This is the blend duration after gain
restoration, not a guarantee of
arrival at a moving target. The normal tracking filters run throughout entry
and keep their position/velocity state at completion; no stop or reset separates
entry from live tracking. Filtering can leave a small tracking error at that
time, which continues to converge without a jump or a forced hold.

During entry, per-axis speed is bounded by the smaller of the normal limit and
0.545415 rad/s after placement rotation, or 0.818123 rad/s for other Record actions.
The existing acceleration ramp and input/position validation
remain active. Entry ends by elapsed blend time, independent of live target
alignment. The next tick restores normal limits and the shoulder interpolation
setting. Interruption restarts the blend from the held command and a fresh input.
Waist diagnostics retain live input rates and initial alignment.

Run from this directory with `bash run_operator.sh`. The stable installed entry
`/home/rcv/workspace/igris_operator_20261007/run_operator.sh` can point here.
The existing environment and READY asset are reused without modification.
The operator log and Record Web handoff root remain at the original installation.
Web inference constraints and gains are unchanged.

Existing local README and preview_tow3_ig17.xml edits are preserved. The deployed
DDS settings are in config/record_tow_ig17.xml. Earlier deployment sources remain
under /home/rcv/worktrees/igris-record-tow-entry for rollback.

Verification is offline only; starting a UI does not validate physical motion.
