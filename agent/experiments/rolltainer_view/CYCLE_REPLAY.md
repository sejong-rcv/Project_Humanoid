# Operational cycle replay

Run the final causal task-cycle replay from this directory with only the frozen-data root and a new output directory:

```bash
python render_cycle_sequence_video.py \
  --data-root . \
  --out artifacts/cycle-sequence-run
```

`--data-root` must contain `logistics_cycle_v5/report.json`, `tactile_visual_fusion_v3/report.json`, `tactile_visual_fusion_v3/preview.mp4`, and `zone_tactile_v2/report.json`. The command writes a 970-frame JSON report, an H.264 full replay, a 14–25 second clip, reconstructed raw-observer records, hashes, and stage-transition evidence below `--out`. The output directory must be new.

Optional `--zone-baseline` and `--release-baseline` paths add prior task-count comparisons. They do not affect current inference or rendering.

This is a CPU replay over frozen perception records and their source preview. It reconstructs `CycleObserver` inputs, then applies the causal task inference; it does not rerun perception models, improve recognition, perform simulation, or verify physical robot actions.

Core modules have narrow responsibilities:

- `render_cycle_sequence_video.py` runs the public replay, audits ordered cycles, and packages videos and evidence.
- `render_motion_transport_video.py` reconstructs raw observer records and invokes the common task-state renderer.
- `task_state_replay.py` joins frozen fusion and zone records, applies operational inference, and draws the overlay.
- `background_motion.py` measures adjacent-frame point motion.
- `task_transport_inference.py` owns the causal operational cycle state.
- `zone_assignment.py` owns binary displayed-zone assignment.
- `task_state_labels.py` maps operational state to human-readable task labels while preserving raw fields.
