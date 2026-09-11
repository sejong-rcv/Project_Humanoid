# Replay interface

From an agent repository root:

```bash
python experiments/rolltainer_view/render_cycle_sequence_video.py \
  --data-root experiments/rolltainer_view \
  --out artifacts/cycle-sequence-run
```

A globally installed skill should use absolute paths:

```bash
python /absolute/path/to/agent/experiments/rolltainer_view/render_cycle_sequence_video.py \
  --data-root /absolute/path/to/frozen-data-root \
  --out /absolute/path/to/new-output
```

The data root must contain:

- `logistics_cycle_v5/report.json`
- `tactile_visual_fusion_v3/report.json`
- `tactile_visual_fusion_v3/preview.mp4`
- `zone_tactile_v2/report.json`

The output contains `execution-report.json`, reconstructed observer and rendered reports below `base/`, a full H.264 replay, and a clip starting at 14 seconds when the recording is long enough. The historical 970-record input retains its original filenames. Other compatible input lengths use `cycle_sequence_full.mp4`; get actual paths from `execution-report.json`. Optional `--zone-baseline` and `--release-baseline` add count comparisons only.

The command joins stored records and invokes the existing observer, motion, zone, operational-cycle, and task-label modules. It does not rerun data/model/perception extraction. Review `experiments/rolltainer_view/CYCLE_REPLAY.md` when modifying the repository workflow.
