---
name: robot-logistics-replay
description: Render and audit frozen logistics observations from a compatible local or Hugging Face data root. Use when a reproducible video, task-stage report, or causal cycle trace is requested without rerunning perception models.
---

# Robot logistics replay

Run the repository's `experiments/rolltainer_view/render_cycle_sequence_video.py`. Read [references/replay-interface.md](references/replay-interface.md) for required frozen inputs, command syntax, and outputs.

Resolve the agent root from a user-supplied path when available; otherwise resolve this installed `SKILL.md` symlink and walk from `agent/skills/robot-logistics-replay` to `agent`. Confirm `experiments/rolltainer_view/render_cycle_sequence_video.py` exists before invoking it.

Use a new output directory. Treat the result as CPU replay evidence over stored perception records. It does not rerun perception, simulate a robot, verify physical success, or grant command authority.

For a Hugging Face dataset containing the compatible frozen reports, use
`sh run_dataset.sh OWNER/DATASET --mode replay` from the resolved project root.
Read `docs/HF_DATASET_PIPELINE.md` for revision selection, Python environment,
output manifests and local snapshots. If the dataset contains raw video/tactile
inputs instead, use that document's raw workflow; this replay skill alone does
not reconstruct missing perception records.
