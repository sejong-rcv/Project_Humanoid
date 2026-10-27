# Project instructions

Use the environment and instructions belonging to the module being changed. This repository includes independently managed robot, simulation, Unity, and data-collection components.

- When resuming earlier work or setting up another machine, read `docs/HANDOFF.md` for decisions, evidence limits, open work, and restore steps. `docs/handoff_manifest.json` records the source-machine dependency and local-input snapshot; verify it against the checkout before reuse.
- For Robot Agent workflow selection, use `agent/docs/SKILL_CATALOG.md` and the selected skill in `agent/skills/`. Consult `agent/robot_agent_skill.md` when wrist/palm alignment or Stage-A interface contracts apply.
- For Quest UMI calibration and trajectory streaming, read `UMI/VR_Unity/AGENTS.md`.
- For LeRobot dataset, camera, or recording changes, read `igris/igris-lerobot/lerobot/AGENTS.md`.
- For box-task decomposition (offline stage pipeline on A100, online DDS judgment next to the robot), read `task_decomposition/AGENTS.md`.
- For an explicitly requested knowledge-graph build, update, or query, use `.agents/skills/graphify/SKILL.md`. A graph's presence alone does not route ordinary code questions through Graphify.

Keep Git integration at this repository root unless the user explicitly targets a nested repository. Keep generated environments, caches, datasets, and validation outputs out of source commits. Report configuration, offline checks, simulator results, and physical-hardware evidence at their actual verification level.

Physical robot actuation requires explicit authorization for the current operation. Source publication, offline checks, and simulator runs do not authorize motion. Preserve concurrent edits and original recordings; use separate output directories for new experiments.
