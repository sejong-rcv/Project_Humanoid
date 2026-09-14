---
name: robot-logistics-observe
description: Run deterministic, observation-only background-motion or binary logistics-zone inference over ordered JSON records. Use for inspecting frozen point-bank evidence without rerunning perception or issuing robot commands.
---

# Robot logistics observation

Use `tools/run_logistics_skill.py` with operation `background-motion` or `zone-assignment`. Each CLI invocation starts a fresh inference session; records within one input are processed in order and share state.

Read [references/json-interface.md](references/json-interface.md) for schemas and examples. Pass `--code-root /absolute/path/to/agent` when the skill is installed outside the repository.

Resolve the agent root from a user-supplied path when available; otherwise resolve this installed `SKILL.md` symlink and walk from `agent/skills/robot-logistics-observe` to `agent`. Confirm `tools/run_logistics_skill.py` exists before invoking it.

Preserve every output record and report `excluded_count`; do not interpret unavailable motion as static or missing scores as zero. These outputs are observation/task-assignment evidence, not physical success or command authority.
