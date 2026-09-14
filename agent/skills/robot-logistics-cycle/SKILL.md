---
name: robot-logistics-cycle
description: Run existing raw or operational logistics-cycle and task-label inference over an ordered JSON batch. Use for deterministic causal state checks without duplicating inference logic or claiming physical verification.
---

# Robot logistics cycle

Use `tools/run_logistics_skill.py` with `cycle-observer`, `task-cycle`, or `task-state`. One invocation creates fresh component state, while ordered records in that invocation retain causal history.

Read [references/json-interface.md](references/json-interface.md) before assembling inputs. Use `--code-root /absolute/path/to/agent` from a globally installed skill.

Resolve the agent root from a user-supplied path when available; otherwise resolve this installed `SKILL.md` symlink and walk from `agent/skills/robot-logistics-cycle` to `agent`. Confirm `tools/run_logistics_skill.py` exists before invoking it.

Keep raw observer output distinct from operational task inference. `task-cycle` returns both the existing inference result and `apply_effective_phase` output. It does not compose motion, zone, empty-hand, or replay joins on the caller's behalf.
