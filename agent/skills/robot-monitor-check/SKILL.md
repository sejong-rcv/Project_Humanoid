---
name: robot-monitor-check
description: Diagnose Robot Agent trace, approach and Stage-A transitions using local synthetic or recorded evidence. Use for monitor state, readiness, stop acknowledgement and skill lifecycle questions.
---

# Robot monitor check

Locate the Robot Agent project from the user's path or this skill's resolved
location (`agent/skills/robot-monitor-check`). Confirm `pyproject.toml` and
`src/robot_agent_monitor/` exist; run commands from that project root.

Choose the existing path that matches the question:

- Trace phase/status/reason: `monitor.py`, `contracts.py`, `sources.py`.
- Visual approach readiness: `approach_monitor.py`, `approach_contracts.py`.
- Stop request, acknowledgement and settle: `approach_coordinator.py`.
- Task sequencing, retry and cancellation: `stage_a_executive.py`,
  `stage_a_adapters.py`. Its `start/poll/cancel` contract is a robot task lifecycle,
  distinct from these Codex instruction skills.

Read `docs/PROJECT_GUIDE.md` for the selected input/API contract. Do not feed
logistics replay reports to the trace loader without an explicit schema adapter.

Run the smallest matching CPU test, for example:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_approach_coordinator.py tests/test_stage_a_end_to_end.py
```

When the user wants the dashboard, use an available loopback port and the
appropriate existing CLI option, after checking for an already running server:

```bash
PYTHONPATH=src python -m robot_agent_monitor --stage-a-scenario stage_a_success --port 8765
```

Use `--jsonl` for trace records, `--approach-jsonl` for approach records; inspect
`python -m robot_agent_monitor --help` for synthetic scenarios. Keep an existing
server intact. Starting the UI is unnecessary for a state-machine-only question.

Report the input kind, triggering sample/time, prior/current state, guard evidence,
and failed or missing observations. Preserve `SYNTHETIC`, demo limits and authority
`NONE`. An acknowledgement or `READY_STABLE` is not a measured physical stop,
grasp, load support or authorization to operate hardware.
