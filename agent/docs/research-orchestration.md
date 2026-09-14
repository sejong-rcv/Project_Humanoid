# Research Orchestration

This project uses the global Personal R&D Working Mode plus the project rules in
`AGENTS.md`. The goal is a short, credible loop from a bounded uncertainty to
direct evidence and the next research decision—not maximum agent activity.

## Configured roles

| Role | Model / effort | Accountable result |
| --- | --- | --- |
| research_orchestrator (root) | gpt-6-astra / high | question, hypothesis, design, integration, interpretation, next decision |
| implementation_worker | gpt-5.6-sol / high | implementation through test, failure investigation, fix, and re-verification |
| evidence_explorer | gpt-5.6-luna / max | actual code/config/log/data path and discrepancies |
| docs_researcher | gpt-5.6-luna / max | bounded answer from applicable primary sources |
| experiment_operator | gpt-5.6-luna / medium | approved execution and status-aware scripted aggregation |
| independent_reviewer | gpt-6-astra / xhigh | conditional challenge of consequential changes or conflicting evidence |

The root may omit any unnecessary role. It owns all delegation and integration;
subagents cannot re-delegate. The configured maximum is two concurrent subagent
threads, excluding the root. Parallel work must be independent and have exclusive
write ownership.

If the client/account does not support a requested model and effort, do not run
that role until the constraint is resolved. Never silently inherit the parent's
model or substitute another. Configuration text, client-loaded state, and runtime
metadata are separate evidence levels.

## Delegation template

Copy this into every delegation and replace every placeholder with verified,
task-specific content. A role file never replaces this contract.

```text
Task ID / responsible role:
Requested model / reasoning effort:

[WHY]
Uncertainty being reduced:
Upstream research purpose:
Decision this result must enable:

[WHAT]
Bounded investigation, implementation, run, or review:
Named artifact/result:

[DONE]
Immutable criterion per goal:
Required comparisons/tests/raw references:
Explicit non-claims:

[INPUTS]
Revision/worktree and actual paths:
Configuration/checkpoints/seeds/scenarios:
Confirmed facts:
Working assumptions:
Unknowns:

[AUTHORITY AND NON-GOALS]
Readable targets:
Exclusive writable targets:
Allowed commands/environments:
CPU/GPU/network/device/live-hardware authority (separate values):
Processes and artifacts that must remain untouched:
Actions requiring new approval:

[BUDGET AND STOP/ESCALATION]
Time, attempts, retries, compute, storage, concurrency:
Stop and report conditions:

[OUTPUT]
Required code/report/raw-log paths:
Return order: status -> purpose connection -> result per goal -> artifacts ->
commands/exit codes/evidence -> limitations -> next decision request
```

Unknown performance thresholds or sample counts must stay unknown or be labeled
as proposals needing approval. Missing values required for risky execution block
that execution.

## Experiment specification template

Freeze this specification before execution; version it if interpretation later
requires a different criterion, and preserve the original results.

```text
Question and competing hypotheses:
Baseline and treatment; changed and controlled variables:
Code revision and configuration identifiers:
Checkpoint identifiers and hashes:
Seed/scenario matrix and sampling unit:
Metric definitions, units, numerator, denominator, exclusions:
Success and failure definitions fixed before results:
Resource authority and budget:
Stop, timeout, retry, and cancellation rules:
Expected raw and aggregate artifact paths:
Approval scope and prohibited actions:
```

The result record must retain an execution ID, exact command and environment,
start/end state, code/config/checkpoint identity, raw logs, all planned run
statuses, failures, missing/not-run entries, and scripted aggregates. Distinguish
between-seed variation from within-seed episode variation. Do not silently remove
failed or missing runs from a denominator.

## Execution flow and gates

1. The Astra root states the uncertainty, hypothesis, baseline, completion
   criteria, evidence plan, budget, authority, and stop rules.
2. It uses a Luna explorer only when the actual local path or applicable primary
   source is still unclear.
3. If code must change, Sol owns implementation -> tests -> failure investigation
   -> fix -> re-verification. The root checks that the evidence matches the design.
4. Only after implementation verification may Luna operate the approved experiment
   and aggregate with a validated script.
5. The Astra root checks raw evidence, omissions, denominator semantics, code/run
   identity, and counterevidence before interpreting the result and choosing the
   next experiment.
6. The xhigh reviewer is optional and used only for consequential control or
   evaluation changes, conflicting evidence, or an explicit request.

If analysis reveals a code defect, return to Sol. If a research hypothesis,
success criterion, safety limit, interface meaning, or experiment condition must
change, return the decision to the root and, when authority changes, the user.
Repeated implementation, debugging, and verification within an already approved
scope need no new approval; research meaning, safety, budget, or authority changes
do. Research-code writes use an assigned isolated worktree after checking its
baseline and intended input snapshot. Never assume dirty or untracked inputs were
included, or that a worktree isolates GPUs, processes, output paths, or networks.
The temporary synthetic CPU fixture for configuration validation is an explicitly
approved exception and is not a research checkout or research experiment.

## Verification levels and safety boundary

- **Syntax:** TOML parses and referenced files exist.
- **Configured:** requested role/model/effort and concurrency values are present.
- **Loaded:** the current client reports that it loaded those project values.
- **Runtime:** execution metadata, not agent prose, identifies the actual model and
  effort. If metadata is unavailable, report `configured; runtime unverified`.
- **Research evidence:** a task-specific run satisfies its predeclared criteria.

These levels are not interchangeable. A synthetic CPU fixture may validate an
aggregation rule and task-return shape, but it does not demonstrate improved
policy performance, simulator fidelity, sim2real readiness, hardware safety, or
authorization to operate a robot.

Read-only role settings are defense in depth, not proof of live enforcement;
inspect runtime permissions and report overrides. Implementation and operation
roles inherit no new authority from their names. Existing user changes, active
training, checkpoints, and outputs remain untouched unless the current task
explicitly grants control.

GPU use, network access, dynamic simulation, body commands, torque-on, mode
transitions, and live-robot actuation are separate approval gates. Never loosen a
safety limit or widen permissions to bypass a blocked task.
