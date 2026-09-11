---
name: robot-scene-review
description: Trace persistent object identity and grounded pick or placement proposals in Robot Agent scenes. Use for numbered detections, invalid VLM object references and advisory scene decisions.
---

# Robot scene review

Locate the project from the user's path or this skill's resolved location under
`agent/skills/`; verify `src/robot_agent_monitor/scene_contracts.py`. Run from
the project root and read only the selected modules and their matching tests.

- Identity continuity: `SceneIdentityTracker.update(SceneFrame)` in
  `scene_identity.py`; inputs are detections with time/frame identity, outputs
  are persistent numbered objects. These are bounding-box tracks, not 3-D poses.
- One-frame composition: `RealtimeScenePipeline.push` in `scene_pipeline.py`.
  It performs both identity tracking and `reasoner.judge`; inspect the adapter
  before calling because the reasoner may invoke an external VLM.
- Local reasoning checks: `ReplayVlmAdapter` in `scene_reasoner.py` lets tests
  exercise response grounding without network access.
- Pick/place contracts: `pick_place_reasoner.py`,
  `placement_proposal_reasoner.py`; validate returned IDs and coordinates against
  the supplied scene rather than accepting fluent prose as evidence.
- Deterministic support candidates: `generate_top_surface_candidates` in
  `placement_candidates.py` returns visible top-center 2-D hypotheses with
  quality flags. It does not prove a support plane, free volume or reachability.

For an offline contract check:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_scene_identity.py tests/test_scene_pipeline.py tests/test_placement_candidates.py tests/test_pick_place_reasoner.py tests/test_placement_proposal_reasoner.py
```

For real images, identify the actual detector/mask source and preserve image,
frame, object and candidate IDs. `photo_baseline.py` contains hard-coded boxes
for two historical photographs: never use those coordinates as detections for
new images. Read `dart_adapter.py` or `dart_spark_bridge.py` only when that
specific integration is requested; an installed adapter does not authorize a
GPU run or external model request. Use Spark only when explicitly requested.

Return the grounded objects/proposals, source evidence, rejected references and
remaining geometric uncertainty. Keep advisory judgments separate from movement
commands and distinguish synthetic, manual-box, recorded and live-model inputs.
