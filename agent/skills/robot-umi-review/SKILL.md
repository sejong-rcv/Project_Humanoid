---
name: robot-umi-review
description: Inspect UMI progress-score candidates, review coverage and human corrections using existing Robot Agent recordings. Use for candidate mining or review provenance, not automatic training-label approval.
---

# Robot UMI review

Resolve the user's Robot Agent root or this skill's source under `agent/skills/`.
Read `experiments/umi_progress/README.md` and the actual input provenance before
using recorded results. Git contains source only; recordings, weights and review
outputs may be absent in a fresh checkout.

Route by task:

- Candidate windows: `candidate_review.py` exposes `camera_seeds`, `merge_seeds`
  and `unseen_intervals`. The first selects score peaks, the second merges within
  an episode, and the third measures the unreviewed complement.
- Reference sensitivity: inspect existing `progress.csv` and diagnostics before
  considering `diagnose_right.py` or another model run. A changed initial/goal
  image changes the experiment even with unchanged weights.
- Human corrections: inspect `ReviewStore` and the event log in `review_web.py`.
  Preserve actor, revision, author and candidate identity; assistant proposals
  must not be written as user verification.

Run candidate logic checks using a Python environment with the experiment's
NumPy, SciPy, pandas and OpenCV dependencies:

```bash
python -m unittest discover -s experiments/umi_progress -p test_candidate_review.py
```

Existing generator scripts use source-relative data and fixed output paths.
Before regenerating, inspect their paths and use an isolated copy with explicit
inputs so previous review annotations or media are not overwritten. Do not start
`download.py`, `run.py`, `auto_label.py` or background jobs just to inspect results.

If the user requests the review UI, inspect the assets required by
`review_web.main`, confirm they exist, check the current listener, and use the
requested bind address (default loopback):

```bash
python experiments/umi_progress/review_web.py --host 127.0.0.1 --port 8768
```

Report candidates and reviewed coverage with episode/time units, including
unseen intervals. Preserve `UNREVIEWED`, `user_verified` and `training_eligible`
as distinct facts. Progress scores are not calibrated completion probabilities;
candidate peaks and approved visual reference frames are not physical stop labels.
