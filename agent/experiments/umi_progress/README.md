# UMI camera-only PROGRESSOR probe — 2026-09-09

사용자가 제공한 RGB 데이터에 공개 PROGRESSOR EPIC-KITCHENS checkpoint를
fine-tuning 없이 적용한 첫 추론 실험이다. 접근 중 점수가 상승하는 신호는 관측됐지만,
점수를 VLA stop 확률이나 완료율로 해석할 근거는 아직 없다.

## Inputs and reproducibility

- Dataset: https://huggingface.co/datasets/kimyg119/UMI_test_Cam_Only_v0_20260909_174042
- Dataset revision: `d1b6c3cebc3607b0cd3e93b8a5dad921d88ca895`
- Code: https://github.com/ripl/progressor/tree/1482845dab2b55816708633494b4a52163f44c91
- Model: https://huggingface.co/tedywond/PROGRESSOR-pretrained-weight
- Model revision: `4203cad6f8d0773b1ca80c68e6f72d6de42b3b5e`
- Checkpoint SHA-256: `a1664df23efc9aee8da7eb940a3904531cb08f40e58aed05e740993396b03832`
- GPU: RTX 4090. Python environment: `/home/tjkim/miniforge3/envs/rewind/bin/python`.
- Torch 2.4.1+cu121; FP32, batch 1. No packages installed or existing services changed.

The dataset contains 3 episodes (1771/605/1232 frames), 3608 timestamps,
three 640x480 RGB camera streams at 30 FPS. Episode-local last timestamps are
59.0 / 20.1333 / 41.0333 seconds. Video files concatenate episodes; the loader
uses the per-camera episode metadata offsets rather than treating each MP4 as
one demonstration. The metadata has no registered reference, marker-error,
box identity, phase, or VLA stop-event fields. Nominally matching video times
do not prove physical camera synchronization.

```bash
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/download.py
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/inspect_data.py
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/run.py --goal-time 6.0
ffmpeg -hide_banner -loglevel error -n \
  -i experiments/umi_progress/outputs/episode_000_progress.mp4 \
  -c:v libx264 -preset fast -crf 23 -pix_fmt yuv420p -movflags +faststart \
  experiments/umi_progress/outputs/episode_000_progress_h264.mp4
```

`provenance.json` pins the inputs of this execution and records their hashes.
The download utility resolves current revisions when explicitly rerun; retain
the existing provenance and assets to reproduce this exact run.

## Method and reference choice

Image preprocessing matches official `main_ours.py` evaluation transforms:
RGB, Resize(shorter side=224), CenterCrop(224), ToTensor, ImageNet normalization.
This uses the published center crop even for the fisheye head camera; no lens
rectification is applied. Inspect crop suitability before training.

Each camera is evaluated independently. PROGRESSOR is not a jointly trained
three-camera fusion model. Initial and goal features are cached. Its prediction
uses the official normalized features, projection, and mean/std heads. The
reported `std` uses the implementation's softplus-like scale transform; it is
not a calibrated error bar. Raw means are not clipped or rescaled to [0,1].
The CSV also includes the official reward `mu - 0.4 * entropy`.

All episodes use episode-0 frame 0 as the initial anchor and episode-0 frame 180
(6.0 s) as the goal candidate for the corresponding camera. The goal was selected
by visually inspecting the first reach; at the original run it was provisional.
On 2026-09-10 the user confirmed this as the intended approach-termination
reference (not a measured physical-stop event). Episode 0 is a retrospective reference-source check. Episodes 1 and 2
reuse fixed reference images; they have no independent termination labels.
Only the current frame is encoded at each step, without future query frames.
Using a goal image from a recording does not constitute a live causal stop test.

The recordings include repeated approach, box movement and withdrawal. Treating
each entire episode as a monotonic 0-to-1 demonstration would produce misleading
training labels. No automatic marker teacher was executed in this probe.

## Observations

- 3612 predictions: 1204 sampled times across episodes, each of three cameras.
- Episode 0 at 0→6 s: head mean 0.248→0.659; left 0.059→0.928;
  right 0.118→0.724. The goal frame itself is included, so this is a
  reference-consistency observation, not held-out accuracy.
- Episode-0 peak times differ: head 7.2 s, left 6.0 s, right 6.4 s.
  Head/left scores stay high into the box-movement interval.
- Reusing the reference in episode 2 gives a left-camera peak at 2.1 s but
  head/right peaks at 28.2/24.8 s. No single cross-camera cutoff is validated.
- The reference sensitivity check (5.5, 6.0, 6.5, 7.0 s) changes the right-camera
  curve substantially. Reference selection is a material experiment variable.
- Across all episodes, per-camera model p95 latency: head 4.23 ms, left 4.14 ms,
  right 2.50 ms. Local decode+preprocess+model p95: 8.22 / 7.94 / 4.62 ms.
  These are warm cached-reference sequential replay measurements, excluding
  live capture, transport, queueing and synchronized three-camera fusion.
  They support a low-latency inference feasibility result, not a live 10 Hz guarantee.

## Outputs

- `outputs/progress.png`: all three episodes, raw camera-wise mean ± model std.
- `outputs/reference_sensitivity.png`: first-reach curves with four goal candidates.
- `outputs/episode_000_progress_h264.mp4`: 59.1 s, 591 frames, 960x600,
  10 FPS; current views, raw scores, and goal reference views.
- `outputs/first_reach_contact.jpg`: annotated first-reach contact sheet.
- `outputs/episode_00{0,1,2}_contact.jpg`: episode overview sheets.
- `outputs/progress.csv`, `reference_sensitivity.csv`, `summary.json`: numeric results.

Verification: all checkpoint keys matched strictly; cached mean/std passed
`torch.testing.assert_close` against official forward for each camera; expected
row counts and finite values passed; plots were visually inspected; H.264 output
was probed and decoded for validation. No stop accuracy is reported because no
registered stop-target labels exist.

## Next research decision

The 6.0 s reference is now user-confirmed. Next, segment recordings into
approach attempts. For the selected marker-teacher
workflow, register target IDs/reference views and extract per-frame marker
errors where the imagery supports it. Missing/occluded teacher observations
must remain unknown. This makes a marker-vs-model comparison and, if needed,
small supervised adaptation meaningful.

A stop acknowledgement is not automatically physical standstill. An earlier
conversation suggested shifting readiness by p95 delays; that is only a
heuristic, not a ground-truth label construction. Actual stopping behavior and
post-stop reference error must validate a stop-request target. Neither missing
events nor hypothetical stop outcomes are fabricated in this experiment.

## Cross-episode visual check — 2026-09-10

Reused the existing `progress.csv` without changing initial/goal anchors or
rerunning/fine-tuning the model. The original `summary.json` is retained as the
historical run record; approval is recorded in `episode_comparison.json`.

- Episode 1 starts with hands already holding the box stack. By about 5 s the
  hands withdraw, followed by mostly idle hand motion. It is not an independent
  start-to-approach test. A high score here cannot by itself establish readiness.
- Episode 2's first motion: head-camera samples at 0.5 s spacing show hands
  approaching around 1.5–3 s and visible lifting by about 4 s. These are coarse
  visual observations, not annotated termination ground truth.
- Episode 2 in the 0–6 s window: left raw mean rises from 0.160 to a peak of
  0.864 at 2.1 s; head 0.329 to 0.697 at 2.7 s; right only 0.407 to 0.509 at
  1.7 s. Compare episode 0's 0–10 s left peak 0.928 at 6.0 s. The rise repeats
  for left/head, but the right-camera range and timing do not transfer equally.
- Scores also persist or rise during later manipulation. A peak is retrospective,
  not an online stop rule. Neither a shared cutoff nor per-camera cutoff accuracy
  is validated. This is one additional same-session first-approach example, not
  evidence of unseen-box/location generalization.

Reproduce the comparison and overlays:

```bash
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/compare_episodes.py
```

Additional outputs: `first_approach_comparison.png`,
`episode_001_progress_h264.mp4`, `episode_002_progress_h264.mp4`,
`episode_001_motion_detail.jpg`, `episode_002_motion_detail.jpg`, and
`episode_comparison.json`. Both H.264 replays fully decoded with the expected
202 / 411 frames at 10 FPS. The comparison plot, motion sheets and episode-2
overlay were visually inspected. No robot actuation or stop decisions occurred.

## Right-camera diagnosis — initial-anchor ablation

The user asked why the third recording's right-camera response was small.
`diagnose_right.py` tests a single variable: replace the shared episode-0 initial
image with episode-2 frame 0, retaining the same approved episode-0 6 s goal,
model weights and preprocessing. It examines 0–6 s at 10 Hz. All 183 baseline
CPU means reproduced the saved GPU means within absolute tolerance 1e-4.

- Right: fixed initial 0.407→0.509 (peak minus start 0.102); local initial
  0.026→0.498 (difference 0.472). The peak shifts from 1.7 to 3.1 s. Thus the
  shared initial anchor materially compressed the observed start-to-peak rise;
  weak rise does not establish absent approach information in the right view.
- Left: fixed 0.160→0.864; local 0.055→0.849. Head: fixed 0.329→0.698;
  local 0.283→0.646. No learned parameters or baseline outputs were changed.
- The right peak still stays near 0.5. Actual 224x224 model crops show differing
  box framing, orientation and visible background between the fixed goal and
  the third recording. Goal-feature cosine at 2 s is 0.973 for right versus
  0.995 for left. This supports investigating goal/view mismatch, but is not a
  causal decomposition or a calibrated geometric error. Crop removal and
  episode-local goal replacement were NOT tested, so neither is a proven cause
  or fix. No right-hand-specific model exists: all cameras use identical weights.

Outputs: `right_diagnostic.csv`, `right_diagnostic.json`, `model_input_crops.jpg`.
The input-crop sheet uses user-facing episode numbers 1 and 3, corresponding
to dataset indices 0 and 2. The original reference and inference results remain
unchanged. This diagnosis supports testing episode-local initialization next,
not deploying a new stop threshold.

## Candidate mining and assistant review — 2026-09-10

User-approved workflow: PROGRESSOR proposes high-score candidates, the assistant
reviews short local context, and the user separately audits full recordings to
correct proposed times and add missed events. No model training is part of this
iteration. User-facing video numbers are now 1–3 (dataset indices remain 0–2).

Start with `outputs/candidate_review_v1/REVIEW.md` and `shortlist.mp4` (20.5 s).
The 18 high-score candidates were classified as: one previously approved
reference, four new provisional readiness candidates, one uncertain short reach,
three duplicate/context windows of the same attempts, and nine other-phase
windows. These are candidate-level decisions, NOT dense frame labels. All new
annotations remain unverified and ineligible for training.

The fixed-anchor original `progress.csv` is hashed and unchanged. Candidate
selection uses per-camera pooled 75th-percentile thresholds, centered 5-sample
median smoothing, peak prominence 0.06 and minimum peak distance 2 s. Peaks from
different cameras within a 2 s group span are combined, with 2.5 s before and
1.5 s after. Endpoints can also trigger. These are offline search heuristics,
not calibrated confidence or a causal termination rule.

Initial candidate windows cover 66.4 s of the 120.3 s recordings; expanded
context covers 69.2 s. This is footage-window coverage, not a claim of full-rate
viewing. The assistant visually inspected three-camera contact sheets at five
sample times per candidate and six further times for five selected candidates.
Exact times are in the evidence JSON. Unsampled frames have not been densely
labeled; outside-window intervals explicitly remain UNREVIEWED.

```bash
/home/tjkim/miniforge3/envs/rewind/bin/python -m unittest discover -s experiments/umi_progress -p test_candidate_review.py
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/candidate_review.py
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/candidate_review.py --details
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/build_candidate_review.py
```

`detail_requests.json` records targeted review requests. `review_annotations.json`
is the assistant-authored interpretation, not an automatically inferred label
file. `assistant_review.json` joins selection provenance and visual judgments;
`user_review.csv` reserves separate user verdict/time/note fields and is not
overwritten when packaging is rerun. Users can add missed candidates during
their full-video audit. Training eligibility is not automatically promoted by
editing that CSV.

Verification: five focused tests pass (camera-relative peak selection, boundary
peak inclusion, no forced low-score candidates, within-episode camera union and
unreviewed interval complement). All 18 clips and five detail clips fully
decoded with expected frame counts; the H.264 shortlist decoded to 205 frames
at 10 FPS, 960x600. Candidate contact sheets, detail sheets and the six-moment
preview were visually inspected. No live capture, stop commands, training or
accuracy/generalization evaluation occurred.

## Local collaborative labeling page

Open `http://127.0.0.1:8768/` while the dedicated review server is running.
It is separate from the existing robot-agent monitor; it imports no robot
interfaces and performs no training or actuation. Viewing existing reviews needs
no external deployment or inference. The optional HF registration flow below
downloads public data and sends selected images to the user's Spark server.

```bash
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/prepare_review_media.py
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/review_web.py --port 8768
```

- The left list loads the existing 18 assistant candidates (six prioritized by
  default). Selecting a candidate navigates to its context in the full recording.
- The player uses three-camera composites trimmed at exact source episode frame
  offsets, at 30 FPS (1771 / 605 / 1232 frames). Media are resized to 480x360 per
  camera, not geometrically calibrated. Byte-range streaming supports seeking;
  frame buttons use episode-local indices. Browser display timing and physical
  camera synchronization are not independently established by this conversion.
- Camera tabs enlarge a view; reference images remain separately visible.
  Controls support playback speed, single-frame and half-second stepping, and
  candidate-context versus proposed-time navigation.
- The right panel separates assistant reasoning from APPROVE / ADJUST / EXCLUDE /
  HOLD user decisions. The chosen annotation time is separate from the moving
  playhead; "현재 시각" explicitly copies the current time. Nothing saves until
  the user presses "검수 저장". New missed candidates get a U-prefixed ID on save.
- User revisions append to
  `outputs/candidate_review_v1/web_review/user_events.jsonl`, with timestamps,
  frame indices, verdicts and notes. Reopening the server reloads this history.
  Stale revisions are rejected instead of silently overwriting another edit.
  The original assistant JSON and the earlier CSV remain untouched.
- `/api/session` provides read-back; `/api/export` and `/api/export.csv` export
  source drafts and/or latest user records. A subsequent assistant turn can read
  this local history. There is no embedded chat; newly registered datasets can
  receive background Spark drafts through the flow below.
- Approval records visual readiness only. `training_eligible` stays false even
  after user approval: dataset promotion/training is a separate research step.
  Excluding a candidate does not label its entire clip or unselected frames.
- This defaults to loopback; an explicit `--host` enables the selected interface.
  Assets are explicitly mapped; the workspace is not served as a directory.
  Writes require a configured Host and same-origin JSON requests.

Verification: ten store/range/HTTP tests run against temporary storage, covering
append-only edits, reload, stale revisions, new candidates, invalid timestamps,
partial-content seeking, JSON/CSV read-back and foreign-origin rejection. No
test verdicts are written to the user's real history. JavaScript module syntax
is checked with the bundled Node runtime, and all three composite videos are
fully decoded by ffprobe to their expected source counts. The running page
responds HTTP 200. Interactive browser/visual QA was not performed; the Sites
skill reserves that for an explicit request. Optional feature-detected WebMCP
read/navigation hooks are present but not browser-verified; they cannot save a
user verdict.

## HF registration and automatic Spark drafts (2026-09-10)

The existing loopback page now includes a dataset URL form, a job list, and a
dataset selector. Registering a public `https://huggingface.co/datasets/owner/name`
URL (or `owner/name`) starts download -> validation -> frozen PROGRESSOR ->
candidate media -> Spark drafts. The original review remains selectable as
`기존 검수 · 기록 보존`; its files are not migrated or overwritten.

Scope is **visual approach completion only**. Other subtask labeling, training,
hardware commands, live stopping, cloud hosting, private/gated repositories,
and automatic monitoring of HF updates are not included. Supported inputs are
LeRobot v3.0, 30 FPS, 640x480 RGB videos named head_cam/left_cam/right_cam.
Multiple episode metadata files and camera-specific video chunk/file indices
and timestamp offsets are handled. Unsupported formats fail with a job message.

The first resolved HF commit is pinned. Re-registering the same repository
returns its existing job, not a new run or a new HF revision. A failed or
interrupted job can be resumed with `중단 지점부터 재개`; completed downloads,
scores, media and candidate drafts are reused. The local server must remain
running for queued work; already launched workers save their own state.

All jobs reuse the **original approved dataset** episode 0 frame 0 and frame 180
(6.0 seconds) as PROGRESSOR anchors, never frame 180 from a new dataset. The
approved three-camera goal images are also supplied to Spark. Anchor image and
model-weight hashes are recorded. Downloaded Python or model code is not run.

Spark uses the existing `Intel/Qwen3.5-122B-A10B-int4-AutoRound` service via
`ssh Spark` and its existing vLLM endpoint `http://172.19.0.3:8000`. It receives
three reference images plus one six-time, three-camera contact sheet, using the
per-time prompt tested in `eval_spark_temporal.py`. Model changes/service
configuration are not automatic. No external cloud inference API is used.

The Spark panel displays state per sampled time, explanation, model/latency,
input evidence and the raw response. Its supplied boundary is never copied
directly into a label: the UI may suggest a bracket derived from a preceding
NOT_YET sample and the first READY sample. First-sample READY or ambiguous
transitions leave the boundary unset. Inconsistent model intervals remain in
the raw result and are flagged. These are still unverified model states, not
ground truth. All new candidates default to HOLD in the review form.

Storage: `outputs/auto_label/jobs/<dataset-id>/`

- `job.json`: pinned repository, stage, counts, errors and resume state.
- `download_complete.json`, `reference.json`, `progress_provenance.json`: inputs.
- `manifest.json`, `spark_raw/`: candidate proposals and immutable attempt files.
- `media/`, `sheets/`: full review videos and sampled evidence.
- `user_events.jsonl`: append-only human decisions, separate per dataset.
- `worker.log`: download and analysis output.

APIs: `GET/POST /api/jobs`, `POST /api/jobs/<id>/retry`, and existing session,
review and export endpoints with `?dataset=<id>` (`legacy` is the default).
JSON export includes drafts plus human history; CSV exports human decisions
only. `training_eligible` remains false even after approval. Unselected footage
is UNREVIEWED, not negative training data. Opening another dataset protects
unsaved edits; background job polling does not overwrite the current form.

Verification: store/range/HTTP and new URL, per-time validation, chunk offsets,
resume pinning and dataset-isolation tests run with temporary review storage.
JavaScript syntax is checked. Live smoke requests exercise registration,
duplicate suppression, scoped sessions/exports, video/evidence/raw byte ranges,
and original review preservation. Browser interaction/visual QA is not claimed.

## Internal address deployment

The user-selected address is `http://223.195.39.184:5000/`:

```bash
/home/tjkim/miniforge3/envs/rewind/bin/python experiments/umi_progress/review_web.py --host 223.195.39.184 --port 5000
```

The listener binds only that address, not all interfaces. All relative API,
media and export URLs use the same host/port. Records and automatic jobs use
the same existing local storage. Stop the old review server before starting a
replacement; do not operate multiple instances over the same review history.
The command without flags still defaults to `127.0.0.1:8768`.

The user explicitly chose unrestricted access with audit logging (2026-09-10).
The page asks for a self-entered author name (1–80 characters). Every review,
job registration and retry POST requires `author_name`; this is attribution,
not authentication. Human revisions retain each author's name and display it
in history and JSON/CSV exports. Older unnamed revisions remain unchanged.

Every HTTP response is recorded separately in
`outputs/access_logs/access.jsonl` (override with `--access-log`): UTC time,
socket peer IP, method, path without query, response status, request ID, and
when available author name, dataset, candidate and saved revision. Review events
carry the matching request ID, but never the IP. The audit file has no web route
and is excluded from label exports; inspect it on the server. Forwarded-IP
headers are ignored. Behind NAT/proxies, the recorded IP is that connecting
peer, not necessarily the person's device. Names/IPs do not establish identity.
Logs append without automatic rotation or retention cleanup. Existing label
files and model drafts are not rewritten by this change.

Verification: 26 temporary-store tests cover named revision persistence,
unnamed-history compatibility, missing-name rejection, socket-peer logging
despite a forged forwarding header, export separation, and existing pipeline
behavior. JavaScript syntax is checked; interactive browser QA is not claimed.

This is plain HTTP without login. Anyone who can reach the selected interface
and port can view/export videos and labels, modify labels, and start HF/Spark
jobs. Same-origin/Host checks are not authentication or a network access list.
No firewall rules, router forwarding or boot-time service were changed. The
chosen address is publicly routable; actual reachability depends on the
existing network controls. Run it only within the intended trusted access scope.
