# Cycle JSON interface

Common invocation and envelope:

```bash
python /absolute/path/to/agent/tools/run_logistics_skill.py \
  --code-root /absolute/path/to/agent --input input.json
```

Input: `{"version":1,"operation":NAME,"options":{},"records":[]}`. Output has `record_count`, `excluded_count: 0`, `nonfinite_measurements_normalized`, and ordered `results`. Malformed or unsupported inputs exit 2 with a JSON stderr error. Output files are created exclusively and are never overwritten.

## Operational task cycle

Each record requires `row`, `motion`, and `banks`; `fusion` is an object or null. `row.image_receive_time_s` must be finite. `banks` is an array of objects or null. Values are forwarded to the existing `TaskTransportInference.step` without reinterpretation.

```json
{"version":1,"operation":"task-cycle","records":[
  {"row":{"frame":0,"image_receive_time_s":0.0,"cycle_id":1,"phase":"CHECK_GRASP","fusion_event":"FUSED_GRASP_CANDIDATE"},"motion":{"valid":false,"non_static":null},"banks":[],"fusion":{"event":"FUSED_GRASP_CANDIDATE","target_id":10}},
  {"row":{"frame":3,"image_receive_time_s":0.1,"cycle_id":1,"phase":"CHECK_GRASP"},"motion":{"valid":true,"non_static":true,"reference_id":7},"banks":[],"fusion":{}}
]}
```

Options may set the existing `motion_dwell` and `max_dt` constructor arguments.

## Raw cycle observer

Each item is `{"row": {...}}`; the row is passed directly to `CycleObserver.step`. At minimum it needs numeric `seconds`. Event-bearing use requires the same observation fields as `experiments/rolltainer_view/logistics_cycle.py`.

```json
{"version":1,"operation":"cycle-observer","records":[{"row":{"seconds":0.0,"event":null,"target_id":null,"state":"NO_CONFIRMED_GRASP"}}]}
```

## Task labels

Each item is `{"row": {...}}` and is passed to `TaskStateInference.step`. Option `initial_empty_hands` is supported.

```json
{"version":1,"operation":"task-state","options":{"initial_empty_hands":true},"records":[{"row":{"phase":"APPROACH","cycle_id":null,"current_zone":"PALLET","zone_assignment_trusted":true,"image_receive_time_s":0.0}}]}
```
