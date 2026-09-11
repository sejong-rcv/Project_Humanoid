# Observation JSON interface

Invoke:

```bash
python /absolute/path/to/agent/tools/run_logistics_skill.py \
  --code-root /absolute/path/to/agent --input input.json --output output.json
```

The input root is `{"version":1,"operation":NAME,"options":{},"records":[]}`. Output contains the same version and operation, `record_count`, `excluded_count` (always zero on success), `nonfinite_measurements_normalized`, and one result per input record. Invalid input exits 2 and writes a JSON error to stderr. Output paths are created exclusively; an existing file is never overwritten.

## Background motion

Each record requires finite numeric `seconds` and `banks`. `banks` is an array of objects, or `null` for unavailable banks. Each bank contains `zone`, `reference_id`, equal-length `xy: [[x,y],...]` and `usable: [bool,...]`. State is preserved across adjacent records.

```json
{"version":1,"operation":"background-motion","records":[
  {"seconds":0.0,"banks":[{"zone":"PALLET","reference_id":7,"xy":[[0,0],[1,0],[2,0],[3,0],[4,0],[5,0]],"usable":[true,true,true,true,true,true]}]},
  {"seconds":0.1,"banks":[{"zone":"PALLET","reference_id":7,"xy":[[3,0],[4,0],[5,0],[6,0],[7,0],[8,0]],"usable":[true,true,true,true,true,true]}]}
]}
```

Options may override the existing constructor fields `min_common`, `speed_threshold`, `fraction_threshold`, and `max_dt`.

## Zone assignment

Each record requires `row` and `banks`. `row.phase` drives the pre-learning task-order prior. Bank `inlier_ids` lengths provide PALLET and ROLLTAINER scores.

```json
{"version":1,"operation":"zone-assignment","records":[
  {"row":{"phase":"CHECK_GRASP"},"banks":[]},
  {"row":{"phase":"TRANSPORT"},"banks":[]},
  {"row":{"phase":"RETURN_HOME"},"banks":[{"zone":"PALLET","inlier_ids":[0,1,2,3,4,5]},{"zone":"ROLLTAINER","inlier_ids":[0]}]}
]}
```
