import json
from pathlib import Path
from verify_palm_horizontal import run

destination=Path('outputs/elbow_clearance_20260918')
destination.mkdir(parents=True,exist_ok=False)
results={}
for name,enabled in [('baseline',False),('elbow',True)]:
    result=run(True,600,destination/f'{name}.jsonl',elbow_clearance=enabled,shrink=True)
    results[name]=result
    print(name,json.dumps({k:result[k] for k in ('completed_steps','failed_steps','max_relative_position_error_m','max_relative_rotation_error_deg','max_qdot_rad_s','max_acceleration_rad_s2')}),flush=True)
    print('final',json.dumps({k:result['final'][k] for k in ('width_m','finger_error_deg','min_distance_m','elbow','reason')}),flush=True)
(destination/'summary.json').write_text(json.dumps(results,indent=2))
