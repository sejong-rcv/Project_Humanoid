import json
from pathlib import Path
from verify_palm_horizontal import run

destination=Path('outputs/object_input_center_20260918')
destination.mkdir(parents=True,exist_ok=False)
results={}
for mode in ('right_contact','ee_center'):
    result=run(True,600,destination/f'{mode}.jsonl',elbow_clearance=True,shrink=True,
               elbow_mode='mirror',object_input_mode=mode)
    results[mode]=result
    print(mode,json.dumps({k:result[k] for k in ('completed_steps','failed_steps','max_relative_position_error_m','max_relative_rotation_error_deg','max_qdot_rad_s','max_acceleration_rad_s2')}),flush=True)
    print('final',json.dumps({k:result['final'][k] for k in ('width_m','finger_error_deg','min_distance_m','reason')}),flush=True)
(destination/'summary.json').write_text(json.dumps(results,indent=2))
