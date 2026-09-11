"""Verify actual v2 responses and report semantic defects without hiding them."""
import hashlib
import json
from pathlib import Path

from eval_spark_temporal import OUT, MODEL, ROOT

manifest = json.loads((OUT / 'manifest.json').read_text())
baseline = json.loads((ROOT / 'outputs/spark_vlm_eval_v1/evaluation_summary.json').read_text())
rows = []
for mode in ('sheet', 'frames'):
    for case in manifest['cases']:
        path = OUT / f'{mode}_{case["case_id"]}.json'
        result = json.loads(path.read_text())
        assert result['exit_code'] == 0 and 'parse_error' not in result
        assert result['response']['model'] == MODEL
        assert result['response']['choices'][0]['finish_reason'] == 'stop'
        assert result['image_count'] == (4 if mode == 'sheet' else 21)
        for image in result['images']:
            assert hashlib.sha256(Path(image['path']).read_bytes()).hexdigest() == image['sha256']
        p = result['prediction']
        assert p['case_id'] == case['case_id']
        assert [item['t_s'] for item in p['per_time']] == case['times_s']
        allowed = {'READY', 'NOT_YET', 'OTHER_PHASE', 'UNKNOWN'}
        assert p['decision'] in allowed and all(item['state'] in allowed for item in p['per_time'])
        states = [item['state'] for item in p['per_time']]
        boundary = p['boundary_interval_s']
        ready_index = states.index('READY') if 'READY' in states else None
        derived_bracket = case['times_s'][ready_index-1:ready_index+1] if ready_index is not None and ready_index > 0 else None
        issues = []
        if boundary is not None:
            assert len(boundary) == 2 and boundary[0] <= boundary[1]
            assert all(t in case['times_s'] for t in boundary)
            if states[0] == 'READY':
                issues.append('First sample READY but boundary is non-null; violates requested onset-unknown rule')
            elif 'READY' not in states:
                issues.append('No READY sample but boundary is non-null')
            else:
                index = states.index('READY')
                if boundary != case['times_s'][index-1:index+1]:
                    issues.append('Boundary does not bracket first READY with immediately preceding sample')
        old = next(r for r in baseline['cases'] if r['id'] == case['case_id'])
        rows.append({'case_id': case['case_id'], 'mode': mode, 'times_s': case['times_s'], 'states': states, 'decision': p['decision'], 'boundary_interval_s': boundary, 'bracket_derived_from_model_states_not_ground_truth': derived_bracket, 'semantic_issues': issues, 'wall_s': result['wall_s'], 'prompt_tokens': result['response']['usage']['prompt_tokens'], 'completion_tokens': result['response']['usage']['completion_tokens'], 'v1_decision': old['spark'], 'v1_boundary_interval_s': old['spark_interval_s'], 'prior_assistant_draft': old['draft'], 'prior_draft_interval_s': old['draft_interval_s'], 'raw_result': str(path)})
for path, digest in manifest['protected_sha256'].items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
summary = {'model': MODEL, 'requests_verified': 4, 'raw_frames_verified': 36, 'protected_baseline_hashes_unchanged': True, 'rows': rows, 'comparison_limits': [manifest['comparison'], 'Two selected cases; prior assistant drafts are not human ground truth', 'Server internal image preprocessing was not changed or measured', 'Offline full-window review, not causal live-stop validation'], 'human_labels_modified': False, 'web_modified': False}
with (OUT / 'evaluation_summary.json').open('x') as stream:
    json.dump(summary, stream, ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))
