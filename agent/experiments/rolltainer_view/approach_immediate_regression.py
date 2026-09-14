"""Bounded matched replay of frozen records through before/after approach semantics."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path


def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def task_input(observer_result, frozen, annotated, fusion):
    """Assemble the exact frozen fields consumed by TaskStateInference."""
    return dict(observer_result,image_receive_time_s=frozen['image_receive_time_s'],
                empty_hands_confirmed=annotated.get('initial_empty_hands_evidence') is True,
                background_tracking=frozen.get('background_tracking') or {},
                hold_supported=frozen.get('hold_supported',False),
                fusion_state=fusion.get('state'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root',type=Path,required=True)
    parser.add_argument('--before-root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    root=args.source_root.resolve()/'experiments/rolltainer_view'
    before=args.before_root.resolve()/'experiments/rolltainer_view'
    here=Path(__file__).resolve().parent
    paths=dict(v5=root/'logistics_cycle_v5/report.json',v8=root/'logistics_cycle_v8/report.json',
               fusion=root/'tactile_visual_fusion_v3/report.json',
               before_cycle=before/'logistics_cycle.py',before_task=before/'task_state_labels.py',
               after_cycle=here/'logistics_cycle.py',after_task=here/'task_state_labels.py')
    data={key:json.loads(path.read_text()) for key,path in paths.items() if key in ('v5','v8','fusion')}
    before_cycle=load_module('before_logistics_cycle',paths['before_cycle'])
    after_cycle=load_module('after_logistics_cycle',paths['after_cycle'])
    before_task=load_module('before_task_state_labels',paths['before_task'])
    after_task=load_module('after_task_state_labels',paths['after_task'])
    count=len(data['v5']['frames'])
    assert count==len(data['v8']['frames'])==len(data['fusion']['frames']) and count<=970
    old_observer,new_observer=before_cycle.CycleObserver(),after_cycle.CycleObserver()
    old_task,new_task=before_task.TaskStateInference(),after_task.TaskStateInference()
    frozen_fields=('phase','cycle_id','release_confirmed_candidate','home_confirmed_candidate',
                   'transport_start_candidate','transport_confirmed_candidate','destination_arrived_candidate',
                   'release_assessment','task_done','authority','review_status')
    mismatch=Counter();old_phase=Counter();new_phase=Counter();old_states=Counter();new_states=Counter()
    changed=[];startup_eligible=0;return_eligible=0;raw_zone_mismatch=0;boundary_mismatch=0
    for frozen,annotated,fusion in zip(data['v5']['frames'],data['v8']['frames'],data['fusion']['frames']):
        assert frozen['frame']==annotated['frame']==fusion['frame']
        target=fusion.get('target_id')
        visible=any(c.get('id')==target and c.get('fresh') for c in (fusion.get('visual') or {}).get('candidates',[]))
        row=dict(seconds=frozen['image_receive_time_s'],event=fusion.get('event'),target_id=target,
                 state=fusion.get('state'),poses=(frozen.get('pose_alignment') or {}).get('poses'),
                 target_visible=visible,hold_supported=frozen.get('hold_supported',False),
                 near_box=frozen.get('near_box',False),background_tracking=frozen.get('background_tracking') or {},
                 current_zone=frozen.get('current_zone','UNKNOWN'),transport_motion=frozen.get('transport_motion'),
                 destination_tracking=frozen.get('destination_tracking'),lift_evidence=frozen.get('lift_evidence'))
        old,new=old_observer.step(dict(row)),new_observer.step(dict(row))
        for field in frozen_fields:
            if old.get(field)!=frozen.get(field):mismatch[field]+=1
        old_label=old_task.step(task_input(old,frozen,annotated,fusion))
        new_label=new_task.step(task_input(new,frozen,annotated,fusion))
        old_phase[old['phase']]+=1;new_phase[new['phase']]+=1
        old_states[old_label['task_state']]+=1;new_states[new_label['task_state']]+=1
        tracking=row['background_tracking'];valid_ref=tracking.get('valid') is True and tracking.get('reference_id') is not None
        if old['cycle_id'] is None and old_label.get('initial_empty_source') and row['current_zone']=='PALLET' and valid_ref:
            startup_eligible+=1
        if old['release_confirmed_candidate'] and fusion.get('state')=='NO_CONFIRMED_GRASP' and not row['near_box'] and row['current_zone']=='PALLET' and valid_ref:
            return_eligible+=1
        if old['phase']!=new['phase'] or old_label['task_state']!=new_label['task_state']:
            changed.append(dict(frame=frozen['frame'],video_seconds=frozen['video_seconds'],
                                old_phase=old['phase'],new_phase=new['phase'],
                                old_task_state=old_label['task_state'],new_task_state=new_label['task_state'],
                                current_zone=row['current_zone'],reference_id=tracking.get('reference_id')))
        raw_zone_mismatch+=new_label['observed_zone']!=row['current_zone']
        boundary_mismatch+=any(new.get(k)!=v for k,v in
                               [('task_done',False),('authority','NONE'),('review_status','UNREVIEWED')])
    report=dict(status='DONE',purpose='matched frozen-record regression for immediate reference-triggered APPROACH',
                records=dict(total=count,excluded=0),baseline_reconstruction_mismatches=dict(mismatch),
                eligibility=dict(startup_records=startup_eligible,post_release_records=return_eligible),
                before=dict(observer_phase_counts=dict(old_phase),task_state_counts=dict(old_states)),
                after=dict(observer_phase_counts=dict(new_phase),task_state_counts=dict(new_states)),
                changed_records=len(changed),first_changes=changed[:10],
                invariants=dict(raw_observed_zone_mismatches=raw_zone_mismatch,
                                authority_review_task_done_mismatches=boundary_mismatch),
                interpretation=('Startup APPROACH cannot increase when startup_records is zero. '
                                'Post-release changes isolate the approved return recognition semantic; '
                                'they do not measure recognition accuracy or physical home success.'),
                source_hashes={str(path):digest(path) for path in paths.values()})
    assert not mismatch and not raw_zone_mismatch and not boundary_mismatch
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
