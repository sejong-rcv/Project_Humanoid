import importlib.util
from pathlib import Path
import unittest


class TaskStateTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('task_state_labels.py')
        self.assertTrue(path.exists(),'Task state inference not implemented')
        spec=importlib.util.spec_from_file_location('task_state_labels',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.observer=module.TaskStateInference()

    def row(self,phase='UNKNOWN',**kwargs):
        return dict(phase=phase,cycle_id=1,current_zone='UNKNOWN',evidence_status='UNKNOWN',**kwargs)

    def test_transport_history_fills_unknown_without_inventing_zone(self):
        self.observer.step(self.row('CHECK_GRASP'))
        self.observer.step(self.row('TRANSPORT_PENDING_LIFT',transport_start_candidate=True,lift_confirmed=False))
        result=self.observer.step(self.row())
        self.assertEqual(result['task_state'],'TRANSPORT')
        self.assertEqual(result['task_label'],'롤테이너로 이송')
        self.assertEqual(result['task_state_source'],'history_inference')
        self.assertEqual(result['observed_zone'],'UNKNOWN')
        self.assertFalse(result['task_state_verified'])

    def test_release_location_is_not_filled_from_route_expectation(self):
        self.observer.step(self.row('TRANSPORT_PENDING_LIFT'))
        result=self.observer.step(self.row('CHECK_RELEASE',release_confirmed_candidate=True,release_assessment='LOCATION_UNRESOLVED'))
        self.assertEqual(result['task_state'],'CHECK_RELEASE')
        self.assertEqual(result['release_assessment'],'LOCATION_UNRESOLVED')

    def test_return_history_fills_unknown_until_home_evidence(self):
        self.observer.step(self.row('CHECK_RELEASE',release_confirmed_candidate=True))
        self.observer.step(self.row('RETURN_HOME'))
        result=self.observer.step(self.row())
        self.assertEqual(result['task_state'],'RETURN_HOME')
        result=self.observer.step(self.row('APPROACH',home_confirmed_candidate=True))
        self.assertEqual(result['task_state'],'APPROACH')

    def test_no_history_does_not_fabricate_a_stage(self):
        result=self.observer.step(self.row())
        self.assertEqual(result['task_state'],'UNRESOLVED')

    def test_new_cycle_cannot_inherit_old_transport(self):
        self.observer.step(self.row('TRANSPORT'))
        row=self.row();row['cycle_id']=2
        self.assertEqual(self.observer.step(row)['task_state'],'UNRESOLVED')

    def test_raw_input_and_missing_lift_are_preserved(self):
        row=self.row('TRANSPORT_PENDING_LIFT',lift_confirmed=False,lift_status='UNKNOWN',task_done=False)
        before=row.copy();r=self.observer.step(row)
        self.assertEqual(row,before)
        self.assertEqual(r['task_state'],'TRANSPORT')
        self.assertFalse(r['task_state_verified'])

    def startup(self,t=0.,**kwargs):
        row=dict(phase='APPROACH',cycle_id=None,current_zone='UNKNOWN',
                 image_receive_time_s=t,empty_hands_confirmed=False)
        row.update(kwargs)
        return row

    def test_unobserved_box_is_not_empty_hands(self):
        result=self.observer.step(self.startup(near_box=False,fusion_state='NO_CONFIRMED_GRASP'))
        self.assertEqual(result['task_state'],'UNRESOLVED')

    def test_confirmed_empty_start_sets_route_not_observed_zone(self):
        result=self.observer.step(self.startup(empty_hands_confirmed=True))
        self.assertEqual(result['task_state'],'MOVE_TO_PALLET')
        self.assertEqual(result['observed_zone'],'UNKNOWN')
        self.assertEqual(result['initial_empty_source'],'sensor_evidence')
        result=self.observer.step(self.startup(.1))
        self.assertEqual(result['task_state'],'MOVE_TO_PALLET')

    def test_declared_start_condition_is_explicit_not_sensor_evidence(self):
        observer=type(self.observer)(initial_empty_hands=True)
        result=observer.step(self.startup())
        self.assertEqual(result['task_state'],'MOVE_TO_PALLET')
        self.assertEqual(result['initial_empty_source'],'declared_start_condition')
        self.assertFalse(result['task_state_verified'])

    def test_first_valid_pallet_reference_immediately_latches_approach(self):
        self.observer.step(self.startup(empty_hands_confirmed=True))
        tracking=dict(valid=True,stable=False,reference_id='pallet-ref')
        r=self.observer.step(self.startup(1.,current_zone='PALLET',background_tracking=tracking))
        self.assertEqual(r['task_state'],'APPROACH')
        self.assertEqual(r['task_state_source'],'initial_pallet_reference_recognized')
        self.assertEqual(r['initial_pallet_stable_seconds'],0.)
        self.assertEqual(self.observer.step(self.startup(1.1))['task_state'],'APPROACH')

    def test_regression_helper_forwards_positive_startup_inputs(self):
        helper_path=Path(__file__).with_name('approach_immediate_regression.py')
        spec=importlib.util.spec_from_file_location('approach_immediate_regression',helper_path)
        helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        observer_result=dict(phase='APPROACH',cycle_id=None,current_zone='PALLET',
                             evidence_status='CANDIDATE')
        frozen=dict(image_receive_time_s=1.,hold_supported=False,
                    background_tracking=dict(valid=True,stable=False,reference_id='pallet-ref'))
        annotated=dict(initial_empty_hands_evidence=True)
        fusion=dict(state='NO_CONFIRMED_GRASP')
        assembled=helper.task_input(observer_result,frozen,annotated,fusion)
        result=self.observer.step(assembled)
        self.assertEqual(result['task_state'],'APPROACH')
        self.assertEqual(result['task_state_source'],'initial_pallet_reference_recognized')

    def test_pallet_reference_without_initial_empty_evidence_does_not_approach(self):
        tracking=dict(valid=True,stable=False,reference_id='pallet-ref')
        r=self.observer.step(self.startup(current_zone='PALLET',background_tracking=tracking))
        self.assertEqual(r['task_state'],'UNRESOLVED')
        self.assertIsNone(r['initial_empty_source'])

    def test_initial_approach_requires_current_valid_pallet_reference(self):
        for changes in [dict(current_zone='UNKNOWN'),dict(valid=False),dict(reference_id=None)]:
            with self.subTest(changes=changes):
                observer=type(self.observer)()
                tracking=dict(valid=True,stable=False,reference_id='pallet-ref')
                tracking.update({k:v for k,v in changes.items() if k!='current_zone'})
                zone=changes.get('current_zone','PALLET')
                r=observer.step(self.startup(empty_hands_confirmed=True,current_zone=zone,
                                             background_tracking=tracking))
                self.assertEqual(r['task_state'],'MOVE_TO_PALLET')

    def test_grasp_supersedes_startup_and_release_return_is_not_initial_travel(self):
        self.observer.step(self.startup(empty_hands_confirmed=True))
        self.assertEqual(self.observer.step(self.row('CHECK_GRASP'))['task_state'],'CHECK_GRASP')
        self.observer.step(self.row('CHECK_RELEASE',release_confirmed_candidate=True))
        self.assertEqual(self.observer.step(self.row('RETURN_HOME'))['task_state'],'RETURN_HOME')

    def test_positive_hold_overrides_declared_empty_start(self):
        observer=type(self.observer)(initial_empty_hands=True)
        result=observer.step(self.startup(hold_supported=True,fusion_state='GRASP_PENDING'))
        self.assertEqual(result['task_state'],'CHECK_GRASP')

    def test_trusted_assigned_pallet_allows_empty_start_without_tracking_gate(self):
        result=self.observer.step(self.startup(empty_hands_confirmed=True,current_zone='PALLET',
                                               zone_assignment_trusted=True,raw_observed_zone='UNKNOWN',
                                               zone_assignment_source='TASK_ORDER'))
        self.assertEqual(result['task_state'],'APPROACH')
        self.assertEqual(result['observed_zone'],'PALLET')
        self.assertEqual(result['raw_observed_zone'],'UNKNOWN')

    def test_assigned_post_release_approach_keeps_empty_and_grasp_safeguards(self):
        base=dict(phase='RETURN_HOME',cycle_id=1,current_zone='PALLET',zone_assignment_trusted=True,
                  zone_assignment_source='TASK_ORDER',release_confirmed_candidate=True,
                  fusion_state='NO_CONFIRMED_GRASP',near_box=False,evidence_status='UNKNOWN')
        self.assertEqual(self.observer.step(base)['task_state'],'APPROACH')
        held=dict(base,current_zone='ROLLTAINER',fusion_state='UNKNOWN')
        self.assertEqual(self.observer.step(held)['task_state'],'APPROACH')
        grasp=dict(base,phase='CHECK_GRASP',cycle_id=2,fusion_state='GRASPED_CANDIDATE',hold_supported=True)
        self.assertEqual(self.observer.step(grasp)['task_state'],'CHECK_GRASP')

    def test_explicit_operational_stage_prevents_assigned_pallet_shortcut_and_stale_latch(self):
        base=dict(phase='RETURN_HOME',operational_stage='RETURN_HOME',cycle_id=1,
                  current_zone='PALLET',zone_assignment_trusted=True,
                  release_confirmed_candidate=True,fusion_state='NO_CONFIRMED_GRASP',
                  near_box=False,evidence_status='UNKNOWN')
        result=self.observer.step(base)
        self.assertEqual(result['task_state'],'RETURN_HOME')
        self.assertEqual(result['task_state_source'],'operational_cycle_inference')
        self.assertEqual(self.observer.step(dict(base,phase='APPROACH',operational_stage='APPROACH'))['task_state'],'APPROACH')
        self.assertEqual(self.observer.step(dict(base,phase='CHECK_RELEASE',operational_stage='CHECK_RELEASE'))['task_state'],'CHECK_RELEASE')


class EmptyHandsEvidenceTests(unittest.TestCase):
    def check(self,row):
        path=Path(__file__).with_name('task_state_labels.py')
        spec=importlib.util.spec_from_file_location('task_state_labels_evidence',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        self.assertTrue(hasattr(module,'empty_hands_confirmed'),'Empty-hand evidence gate missing')
        return module.empty_hands_confirmed(row)

    def fixture(self):
        return dict(state='NO_CONFIRMED_GRASP',target_id=None,
                    tactile={s:dict(valid=True,state='OFF') for s in ['left','right']},
                    visual=dict(hands=[-2,-1],candidates=[dict(fresh=True,between=False,gaps=[40,50])]))

    def test_two_visible_hands_and_both_noncontact_support_empty(self):
        self.assertTrue(self.check(self.fixture()))

    def test_missing_hand_invalid_tactile_or_near_held_box_is_not_empty(self):
        for kind in ['hand','tactile','contact','box','grasp']:
            with self.subTest(kind=kind):
                r=self.fixture()
                if kind=='hand':r['visual']['hands']=[-1]
                if kind=='tactile':r['tactile']['left']['valid']=False
                if kind=='contact':r['tactile']['left']['state']='ON'
                if kind=='box':r['visual']['candidates']=[dict(fresh=True,between=True,gaps=[2,4])]
                if kind=='grasp':r['state']='GRASP_PENDING'
                self.assertFalse(self.check(r))


if __name__=='__main__':unittest.main()
