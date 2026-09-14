import importlib.util
from pathlib import Path
import unittest
import numpy as np


class CycleTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('logistics_cycle.py')
        self.assertTrue(path.exists(), 'Full cycle observer not implemented')
        spec=importlib.util.spec_from_file_location('logistics_cycle',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)

    def row(self,t,event=None,target=10,shift=0.,state='GRASPED_CANDIDATE',home=None,near=False,valid=True):
        poses=np.array([[0.,0.,0.,0.,0.,0.,1.],[.3,0.,0.,0.,0.,0.,1.]])
        poses[:,:3]+=[0,shift,0]
        return dict(seconds=t,event=event,target_id=target,state=state,poses=poses.tolist() if valid else None,
                    target_visible=True,hold_supported=True,near_box=near,home_evidence=home,
                    lift_evidence=dict(valid=True,lifted=True,target_id=target,observed_at_s=t),
                    transport_motion=dict(valid=True,large_horizontal=shift>=.1,reference_id=210,horizontal_speed_px_s=80.),
                    current_zone='UNKNOWN')

    def grasp(self):
        observer=self.m.CycleObserver()
        observer.step(self.row(0,state='NO_CONFIRMED_GRASP',target=None))
        result=observer.step(self.row(.1,'FUSED_GRASP_CANDIDATE'))
        self.assertEqual(result['phase'],'CHECK_GRASP')
        return observer

    def test_full_order_and_destination_label_without_automatic_task_success(self):
        observer=self.grasp()
        for t in [.2,.3,.4]: result=observer.step(self.row(t,shift=.1))
        self.assertEqual(result['phase'],'TRANSPORT')
        self.assertEqual(result['label'],'롤테이너로 이송')
        result=observer.step(self.row(.5,'FUSED_RELEASE_CANDIDATE',shift=.1,state='RELEASED_CANDIDATE'))
        self.assertEqual(result['phase'],'CHECK_RELEASE')
        self.assertTrue(result['release_confirmed_candidate'])
        for t in [.6,.7,.8]:
            result=observer.step(self.row(t,target=None,shift=.2,state='NO_CONFIRMED_GRASP'))
        self.assertEqual(result['phase'],'RETURN_HOME')
        for t in [.9,1.,1.1,1.2,1.3,1.4,1.5]:
            row=self.row(t,target=None,shift=.2,state='NO_CONFIRMED_GRASP')
            row.update(current_zone='PALLET',background_tracking=dict(valid=True,stable=True,reference_id=210))
            result=observer.step(row)
        self.assertTrue(result['home_confirmed_candidate'])
        self.assertEqual(result['phase'],'APPROACH')
        self.assertFalse(result['task_done'])
        self.assertEqual(result['review_status'],'UNREVIEWED')

    def test_duplicate_same_box_grasp_keeps_original_cycle_and_motion_anchor(self):
        observer=self.grasp()
        for t in [.2,.3,.4]: observer.step(self.row(t,shift=.1))
        result=observer.step(self.row(.5,'FUSED_GRASP_CANDIDATE',shift=.2))
        self.assertEqual(result['cycle_id'],1)
        self.assertEqual(result['phase'],'TRANSPORT')
        self.assertEqual(result['reconfirmations'],1)
        self.assertAlmostEqual(result['motion']['min_hand_displacement'],.2)

    def test_missing_release_does_not_become_return_even_if_home_evidence_true(self):
        observer=self.grasp()
        for t in [.2,.3,.4]: observer.step(self.row(t,shift=.1))
        for t in [.5,.6,.7,.8]:
            result=observer.step(self.row(t,target=None,shift=.2,state='TRACK_LOST_UNRESOLVED',home=True))
            self.assertNotEqual(result['phase'],'RETURN_HOME')
        self.assertFalse(result['release_confirmed_candidate'])
        self.assertEqual(result['evidence_status'],'UNKNOWN')

    def test_new_box_records_previous_unresolved_cycle_not_fabricated_completion(self):
        observer=self.grasp()
        result=observer.step(self.row(.2,'FUSED_GRASP_CANDIDATE',target=20))
        self.assertEqual(result['cycle_id'],2)
        self.assertEqual(observer.archived[0]['outcome'],'RELEASE_UNRESOLVED')
        self.assertFalse(observer.archived[0]['task_done'])

    def test_no_home_definition_leaves_arrival_unconfirmed(self):
        observer=self.grasp()
        observer.step(self.row(.2,'FUSED_RELEASE_CANDIDATE',state='RELEASED_CANDIDATE'))
        for i in range(3,16): result=observer.step(self.row(i/10,target=None,shift=.1,state='NO_CONFIRMED_GRASP'))
        self.assertEqual(result['phase'],'RETURN_HOME')
        self.assertFalse(result['home_confirmed_candidate'])
        self.assertIn('pallet_tracking_unavailable',result['review_reasons'])

    def test_invalid_pose_or_one_moving_hand_does_not_establish_transport(self):
        observer=self.grasp()
        for t in [.2,.3,.4]: result=observer.step(self.row(t,valid=False))
        self.assertEqual(result['phase'],'CHECK_GRASP')
        row=self.row(.5);row['poses'][0][1]=.2
        for t in [.5,.6,.7]:
            row['seconds']=t;result=observer.step(row)
        self.assertEqual(result['phase'],'CHECK_GRASP')

    def test_missing_lift_only_emits_transport_candidate(self):
        observer=self.m.CycleObserver()
        row=self.row(.1,'FUSED_GRASP_CANDIDATE');row['lift_evidence']=None;observer.step(row)
        for t in [.2,.3,.4]:
            row=self.row(t,shift=.1);row['lift_evidence']=None;result=observer.step(row)
        self.assertEqual(result['phase'],'TRANSPORT_PENDING_LIFT')
        self.assertTrue(result['transport_start_candidate'])
        self.assertFalse(result['lift_confirmed'])
        self.assertFalse(result['transport_confirmed_candidate'])

    def test_explicit_not_lifted_blocks_transport(self):
        observer=self.m.CycleObserver()
        for i in range(1,8):
            row=self.row(i/10,'FUSED_GRASP_CANDIDATE' if i==1 else None,shift=.1)
            row['lift_evidence']['lifted']=False;result=observer.step(row)
        self.assertEqual(result['phase'],'CHECK_GRASP')
        self.assertFalse(result['transport_confirmed_candidate'])
        self.assertFalse(result['transport_start_candidate'])

    def test_late_lift_needs_new_horizontal_evidence_not_retroactive_confirmation(self):
        observer=self.m.CycleObserver()
        for i in range(1,5):
            row=self.row(i/10,'FUSED_GRASP_CANDIDATE' if i==1 else None,shift=.1)
            row['lift_evidence']=None;observer.step(row)
        result=observer.step(self.row(.5,shift=0))
        self.assertTrue(result['lift_confirmed'])
        self.assertFalse(result['transport_confirmed_candidate'])
        for t in [.6,.7,.8]: result=observer.step(self.row(t,shift=.1))
        self.assertTrue(result['transport_confirmed_candidate'])

    def test_lift_cannot_be_from_future_or_another_box(self):
        for changes in [dict(observed_at_s=99.),dict(target_id=99),dict(observed_at_s=-1.)]:
            observer=self.m.CycleObserver()
            for i in range(1,8):
                row=self.row(i/10,'FUSED_GRASP_CANDIDATE' if i==1 else None,shift=.1)
                row['lift_evidence'].update(changes);result=observer.step(row)
            self.assertFalse(result['lift_confirmed'])

    def test_unknown_zone_or_lost_motion_does_not_cancel_transport(self):
        observer=self.grasp()
        for t in [.2,.3,.4]:observer.step(self.row(t,shift=.1))
        row=self.row(.5);row['transport_motion']=None;row['current_zone']='UNKNOWN'
        result=observer.step(row)
        self.assertEqual(result['phase'],'TRANSPORT')

    def test_confirmed_grasp_history_survives_visual_occlusion_during_yaw(self):
        observer=self.grasp()
        for t in [.2,.3,.4]:
            row=self.row(t,shift=.1,state='UNKNOWN_VISUAL',target=None)
            row['target_visible']=False;row['hold_supported']=False
            result=observer.step(row)
        self.assertEqual(result['phase'],'TRANSPORT')
        self.assertEqual(result['evidence_status'],'UNKNOWN')
        self.assertFalse(result['release_confirmed_candidate'])

    def test_explicit_unresolved_grasp_cannot_start_transport_from_old_history(self):
        observer=self.grasp()
        observer.step(self.row(.2,state='TRACK_LOST_UNRESOLVED',target=None))
        for t in [.3,.4,.5]:
            result=observer.step(self.row(t,shift=.1,state='NO_CONFIRMED_GRASP',target=None))
        self.assertFalse(result['transport_start_candidate'])
        self.assertEqual(result['phase'],'CHECK_GRASP')
        observer.step(self.row(.6,'FUSED_GRASP_CANDIDATE'))
        for t in [.7,.8,.9]:result=observer.step(self.row(t,shift=.1))
        self.assertTrue(result['transport_confirmed_candidate'])

    def test_release_unknown_location_is_not_definite_failure(self):
        for zone,expected in [('UNKNOWN','LOCATION_UNRESOLVED'),('PALLET','WRONG_ZONE_FAILURE_CANDIDATE'),('ROLLTAINER','DESTINATION_RELEASE_CANDIDATE')]:
            observer=self.grasp();row=self.row(.2,'FUSED_RELEASE_CANDIDATE',state='RELEASED_CANDIDATE')
            row['current_zone']=zone;result=observer.step(row)
            self.assertEqual(result['release_assessment'],expected)
            self.assertFalse(result['task_done'])

    def test_destination_stability_requires_valid_rolltainer_reference(self):
        observer=self.grasp()
        for t in [.2,.3,.4]:observer.step(self.row(t,shift=.1))
        for i in range(5,12):
            row=self.row(i/10,shift=.1)
            row['destination_tracking']=dict(zone='ROLLTAINER',reference_id=510,valid=True,stable=True)
            result=observer.step(row)
        self.assertTrue(result['destination_arrived_candidate'])
        self.assertEqual(result['current_zone'],'UNKNOWN')

    def test_grasp_reappearance_after_release_starts_new_cycle_even_for_same_box(self):
        observer=self.grasp()
        observer.step(self.row(.2,'FUSED_RELEASE_CANDIDATE',state='RELEASED_CANDIDATE'))
        result=observer.step(self.row(.3,'FUSED_GRASP_CANDIDATE'))
        self.assertEqual(result['cycle_id'],2)
        self.assertEqual(observer.archived[0]['outcome'],'HOME_UNRESOLVED')

    def test_pose_home_uses_both_hands_and_quaternion_sign_equivalence(self):
        reference=np.array(self.row(0)['poses']);current=reference.copy();current[:,3:]*=-1
        self.assertTrue(self.m.pose_home_evidence(reference,current)['inside'])
        current[1,0]+=.3
        self.assertFalse(self.m.pose_home_evidence(reference,current)['inside'])

    def test_time_gap_does_not_count_toward_movement_dwell(self):
        observer=self.grasp()
        observer.step(self.row(.2,shift=.1))
        result=observer.step(self.row(1.,shift=.1))
        self.assertEqual(result['phase'],'CHECK_GRASP')
        self.assertEqual(result['evidence_status'],'UNKNOWN')

    def test_other_box_release_cannot_finish_active_cycle(self):
        observer=self.grasp()
        result=observer.step(self.row(.2,'FUSED_RELEASE_CANDIDATE',target=20,state='RELEASED_CANDIDATE'))
        self.assertFalse(result['release_confirmed_candidate'])

    def test_home_recognition_requires_empty_hand_evidence(self):
        observer=self.grasp()
        observer.step(self.row(.2,'FUSED_RELEASE_CANDIDATE',state='RELEASED_CANDIDATE'))
        for i in range(3,8): observer.step(self.row(i/10,target=None,state='NO_CONFIRMED_GRASP',home=True))
        result=observer.step(self.row(.8,target=None,state='NO_CONFIRMED_GRASP',home=True,near=True))
        self.assertFalse(result['home_confirmed_candidate'])

    def returned_row(self,t,zone='PALLET',stable=True,valid=True,reference=210):
        row=self.row(t,target=None,state='NO_CONFIRMED_GRASP')
        row.update(current_zone=zone,background_tracking=dict(valid=valid,stable=stable,reference_id=reference))
        return row

    def released(self):
        observer=self.grasp()
        observer.step(self.row(.2,'FUSED_RELEASE_CANDIDATE',state='RELEASED_CANDIDATE'))
        return observer

    def test_empty_after_release_enters_return_without_ee_displacement(self):
        result=self.released().step(self.returned_row(.3,zone='ROLLTAINER'))
        self.assertEqual(result['phase'],'RETURN_HOME')
        self.assertFalse(result['home_confirmed_candidate'])

    def test_stable_other_zone_or_legacy_pose_never_confirms_home(self):
        for zone in ['UNKNOWN','ROLLTAINER']:
            observer=self.released()
            for i in range(3,16):
                row=self.returned_row(i/10,zone=zone);row['home_evidence']=True
                result=observer.step(row)
            self.assertEqual(result['phase'],'RETURN_HOME')
            self.assertFalse(result['home_confirmed_candidate'])

    def test_return_approach_is_immediate_on_current_valid_pallet_reference(self):
        observer=self.released()
        result=observer.step(self.returned_row(.3,stable=False))
        self.assertTrue(result['home_confirmed_candidate'])
        self.assertEqual(result['phase'],'APPROACH')
        self.assertIn('HOME_CONFIRMED_CANDIDATE',result['transitions'])
        self.assertIn('pallet_reference_recognized_immediate_approach',result['review_reasons'])

    def test_return_approach_requires_empty_and_current_valid_pallet_reference(self):
        for changes in [dict(zone='UNKNOWN'),dict(valid=False),dict(reference=None)]:
            with self.subTest(changes=changes):
                observer=self.released()
                result=observer.step(self.returned_row(.3,stable=False,**changes))
                self.assertFalse(result['home_confirmed_candidate'])
                self.assertEqual(result['phase'],'RETURN_HOME')
        observer=self.released()
        row=self.returned_row(.3,stable=False);row['near_box']=True
        result=observer.step(row)
        self.assertFalse(result['home_confirmed_candidate'])
        self.assertEqual(result['phase'],'CHECK_RELEASE')

    def test_approach_latches_and_never_returns_due_to_hand_motion(self):
        observer=self.released()
        result=observer.step(self.returned_row(.3))
        self.assertTrue(result['home_confirmed_candidate'])
        self.assertIn('HOME_CONFIRMED_CANDIDATE',result['transitions'])
        for i in range(4,9): result=observer.step(self.returned_row(i/10))
        self.assertEqual(result['phase'],'APPROACH')
        for i in range(9,15):
            row=self.returned_row(i/10,stable=False);row['near_box']=True
            result=observer.step(row)
            self.assertEqual(result['phase'],'APPROACH')
            self.assertEqual(result['home_stable_seconds'],0.)
            self.assertNotIn('HOME_CONFIRMED_CANDIDATE',result['transitions'])
        result=observer.step(self.returned_row(1.45,zone='UNKNOWN',valid=False))
        self.assertEqual(result['phase'],'APPROACH')
        self.assertEqual(result['home_stable_seconds'],0.)
        result=observer.step(self.row(1.5,'FUSED_GRASP_CANDIDATE',target=20))
        self.assertEqual(result['phase'],'CHECK_GRASP')
        self.assertEqual(observer.archived[0]['outcome'],'HOME_CANDIDATE')

    def test_missing_release_cannot_be_repaired_by_stable_pallet(self):
        observer=self.grasp()
        for i in range(2,16): result=observer.step(self.returned_row(i/10))
        self.assertFalse(result['home_confirmed_candidate'])
        self.assertNotEqual(result['phase'],'APPROACH')

    def test_pose_alignment_never_uses_future_or_stale_bundle(self):
        import sys
        sys.path.insert(0,str(Path(__file__).parent))
        from logistics_cycle_replay import align_poses
        times=np.array([1.,1.1]);poses=np.array([self.row(0)['poses'][0]]*2)
        self.assertIsNone(align_poses(times,poses,poses,.99)['poses'])
        aligned=align_poses(times,poses,poses,1.05)
        self.assertEqual(aligned['sample_index'],0)
        self.assertIsNotNone(aligned['poses'])
        self.assertIsNone(align_poses(times,poses,poses,1.21)['poses'])


if __name__=='__main__': unittest.main()
