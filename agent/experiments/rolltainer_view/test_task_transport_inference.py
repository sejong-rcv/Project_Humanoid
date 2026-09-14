import importlib.util
from pathlib import Path
import unittest


class TransportInferenceTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('task_transport_inference.py');self.assertTrue(path.exists())
        spec=importlib.util.spec_from_file_location('task_transport_inference',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m);self.o=self.m.TaskTransportInference()

    def row(self,t,event=None,phase='CHECK_GRASP',release=False,cycle=1,state='GRASPED_CANDIDATE'):
        return dict(image_receive_time_s=t,fusion_event=event,phase=phase,cycle_id=cycle,
                    release_confirmed_candidate=release,fusion_state=state)

    def banks(self,usable=70,roll=False):
        result=[dict(zone='PALLET',xy=[[0,0]]*70,usable=[True]*usable+[False]*(70-usable))]
        if roll:result.append(dict(zone='ROLLTAINER',xy=[[0,0]]*70,usable=[True]*70))
        return result

    def scored_banks(self,pallet,rolltainer):
        return [dict(zone='PALLET',xy=[[0,0]]*70,usable=[True]*70,inlier_ids=list(range(pallet))),
                dict(zone='ROLLTAINER',xy=[[0,0]]*70,usable=[True]*70,inlier_ids=list(range(rolltainer)))]

    def motion(self,valid=True,moving=True,ref=1):
        return dict(valid=valid,non_static=moving,reference_id=ref)

    def fusion(self,state='GRASPED_CANDIDATE',event=None,gaps=None,target=10):
        candidate=dict(id=target,fresh=True,width=100.,gaps=gaps or [1.,1.],hands=[-2,-1])
        return dict(state=state,event=event,target_id=target,visual=dict(candidates=[candidate]))

    def grasp(self):self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),dict(valid=False,non_static=None),self.banks())

    def test_motion_dwell_latches_across_track_loss_until_release(self):
        self.grasp();self.o.step(self.row(.1),self.motion(),self.banks(60))
        self.o.step(self.row(.2),self.motion(),self.banks(60));r=self.o.step(self.row(.3),self.motion(),self.banks(60))
        self.assertTrue(r['inferred_transport']);self.assertEqual(r['trigger_source'],'BACKGROUND_NON_STATIC')
        dwell=r['motion_dwell_seconds']
        r=self.o.step(self.row(.4,state='TRACK_LOST_UNRESOLVED'),dict(valid=False,non_static=None),self.banks(13));self.assertTrue(r['inferred_transport'])
        self.assertEqual(r['pallet_usable_points'],13);self.assertEqual(r['motion_dwell_seconds'],dwell)
        r=self.o.step(self.row(.5,phase='CHECK_RELEASE',release=True),self.motion(),self.banks(12));self.assertFalse(r['inferred_transport'])
        self.assertIsNone(r['trigger_source']);self.assertEqual(r['pallet_usable_points'],12);self.assertEqual(r['motion_dwell_seconds'],0.)

    def test_motion_gap_static_and_reference_switch_reset_dwell(self):
        for second in [(0.4,self.motion()),(.2,self.motion(moving=False)),(.2,self.motion(ref=2))]:
            self.o=self.m.TaskTransportInference();self.grasp();self.o.step(self.row(.1),self.motion(),self.banks(60))
            r=self.o.step(self.row(second[0]),second[1],self.banks(60));self.assertFalse(r['inferred_transport'])

    def test_fallback_exact_twenty_percent_only_without_rolltainer_bank(self):
        for usable,roll,expected in [(14,False,True),(15,False,False),(14,True,False)]:
            self.o=self.m.TaskTransportInference();self.grasp();r=self.o.step(self.row(.1),dict(valid=False,non_static=None),self.banks(usable,roll))
            self.assertEqual(r['inferred_transport'],expected)

    def test_missing_pallet_bank_is_not_zero_and_requires_grasp_history(self):
        r=self.o.step(self.row(.1),self.motion(),[]);self.assertFalse(r['inferred_transport'])
        r=self.o.step(self.row(.2),dict(valid=False,non_static=None),[]);self.assertFalse(r['inferred_transport'])

    def test_rolltainer_enrollment_history_disables_later_fallback(self):
        self.o.step(self.row(0),dict(valid=False,non_static=None),self.banks(70,roll=True))
        self.grasp();r=self.o.step(self.row(.1),dict(valid=False,non_static=None),self.banks(14,roll=False))
        self.assertTrue(r['rolltainer_enrolled']);self.assertFalse(r['inferred_transport'])

    def test_new_cycle_clears_dwell_but_latched_same_cycle_reconfirm_preserves_it(self):
        self.grasp();self.o.step(self.row(.1),self.motion(),self.banks(60));self.o.step(self.row(.2),self.motion(),self.banks(60))
        triggered=self.o.step(self.row(.3),self.motion(),self.banks(60));dwell=triggered['motion_dwell_seconds']
        reconfirmed=self.o.step(self.row(.4,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(60))
        self.assertTrue(reconfirmed['inferred_transport']);self.assertEqual(reconfirmed['motion_dwell_seconds'],dwell)
        new_cycle=self.o.step(self.row(.5,'FUSED_GRASP_CANDIDATE',cycle=2),self.motion(),self.banks(60))
        self.assertFalse(new_cycle['inferred_transport']);self.assertEqual(new_cycle['motion_dwell_seconds'],0.)

    def test_recovered_visual_release_requires_historical_target_and_continuous_dwell(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        self.assertFalse(self.o.step(self.row(.1),self.motion(),self.banks(),self.fusion(gaps=[10.,10.]))['release_priority_active'])
        self.assertFalse(self.o.step(self.row(.2),self.motion(),self.banks(),self.fusion(gaps=[1.,10.]))['release_priority_active'])
        for t in [.3,.4]:self.assertFalse(self.o.step(self.row(t),self.motion(),self.banks(),self.fusion(gaps=[10.,10.]))['release_priority_active'])
        result=self.o.step(self.row(.5),self.motion(),self.banks(),self.fusion(gaps=[10.,10.]))
        self.assertTrue(result['release_priority_active']);self.assertEqual(result['release_priority_source'],'RECOVERED_VISUAL_SEPARATION')

    def test_release_priority_wins_motion_and_fallback_persists_then_resets(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        result=self.o.step(self.row(.1),self.motion(),self.banks(14),self.fusion(state='RELEASE_PENDING'))
        self.assertTrue(result['release_priority_active']);self.assertFalse(result['inferred_transport'])
        result=self.o.step(self.row(.2),self.motion(),[],dict(state='UNKNOWN',visual=dict(candidates=[])))
        self.assertTrue(result['release_priority_active'])
        result=self.o.step(self.row(.3,'FUSED_GRASP_CANDIDATE',cycle=2),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        self.assertFalse(result['release_priority_active'])
        result=self.o.step(self.row(.4,phase='CHECK_RELEASE',release=True,cycle=2),self.motion(),self.banks(),self.fusion(state='RELEASED_CANDIDATE'))
        self.assertTrue(result['release_priority_active']);self.assertEqual(result['operational_stage'],'CHECK_RELEASE')

    def test_missing_target_alone_never_creates_release_priority(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        for t in [.1,.2,.3,.4]:
            result=self.o.step(self.row(t,state='NO_CONFIRMED_GRASP'),dict(valid=False,non_static=None),self.banks(60),dict(state='NO_CONFIRMED_GRASP',visual=dict(candidates=[])))
        self.assertFalse(result['release_priority_active'])

    def test_effective_phase_preserves_raw_fields_and_pending_release_priority(self):
        raw=self.row(.1,phase='CHECK_RELEASE');raw['lift_confirmed']=False
        effective=self.m.apply_effective_phase(raw,dict(inferred_transport=True))
        self.assertEqual(effective['phase'],'CHECK_RELEASE');self.assertEqual(effective['raw_phase'],'CHECK_RELEASE')
        self.assertFalse(effective['lift_confirmed']);self.assertEqual(raw['phase'],'CHECK_RELEASE')
        raw=self.row(.2,phase='TRANSPORT_PENDING_LIFT')
        self.assertEqual(self.m.apply_effective_phase(raw,dict(inferred_transport=False))['phase'],'TRANSPORT_PENDING_LIFT')

    def test_ordered_recovered_release_return_approach_and_new_grasp(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        for t in [.1,.2,.3]:result=self.o.step(self.row(t),self.motion(),self.banks(60),self.fusion())
        self.assertEqual(result['operational_stage'],'TRANSPORT')
        reconfirm=self.o.step(self.row(.35,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        self.assertEqual(reconfirm['operational_stage'],'TRANSPORT')
        for t in [.4,.5,.6]:release=self.o.step(self.row(t,state='NO_CONFIRMED_GRASP'),self.motion(),self.banks(60),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.assertEqual(release['operational_stage'],'CHECK_RELEASE');self.assertTrue(release['release_entered_now'])
        waiting=self.o.step(self.row(.7,state='NO_CONFIRMED_GRASP'),dict(valid=False,non_static=None),self.scored_banks(10,5),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.assertEqual(waiting['operational_stage'],'CHECK_RELEASE')
        returning=self.o.step(self.row(.8,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.assertEqual(returning['operational_stage'],'RETURN_HOME');self.assertTrue(returning['return_entered_now'])
        self.assertFalse(returning['approach_entered_now'])
        self.assertEqual(self.o.step(self.row(.9,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(9,5),dict(state='NO_CONFIRMED_GRASP'))['operational_stage'],'RETURN_HOME')
        approach=self.o.step(self.row(1.,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),dict(state='NO_CONFIRMED_GRASP'))
        self.assertEqual(approach['operational_stage'],'APPROACH');self.assertTrue(approach['approach_entered_now'])
        self.assertEqual(self.o.step(self.row(1.1,state='UNKNOWN'),{},[])['operational_stage'],'APPROACH')
        reset=self.o.step(self.row(1.2,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE',target=20))
        self.assertEqual(reset['operational_stage'],'CHECK_GRASP');self.assertFalse(reset['release_consumed'])

    def test_raw_confirmed_release_is_consumed_and_cannot_skip_return(self):
        self.grasp()
        entered=self.o.step(self.row(.1,phase='CHECK_RELEASE',release=True,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),dict(state='NO_CONFIRMED_GRASP'))
        self.assertEqual(entered['operational_stage'],'CHECK_RELEASE')
        returned=self.o.step(self.row(.2,phase='CHECK_RELEASE',release=True,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),dict(state='NO_CONFIRMED_GRASP'))
        self.assertEqual(returned['operational_stage'],'RETURN_HOME')
        approached=self.o.step(self.row(.3,phase='CHECK_RELEASE',release=True,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),dict(state='NO_CONFIRMED_GRASP'))
        self.assertEqual(approached['operational_stage'],'APPROACH');self.assertFalse(approached['release_priority_active'])

    def test_recovered_release_upgrades_to_raw_confirmation_without_fresh_target(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        for t in [.1,.2,.3]:entered=self.o.step(self.row(t,state='NO_CONFIRMED_GRASP'),self.motion(),self.banks(),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.assertEqual(entered['release_history_source'],'RECOVERED_VISUAL_SEPARATION')
        confirmed=self.o.step(self.row(.4,phase='CHECK_RELEASE',release=True,state='NO_CONFIRMED_GRASP'),self.motion(),self.banks(),dict(state='NO_CONFIRMED_GRASP',visual=dict(candidates=[])))
        self.assertEqual(confirmed['operational_stage'],'RETURN_HOME')
        self.assertEqual(confirmed['release_history_source'],'RAW_RELEASE_CONFIRMED')

    def test_new_grasp_discards_recovered_value_computed_for_previous_target(self):
        self.o.step(self.row(0,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),self.fusion(event='FUSED_GRASP_CANDIDATE'))
        for t in [.1,.2,.3]:self.o.step(self.row(t,state='NO_CONFIRMED_GRASP'),self.motion(),self.banks(),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.o.step(self.row(.4,state='NO_CONFIRMED_GRASP'),self.motion(),self.banks(),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        self.o.step(self.row(.5,state='NO_CONFIRMED_GRASP'),self.motion(),self.scored_banks(10,5),self.fusion(state='NO_CONFIRMED_GRASP',gaps=[10.,10.]))
        new_fusion=self.fusion(event='FUSED_GRASP_CANDIDATE',target=20)
        new_fusion['visual']['candidates']=[dict(id=10,fresh=True,width=100.,gaps=[10.,10.],hands=[-2,-1])]
        result=self.o.step(self.row(.6,'FUSED_GRASP_CANDIDATE'),self.motion(),self.banks(),new_fusion)
        self.assertEqual(result['operational_stage'],'CHECK_GRASP')
        self.assertFalse(result['release_priority_active'])


if __name__=='__main__':unittest.main()
