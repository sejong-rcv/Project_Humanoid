import importlib.util
from pathlib import Path
import unittest


class ZoneAssignmentTests(unittest.TestCase):
    def setUp(self):
        path=Path(__file__).with_name('zone_assignment.py')
        self.assertTrue(path.exists(),'Zone assignment policy not implemented')
        spec=importlib.util.spec_from_file_location('zone_assignment',path)
        self.m=importlib.util.module_from_spec(spec);spec.loader.exec_module(self.m)
        self.assignment=self.m.ZoneAssignment()

    def banks(self,p=None,r=None):
        return [dict(zone=z,inlier_ids=list(range(n))) for z,n in [('PALLET',p),('ROLLTAINER',r)] if n is not None]

    def row(self,phase='APPROACH',released=False):
        return dict(phase=phase,release_confirmed_candidate=released)

    def test_task_order_prior_is_binary_initial_pallet_then_outbound_rolltainer(self):
        self.assertEqual(self.assignment.step(self.row(),[])['assigned_zone'],'PALLET')
        result=self.assignment.step(self.row('TRANSPORT_PENDING_LIFT'),[])
        self.assertEqual(result['assigned_zone'],'ROLLTAINER')
        self.assertEqual(result['assignment_source'],'TASK_ORDER')

    def test_first_return_learning_requires_order_banks_and_five_point_pallet_lead(self):
        self.assignment.step(self.row('TRANSPORT'),self.banks(4,20))
        result=self.assignment.step(self.row('RETURN_HOME',True),self.banks(9,5))
        self.assertEqual(result['assigned_zone'],'PALLET');self.assertFalse(result['learned_mode'])
        result=self.assignment.step(self.row('RETURN_HOME',True),self.banks(10,5))
        self.assertTrue(result['learned_mode']);self.assertTrue(result['learned_now'])
        self.assertEqual(result['assignment_source'],'SCORE_COMPARISON')

    def test_learned_mode_switches_at_five_both_directions_and_holds_otherwise(self):
        self.assignment.step(self.row('TRANSPORT'),self.banks(1,20))
        self.assignment.step(self.row('RETURN_HOME',True),self.banks(10,5))
        for p,r,expected in [(6,10,'PALLET'),(5,10,'ROLLTAINER'),(12,7,'PALLET'),(7,12,'ROLLTAINER')]:
            self.assertEqual(self.assignment.step(self.row(),self.banks(p,r))['assigned_zone'],expected)
        self.assertEqual(self.assignment.step(self.row(),self.banks(9,9))['assigned_zone'],'ROLLTAINER')
        self.assertEqual(self.assignment.step(self.row(),[])['assigned_zone'],'ROLLTAINER')

    def test_score_uses_max_matching_point_count_per_zone(self):
        banks=self.banks(3,8)+[dict(zone='PALLET',inlier_ids=list(range(13)))]
        result=self.assignment.step(self.row(),banks)
        self.assertEqual(result['pallet_score'],13);self.assertEqual(result['rolltainer_score'],8)


if __name__=='__main__':unittest.main()
