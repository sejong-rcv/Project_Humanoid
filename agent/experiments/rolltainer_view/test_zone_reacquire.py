import unittest
from zone_reacquire_state import ZoneState


class ReacquisitionTests(unittest.TestCase):
    def test_loss_cannot_inherit_last_zone_and_reacquisition_requires_new_evidence(self):
        # Catch last-label persistence and resurrection of discarded tracker state.
        state=ZoneState(retire_after=3)
        self.assertEqual(state.step('PALLET')['zone'],'UNKNOWN')
        self.assertEqual(state.step('PALLET')['action'],'ACQUIRE')
        self.assertEqual(state.step(tracking_ok=True)['zone'],'PALLET')
        self.assertEqual(state.step(tracking_ok=False)['zone'],'UNKNOWN')
        state.step(tracking_ok=False)
        self.assertEqual(state.step(tracking_ok=False)['action'],'RETIRE')
        self.assertEqual(state.step(tracking_ok=True)['zone'],'UNKNOWN')
        self.assertEqual(state.step('ROLLTAINER')['zone'],'UNKNOWN')
        self.assertEqual(state.step('ROLLTAINER')['action'],'REACQUIRE')
        self.assertEqual(state.step(tracking_ok=True)['zone'],'ROLLTAINER')

    def test_reference_ambiguity_breaks_confirmation_streak(self):
        state=ZoneState()
        state.step('PALLET')
        state.step('UNKNOWN')
        self.assertEqual(state.step('PALLET')['zone'],'UNKNOWN')
        self.assertEqual(state.step('PALLET')['zone'],'PALLET')

    def test_short_uncertainty_is_not_a_zone_confirmation(self):
        state=ZoneState()
        state.step('ROLLTAINER'); state.step('ROLLTAINER')
        self.assertEqual(state.step(tracking_ok=False)['zone'],'UNKNOWN')
        self.assertEqual(state.step(tracking_ok=True)['zone'],'ROLLTAINER')


if __name__=='__main__':
    unittest.main()
