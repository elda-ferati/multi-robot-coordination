import unittest

from recovery_event_triggered import RecoveringEventTriggered
from stress_event_triggered import fixture, run, warehouse


class RecoveryRegressionTests(unittest.TestCase):
    def test_original_livelock_seed_completes_safely(self):
        name = "idle_blockers"
        result = run(RecoveringEventTriggered, warehouse(name, 94400), 94400, 360, name)
        self.assertTrue(result["success"], result)
        self.assertEqual(result["completed"], 24)
        self.assertEqual(result["repeated_motion"], 0)

    def test_saturated_ring_stays_safe(self):
        result = run(RecoveringEventTriggered, fixture("saturated_cycle"), 0, 40,
                     "saturated_cycle")
        self.assertEqual(result["completed"], 0)
        self.assertEqual(result["collisions"], 0)
        self.assertFalse(result["safety"])
        self.assertFalse(result["error"])


if __name__ == "__main__":
    unittest.main()
