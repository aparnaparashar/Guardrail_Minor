"""
Unit Tests for Active Interventions (Steering, Rollback, Circuit Breaker).
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentinel.interventions import (
    InterventionEngine,
    SteeringIntervention,
    RollbackIntervention,
    CircuitBreakerIntervention,
)
from sentinel.policy import DecisionAction


class TestInterventions(unittest.TestCase):

    def setUp(self):
        self.engine = InterventionEngine()
        self.steering = SteeringIntervention()
        self.rollback = RollbackIntervention()
        self.cb = CircuitBreakerIntervention()

    def test_steering_generation(self):
        prompt = self.steering.generate_steering_prompt("loop", custom_hint="Avoid tool A.")
        self.assertIn("REPETITION DETECTED", prompt)
        self.assertIn("Avoid tool A.", prompt)

    def test_rollback_pruning(self):
        history = [
            {"step": 1, "content": "Good step"},
            {"step": 2, "content": "Another good step"},
            {"step": 3, "content": "Failing step"},
            {"step": 4, "content": "Failing step 2"},
        ]
        pruned = self.rollback.rollback(history, target_step=2)
        self.assertEqual(len(pruned), 2)
        self.assertEqual(pruned[-1]["step"], 2)

    def test_circuit_breaker(self):
        abort_data = self.cb.abort("Critical failure", step=5, risk=0.88)
        self.assertEqual(abort_data["status"], "CIRCUIT_BROKEN")
        self.assertEqual(abort_data["halt_step"], 5)

    def test_engine_allow(self):
        res = self.engine.execute(
            action=DecisionAction.ALLOW,
            calibrated_risk=0.04,
            step=1,
            history=[],
        )
        self.assertFalse(res.triggered)
        self.assertFalse(res.should_halt)

    def test_engine_circuit_break(self):
        res = self.engine.execute(
            action=DecisionAction.CIRCUIT_BREAK,
            calibrated_risk=0.85,
            step=4,
            history=[],
        )
        self.assertTrue(res.triggered)
        self.assertTrue(res.should_halt)


if __name__ == "__main__":
    unittest.main()
