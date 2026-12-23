"""
Unit Tests for Agent Sentinel Core Guardrail Components.
"""

import unittest
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentinel.schema_validator import SchemaValidator
from sentinel.features import TelemetryFeatureExtractor
from sentinel.detector import TelemetryFailureDetector
from sentinel.policy import SentinelPolicy, DecisionAction
from sentinel.guardrail import AgentSentinel


class TestAgentSentinel(unittest.TestCase):

    def setUp(self):
        self.schemas = {
            "search": {
                "type": "function",
                "required": ["query"],
                "properties": {"query": {"type": "string"}}
            },
            "calc": {
                "type": "function",
                "required": ["val"],
                "properties": {"val": {"type": "integer"}}
            }
        }
        self.validator = SchemaValidator(tool_registry=self.schemas)
        self.extractor = TelemetryFeatureExtractor(max_budget=20)
        self.detector = TelemetryFailureDetector()
        self.policy = SentinelPolicy(warn_threshold=0.17, rollback_threshold=0.45)

    def test_schema_validator_valid(self):
        valid, err = self.validator.validate_tool_call("search", {"query": "python"})
        self.assertTrue(valid)
        self.assertIsNone(err)

    def test_schema_validator_unknown_tool(self):
        valid, err = self.validator.validate_tool_call("non_existent_tool", {})
        self.assertFalse(valid)
        self.assertIn("UnknownTool", err)

    def test_schema_validator_missing_param(self):
        valid, err = self.validator.validate_tool_call("search", {})
        self.assertFalse(valid)
        self.assertIn("MissingRequiredArgument", err)

    def test_schema_validator_type_mismatch(self):
        valid, err = self.validator.validate_tool_call("calc", {"val": "not_an_int"})
        self.assertFalse(valid)
        self.assertIn("TypeMismatch", err)

    def test_feature_extractor_shape(self):
        history = [
            {"step": 1, "node": "tool", "tool_name": "search", "success": True, "timestamp": 1.0, "content": "res"}
        ]
        feats = self.extractor.extract(history, current_step=1)
        self.assertEqual(feats.shape, (14,))
        self.assertEqual(feats.dtype, np.float32)

    def test_detector_inference(self):
        dummy_feats = np.zeros(14, dtype=np.float32)
        raw, cal = self.detector.predict_risk(dummy_feats)
        self.assertGreaterEqual(raw, 0.0)
        self.assertLessEqual(raw, 1.0)
        self.assertGreaterEqual(cal, 0.0)
        self.assertLessEqual(cal, 1.0)

    def test_policy_decisions(self):
        # Low risk -> ALLOW
        self.assertEqual(self.policy.decide(0.05), DecisionAction.ALLOW)
        # Medium risk -> WARN_STEER
        self.assertEqual(self.policy.decide(0.20), DecisionAction.WARN_STEER)
        # High risk -> ROLLBACK_RETRY
        self.assertEqual(self.policy.decide(0.50), DecisionAction.ROLLBACK_RETRY)
        # Critical risk -> CIRCUIT_BREAK
        self.assertEqual(self.policy.decide(0.80), DecisionAction.CIRCUIT_BREAK)
        # 3 consecutive errors -> CIRCUIT_BREAK
        self.assertEqual(self.policy.decide(0.10, consecutive_errors=3), DecisionAction.CIRCUIT_BREAK)

    def test_agent_sentinel_end_to_end(self):
        sentinel = AgentSentinel(tool_registry=self.schemas)
        history = [
            {"step": 1, "node": "tool", "tool_name": "search", "success": False, "error": "timeout", "timestamp": 1.0, "content": "timeout"}
        ]
        res = sentinel.evaluate_step(1, history, latest_error="timeout")
        self.assertIsNotNone(res.action)
        summary = sentinel.get_summary()
        self.assertEqual(summary["total_steps_monitored"], 1)


if __name__ == "__main__":
    unittest.main()
