"""
Cost-Sensitive Decision Policy Engine.
Uses Bayesian decision theory: theta* = C_FP / (C_FN + C_FP) ~ 0.17
Determines graded intervention actions based on calibrated risk.
"""

from enum import Enum
from typing import Dict, Any


class DecisionAction(str, Enum):
    ALLOW = "ALLOW"                      # Healthy run, proceed normally
    WARN_STEER = "WARN_STEER"            # Inject steering guidance into prompt
    ROLLBACK_RETRY = "ROLLBACK_RETRY"    # Revert state to last healthy step and prune error
    FALLBACK = "FALLBACK"                # Reroute to safe alternative mock
    CIRCUIT_BREAK = "CIRCUIT_BREAK"      # Abort gracefully before fatal collapse / cost exhaustion


class SentinelPolicy:
    """Cost-sensitive decision policy for runtime interventions."""

    def __init__(
        self,
        cost_fp: float = 1.0,
        cost_fn: float = 5.0,
        warn_threshold: float = 0.17,
        rollback_threshold: float = 0.45,
        abort_threshold: float = 0.75,
        max_consecutive_errors: int = 3,
    ):
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        # Optimal Bayes alert threshold
        self.bayes_optimal_threshold = cost_fp / (cost_fn + cost_fp)
        
        self.warn_threshold = warn_threshold
        self.rollback_threshold = rollback_threshold
        self.abort_threshold = abort_threshold
        self.max_consecutive_errors = max_consecutive_errors

    def decide(self, calibrated_risk: float, consecutive_errors: int = 0) -> DecisionAction:
        """Map risk and error persistence to a graded intervention action."""
        if consecutive_errors >= self.max_consecutive_errors:
            return DecisionAction.CIRCUIT_BREAK

        if calibrated_risk >= self.abort_threshold:
            return DecisionAction.CIRCUIT_BREAK
        elif calibrated_risk >= self.rollback_threshold:
            return DecisionAction.ROLLBACK_RETRY
        elif calibrated_risk >= self.warn_threshold:
            return DecisionAction.WARN_STEER
        else:
            return DecisionAction.ALLOW
