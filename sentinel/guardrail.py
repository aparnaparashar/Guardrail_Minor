"""
Main Agent Sentinel Guardrail.
Unified Two-Tier Active Intervention Guardrail:
- Tier 1: Static Pre-Flight Contract & Schema Validator (fixes cold-start step-1 crashes)
- Tier 2: Real-time 0.004 ms Telemetry Failure Detector + Bayesian Cost-Sensitive Intervention Engine
"""

import time
from typing import Dict, Any, List, Optional, Tuple

from .schema_validator import SchemaValidator
from .features import TelemetryFeatureExtractor
from .detector import TelemetryFailureDetector
from .policy import SentinelPolicy, DecisionAction
from .interventions import InterventionEngine, InterventionResult


class AgentSentinel:
    """
    Unified Runtime Guardrail & Intervention Engine for LLM Agents.
    
    Protects multi-step agent trajectories from:
    1. Pre-flight schema/contract mismatches (Step-1 failures)
    2. Infinite repetition / reasoning loops
    3. Tool error cascades
    4. Silent divergence and context drift
    """

    def __init__(
        self,
        tool_registry: Optional[Dict[str, Dict[str, Any]]] = None,
        model_path: Optional[str] = None,
        calibrator_path: Optional[str] = None,
        max_budget: int = 20,
        warn_threshold: float = 0.17,
        rollback_threshold: float = 0.45,
        abort_threshold: float = 0.75,
        max_consecutive_errors: int = 3,
    ):
        # Tier 1: Static Pre-Flight Validator
        self.schema_validator = SchemaValidator(tool_registry=tool_registry)

        # Tier 2: Real-time Telemetry Components
        self.feature_extractor = TelemetryFeatureExtractor(max_budget=max_budget)
        self.detector = TelemetryFailureDetector(
            model_path=model_path,
            calibrator_path=calibrator_path
        )
        self.policy = SentinelPolicy(
            warn_threshold=warn_threshold,
            rollback_threshold=rollback_threshold,
            abort_threshold=abort_threshold,
            max_consecutive_errors=max_consecutive_errors,
        )
        self.intervention_engine = InterventionEngine()

        # Runtime State Tracking
        self.last_healthy_step = 0
        self.consecutive_errors = 0
        self.intervention_log: List[Dict[str, Any]] = []
        self.total_guardrail_latency_ms = 0.0

    def register_tool(self, name: str, schema: Dict[str, Any]):
        """Register a tool and schema for Tier-1 pre-flight contract validation."""
        self.schema_validator.register_tool(name, schema)

    def pre_flight_validate(self, tool_name: str, arguments: Any) -> Tuple[bool, Optional[str]]:
        """
        Tier-1 Check: Fast static validation before executing a tool.
        Returns: (is_valid, error_message)
        """
        return self.schema_validator.validate_tool_call(tool_name, arguments)

    def evaluate_step(
        self,
        current_step: int,
        trajectory_history: List[Dict[str, Any]],
        latest_error: Optional[str] = None,
    ) -> InterventionResult:
        """
        Tier-2 Check: Real-time telemetry evaluation on each trajectory step.
        Extracts 14 features, computes calibrated failure risk, evaluates policy,
        and returns the required active intervention.
        """
        t0 = time.perf_counter()

        # Update error state
        if latest_error:
            self.consecutive_errors += 1
        else:
            self.consecutive_errors = 0
            self.last_healthy_step = current_step

        # Step 1: Feature Extraction
        features = self.feature_extractor.extract(trajectory_history, current_step)

        # Step 2: Risk Inference (<0.01 ms)
        raw_risk, calibrated_risk = self.detector.predict_risk(features)

        # Step 3: Policy Decision
        action = self.policy.decide(
            calibrated_risk=calibrated_risk,
            consecutive_errors=self.consecutive_errors
        )

        # Step 4: Intervention Execution
        result = self.intervention_engine.execute(
            action=action,
            calibrated_risk=calibrated_risk,
            step=current_step,
            history=trajectory_history,
            last_healthy_step=self.last_healthy_step,
            error_context=latest_error,
        )

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_guardrail_latency_ms += dt_ms

        # Audit logging
        self.intervention_log.append({
            "step": current_step,
            "raw_risk": raw_risk,
            "calibrated_risk": calibrated_risk,
            "action": action.value,
            "triggered": result.triggered,
            "guardrail_latency_ms": dt_ms,
            "message": result.message,
        })

        return result

    def get_summary(self) -> Dict[str, Any]:
        """Returns runtime execution metrics and intervention audit trail."""
        total_steps = len(self.intervention_log)
        avg_latency = (
            self.total_guardrail_latency_ms / max(1, total_steps)
            if total_steps > 0 else 0.0
        )
        interventions_triggered = sum(1 for entry in self.intervention_log if entry["triggered"])
        
        return {
            "total_steps_monitored": total_steps,
            "interventions_triggered": interventions_triggered,
            "avg_latency_ms": avg_latency,
            "total_latency_ms": self.total_guardrail_latency_ms,
            "audit_log": self.intervention_log,
        }
