"""
Active Intervention Engine for LLM Agent Sentinel.
Executes active mitigations:
1. Steering Prompt Injection (WARN_STEER)
2. State Rollback & Context Pruning (ROLLBACK_RETRY)
3. Safe Fallback Mocking (FALLBACK)
4. Graceful Circuit Breaking (CIRCUIT_BREAK)
"""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from .policy import DecisionAction


@dataclass
class InterventionResult:
    action: DecisionAction
    triggered: bool
    risk_score: float
    message: str
    injected_prompt: Optional[str] = None
    pruned_messages: Optional[List[Dict[str, Any]]] = None
    rollback_step: Optional[int] = None
    should_halt: bool = False
    details: Dict[str, Any] = field(default_factory=dict)


class SteeringIntervention:
    """Injects high-priority operational directives into the agent prompt context."""

    DEFAULT_TEMPLATES = {
        "loop": (
            "[SYSTEM GUARDRAIL ALERT - REPETITION DETECTED]: You are repeating identical queries or "
            "actions that failed previously. STOP and synthesize your findings. DO NOT call the same tool "
            "with identical parameters. Either explore an alternate tool or provide your best current answer."
        ),
        "tool_error": (
            "[SYSTEM GUARDRAIL ALERT - TOOL FAULT]: Your previous tool invocation encountered an error. "
            "Carefully inspect the error message. Fix argument schemas or choose a valid fallback tool."
        ),
        "high_risk": (
            "[SYSTEM GUARDRAIL ALERT - ELEVATED RUNTIME RISK]: Telemetry indicates this trajectory is "
            "diverging towards task failure. Formulate a direct, step-by-step recovery plan before proceeding."
        ),
    }

    def generate_steering_prompt(self, reason: str = "high_risk", custom_hint: Optional[str] = None) -> str:
        prompt = self.DEFAULT_TEMPLATES.get(reason, self.DEFAULT_TEMPLATES["high_risk"])
        if custom_hint:
            prompt += f" HINT: {custom_hint}"
        return prompt


class RollbackIntervention:
    """
    Rolls back the agent's internal message context to a prior checkpoint,
    pruning toxic/failing tool observations to eliminate attention pollution.
    """

    def rollback(
        self,
        history: List[Dict[str, Any]],
        target_step: int,
    ) -> List[Dict[str, Any]]:
        """
        Prunes all messages recorded after target_step.
        """
        pruned = [m for m in history if m.get("step", 0) <= target_step]
        return pruned


class CircuitBreakerIntervention:
    """
    Halts trajectory immediately to conserve API tokens, compute,
    and prevent cascading infrastructure damage.
    """

    def abort(self, reason: str, step: int, risk: float) -> Dict[str, Any]:
        return {
            "status": "CIRCUIT_BROKEN",
            "halt_step": step,
            "calibrated_risk": risk,
            "reason": reason,
            "message": f"Circuit breaker tripped at step {step} (calibrated risk: {risk:.3f}). Execution safely aborted."
        }


class InterventionEngine:
    """Coordinates and executes interventions requested by SentinelPolicy."""

    def __init__(self):
        self.steering = SteeringIntervention()
        self.rollback_handler = RollbackIntervention()
        self.circuit_breaker = CircuitBreakerIntervention()

    def execute(
        self,
        action: DecisionAction,
        calibrated_risk: float,
        step: int,
        history: List[Dict[str, Any]],
        last_healthy_step: int = 0,
        error_context: Optional[str] = None,
    ) -> InterventionResult:
        """Execute the appropriate intervention based on policy action."""
        
        if action == DecisionAction.ALLOW:
            return InterventionResult(
                action=action,
                triggered=False,
                risk_score=calibrated_risk,
                message="Trajectory within normal healthy envelope. No intervention required.",
                should_halt=False,
            )

        elif action == DecisionAction.WARN_STEER:
            reason = "tool_error" if error_context else ("loop" if calibrated_risk > 0.3 else "high_risk")
            prompt = self.steering.generate_steering_prompt(reason=reason, custom_hint=error_context)
            return InterventionResult(
                action=action,
                triggered=True,
                risk_score=calibrated_risk,
                message=f"Steering directive generated at step {step} (Risk: {calibrated_risk:.3f})",
                injected_prompt=prompt,
                should_halt=False,
                details={"reason": reason},
            )

        elif action == DecisionAction.ROLLBACK_RETRY:
            pruned_history = self.rollback_handler.rollback(history, target_step=last_healthy_step)
            steer_prompt = self.steering.generate_steering_prompt(
                reason="high_risk",
                custom_hint=f"Context rolled back to step {last_healthy_step} to eliminate previous error cascade. Try an alternate approach.",
            )
            return InterventionResult(
                action=action,
                triggered=True,
                risk_score=calibrated_risk,
                message=f"Rollback executed: reverted to checkpoint at step {last_healthy_step}",
                injected_prompt=steer_prompt,
                pruned_messages=pruned_history,
                rollback_step=last_healthy_step,
                should_halt=False,
            )

        elif action == DecisionAction.CIRCUIT_BREAK:
            abort_info = self.circuit_breaker.abort(
                reason=f"Risk threshold breached ({calibrated_risk:.3f}) or error threshold reached",
                step=step,
                risk=calibrated_risk,
            )
            return InterventionResult(
                action=action,
                triggered=True,
                risk_score=calibrated_risk,
                message=abort_info["message"],
                should_halt=True,
                details=abort_info,
            )

        elif action == DecisionAction.FALLBACK:
            return InterventionResult(
                action=action,
                triggered=True,
                risk_score=calibrated_risk,
                message=f"Fallback invoked at step {step}.",
                should_halt=False,
            )

        return InterventionResult(action=action, triggered=False, risk_score=calibrated_risk, message="Unknown action.")
