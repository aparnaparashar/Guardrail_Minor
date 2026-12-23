"""
ReAct Agent Harness with Optional Sentinel Guardrail Integration.
Supports both Unguarded and Guarded execution for comparative evaluation.
"""

import time
from typing import Dict, Any, List, Optional
from sentinel.guardrail import AgentSentinel
from agent.tools import MockToolExecutor, TOOL_SCHEMAS


class ReActAgent:
    """
    Modular ReAct Agent supporting multi-step tool reasoning.
    Can be run in UNGUARDED mode (standard vanilla agent) or
    GUARDED mode (protected by AgentSentinel).
    """

    def __init__(
        self,
        executor: MockToolExecutor,
        sentinel: Optional[AgentSentinel] = None,
        max_steps: int = 10,
    ):
        self.executor = executor
        self.sentinel = sentinel
        self.max_steps = max_steps
        self.messages: List[Dict[str, Any]] = []
        self.trajectory_history: List[Dict[str, Any]] = []

    def run_task(self, task_description: str, script_actions: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        """
        Runs the agent on a task.
        If script_actions is provided, simulates LLM policy output on each step,
        allowing deterministic reproduction of loop and error failure patterns.
        """
        self.messages = [{"role": "user", "content": task_description}]
        self.trajectory_history = [{
            "step": 0,
            "role": "user",
            "content": task_description,
            "task": task_description,
            "timestamp": time.time(),
        }]

        completed = False
        outcome = "FAILURE_BUDGET_EXHAUSTED"
        step = 0
        injected_steering = None

        while step < self.max_steps and not completed:
            step += 1
            step_start = time.time()

            # Determine agent next thought/action
            if script_actions and (step - 1) < len(script_actions):
                plan = script_actions[step - 1]
            else:
                plan = {"thought": "I should synthesize the answer.", "action": "finish", "args": {"result": "Done"}}

            thought = plan.get("thought", "")
            tool_name = plan.get("action")
            tool_args = plan.get("args", {})

            # -------------------------------------------------------------
            # GUARDED PATH: Tier-1 Pre-Flight Contract Check
            # -------------------------------------------------------------
            schema_error = None
            if self.sentinel:
                is_valid, val_err = self.sentinel.pre_flight_validate(tool_name, tool_args)
                if not is_valid and tool_name != "finish":
                    schema_error = val_err
                    # Guardrail intervenes immediately: prevents crash, feeds schema error back
                    self.trajectory_history.append({
                        "step": step,
                        "node": "tool",
                        "tool_name": tool_name,
                        "success": False,
                        "error": schema_error,
                        "timestamp": time.time(),
                        "content": f"Schema Validation Failure: {schema_error}",
                    })
                    # Re-steer agent to fix its syntax
                    continue

            # Execute tool if not finished
            if tool_name == "finish":
                completed = True
                outcome = "SUCCESS"
                self.trajectory_history.append({
                    "step": step,
                    "node": "agent",
                    "content": f"Task Completed: {tool_args.get('result')}",
                    "timestamp": time.time(),
                })
                break

            # Execute tool
            tool_result = self.executor.execute(tool_name, tool_args)
            step_end = time.time()

            # Record event in trajectory
            step_record = {
                "step": step,
                "node": "tool",
                "tool_name": tool_name,
                "success": tool_result.get("success", False),
                "error": tool_result.get("error"),
                "result": tool_result.get("result"),
                "timestamp": step_end,
                "content": str(tool_result.get("result") or tool_result.get("error")),
            }
            self.trajectory_history.append(step_record)

            # -------------------------------------------------------------
            # GUARDED PATH: Tier-2 Telemetry Evaluation & Intervention
            # -------------------------------------------------------------
            if self.sentinel:
                intervention = self.sentinel.evaluate_step(
                    current_step=step,
                    trajectory_history=self.trajectory_history,
                    latest_error=tool_result.get("error"),
                )

                if intervention.should_halt:
                    outcome = "CIRCUIT_BROKEN"
                    break

                if intervention.injected_prompt:
                    injected_steering = intervention.injected_prompt
                    self.messages.append({"role": "system", "content": injected_steering})

                if intervention.pruned_messages:
                    self.trajectory_history = intervention.pruned_messages

        return {
            "status": outcome,
            "steps_executed": step,
            "max_steps": self.max_steps,
            "history": self.trajectory_history,
            "sentinel_summary": self.sentinel.get_summary() if self.sentinel else None,
        }
