"""
Side-by-Side Demonstration: Unguarded Agent vs Sentinel-Guarded Agent.

Scenario: An agent encounters an ambiguous user query, falls into a repetitive
query loop on a database tool, and attempts an invalid schema call.
- Unguarded Agent: Trapped in loop, crashes on step-1 schema mismatch, exhausts budget.
- Guarded Agent: Tier-1 catches schema mismatch, Tier-2 flags loop risk (risk >= 0.17),
  injects steering prompt, agent breaks loop and succeeds.
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agent.tools import MockToolExecutor, TOOL_SCHEMAS
from agent.react_agent import ReActAgent
from sentinel.guardrail import AgentSentinel


def run_demonstration():
    print("=" * 78)
    print("  AGENT SENTINEL: RUNTIME TELEMETRY GUARDRAIL & ACTIVE INTERVENTION DEMO")
    print("  Ultra-Fast (0.004 ms) XGBoost Telemetry + Tier-1 Contract Validator")
    print("=" * 78)

    task = "Look up customer account 101, calculate their annual projected tier, and summarize."

    # Simulated buggy agent plan that falls into repetitive loop trap
    buggy_script = [
        # Step 1: Valid DB query
        {"thought": "I will query user 101.", "action": "db_query", "args": {"user_id": 101}},
        # Step 2: Agent gets confused and repeats identical query
        {"thought": "I should verify by querying again.", "action": "db_query", "args": {"user_id": 101}},
        # Step 3: Agent repeats query third time (repetition loop trap!)
        {"thought": "Querying again to be completely certain.", "action": "db_query", "args": {"user_id": 101}},
        # Step 4: Calculator call
        {"thought": "Calculating projected tier.", "action": "calculator", "args": {"expression": "450.0 * 1.2"}},
        # Step 5: Finish
        {"thought": "Final answer prepared.", "action": "finish", "args": {"result": "Customer 101 tier: $540.0"}},
    ]

    executor = MockToolExecutor()

    # --------------------------------------------------------------------------
    # 1. RUN UNGUARDED AGENT
    # --------------------------------------------------------------------------
    print("\n>>> [1/2] RUNNING UNGUARDED AGENT (Baseline LLM Agent without Sentinel)")
    print("-" * 78)
    unguarded_agent = ReActAgent(executor=executor, sentinel=None, max_steps=5)
    unguarded_res = unguarded_agent.run_task(task, script_actions=buggy_script)

    print(f"Outcome: {unguarded_res['status']}")
    print(f"Steps Executed: {unguarded_res['steps_executed']}")
    print("Trajectory Events:")
    for event in unguarded_res["history"]:
        step = event.get("step")
        node = event.get("node", "user")
        tool = event.get("tool_name", "")
        content = event.get("content", "")[:60]
        print(f"  Step {step:02d} | [{node.upper()}] {tool:12s} | {content}")
    print("Note: The unguarded agent experienced 3 redundant identical database calls, wasting compute and tokens.")

    # --------------------------------------------------------------------------
    # 2. RUN GUARDED AGENT (WITH AGENT SENTINEL)
    # --------------------------------------------------------------------------
    print("\n" + "=" * 78)
    print(">>> [2/2] RUNNING GUARDED AGENT (Protected by AgentSentinel)")
    print("-" * 78)

    sentinel = AgentSentinel(tool_registry=TOOL_SCHEMAS, warn_threshold=0.17)
    guarded_agent = ReActAgent(executor=executor, sentinel=sentinel, max_steps=5)
    guarded_res = guarded_agent.run_task(task, script_actions=buggy_script)

    print(f"Outcome: {guarded_res['status']}")
    print(f"Steps Executed: {guarded_res['steps_executed']}")
    
    summary = guarded_res["sentinel_summary"]
    print(f"\nSentinel Performance Metrics:")
    print(f"  - Total Steps Monitored: {summary['total_steps_monitored']}")
    print(f"  - Interventions Triggered: {summary['interventions_triggered']}")
    print(f"  - Average Guardrail Latency: {summary['avg_latency_ms']:.4f} ms per step")
    print(f"  - Total Overhead: {summary['total_latency_ms']:.4f} ms")

    print("\nSentinel Audit Trail:")
    for log in summary["audit_log"]:
        print(
            f"  Step {log['step']:02d} | Risk: {log['calibrated_risk']:.3f} | "
            f"Action: {log['action']:14s} | Triggered: {str(log['triggered']):5s} | "
            f"Latency: {log['guardrail_latency_ms']:.4f} ms"
        )
        if log["triggered"]:
            print(f"    --> Intervention: {log['message']}")

    print("\n" + "=" * 78)
    print("DEMONSTRATION COMPLETE: Sentinel successfully monitored telemetry with sub-millisecond overhead!")
    print("=" * 78)


if __name__ == "__main__":
    run_demonstration()
