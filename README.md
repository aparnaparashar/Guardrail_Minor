# Agent Sentinel – Runtime Telemetry Guardrail & Active Intervention Engine

> **Ultra-lightweight (0.004 ms) XGBoost telemetry classifier + Bayesian cost-sensitive intervention engine for protecting LLM agent trajectories at runtime.**

---

## Overview

Modern LLM agents operate in multi-step tool-calling loops (ReAct, Plan-and-Execute, etc.) where a single misstep—malformed arguments, infinite reasoning loops, or cascading tool errors—can silently consume thousands of API tokens before anyone notices.

**Agent Sentinel** is a **two-tier runtime guardrail** that sits between the agent's reasoning engine and its tool executor:

| Tier | Component | Latency | What It Catches |
|------|-----------|---------|-----------------|
| **1** | Static Pre-Flight Contract Validator | ~0 ms (deterministic) | Invalid tool names, malformed JSON args, missing required params, type mismatches — the **78.7% of failures** that crash at Step 1 |
| **2** | XGBoost Telemetry Detector + Bayesian Policy | **0.004 ms** | Repetition loops, error cascades, context drift, silent divergence — with **zero token overhead** |

When risk is detected, the sentinel doesn't just alert — it **actively intervenes**:

- **Steer** — Injects a recovery directive into the agent's prompt context
- **Rollback** — Reverts state to the last healthy checkpoint, pruning toxic observations
- **Circuit Break** — Aborts gracefully before fatal cost exhaustion

### Comparison with Prior Work

| System | Detection Latency | Token Cost | Cold-Start Coverage |
|--------|------------------|------------|---------------------|
| LLM Self-Reflection (GPT-4o) | ~1,200 ms | High (reflection tokens) | ❌ No |
| ESN + Semantic Embeddings (Dubey, 2025) | ~32 ms | Medium (embeddings) | ❌ No |
| **Agent Sentinel (Ours)** | **0.004 ms** | **Zero** | ✅ Yes (Tier-1) |

---

## Architecture

```
┌────────────────────────────────────────────────────────────────┐
│                        AgentSentinel                           │
│                                                                │
│  ┌─────────────────────────┐   ┌────────────────────────────┐  │
│  │  TIER-1: Pre-Flight     │   │  TIER-2: Telemetry         │  │
│  │  SchemaValidator        │   │  TelemetryFeatureExtractor  │  │
│  │  • Tool name registry   │   │  • 14 causal features      │  │
│  │  • JSON schema check    │   │  • Zero future lookahead   │  │
│  │  • Type constraints     │   │                            │  │
│  │  • Required params      │   │  TelemetryFailureDetector  │  │
│  └──────────┬──────────────┘   │  • XGBoost (0.004 ms)      │  │
│             │                  │  • Isotonic calibration     │  │
│             │ PASS             │                            │  │
│             ▼                  │  SentinelPolicy            │  │
│       Execute Tool ────────►   │  • Bayes θ* ≈ 0.17         │  │
│             │                  │  • Graded actions           │  │
│             │ Observation      └────────────┬───────────────┘  │
│             ▼                               │                  │
│  ┌──────────────────────────────────────────▼──────────────┐   │
│  │            InterventionEngine                           │   │
│  │  ALLOW → proceed    WARN_STEER → inject recovery prompt │   │
│  │  ROLLBACK_RETRY → revert state   CIRCUIT_BREAK → abort  │   │
│  └─────────────────────────────────────────────────────────┘   │
└────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
agent-guardrail-sentinel/
├── sentinel/                    # Core guardrail package
│   ├── __init__.py
│   ├── guardrail.py             # AgentSentinel — unified two-tier engine
│   ├── schema_validator.py      # Tier-1 static pre-flight contract checker
│   ├── features.py              # 14-signal causal telemetry feature extractor
│   ├── detector.py              # XGBoost + Isotonic risk predictor (0.004 ms)
│   ├── policy.py                # Bayesian cost-sensitive decision policy
│   └── interventions.py         # Active intervention engine (steer/rollback/circuit-break)
├── models/                      # Trained model weights
│   ├── xgboost_classifier.joblib
│   └── risk_calibrator_isotonic.joblib
├── agent/                       # Modular ReAct agent harness
│   ├── __init__.py
│   ├── react_agent.py           # Agent with optional sentinel integration
│   └── tools.py                 # Mock tool suite with schemas & failure modes
├── examples/
│   └── demo_unguarded_vs_guarded.py   # Side-by-side unguarded vs guarded demo
├── benchmarks/
│   └── benchmark_latency.py     # 1,000-iteration inference latency benchmark
├── tests/
│   ├── test_guardrail.py        # Unit tests for core sentinel components
│   └── test_interventions.py    # Unit tests for intervention engine
├── requirements.txt
└── README.md
```

---

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the Demo

```bash
python examples/demo_unguarded_vs_guarded.py
```

This runs a side-by-side comparison:
- **Unguarded Agent**: Falls into a repetitive database query loop, wastes all steps
- **Guarded Agent**: Sentinel's Tier-2 detects rising risk, injects steering prompt, agent recovers

### 3. Run Latency Benchmark

```bash
python benchmarks/benchmark_latency.py
```

Verifies sub-millisecond inference overhead across 1,000 iterations.

### 4. Run Tests

```bash
python -m pytest tests/ -v
```

---

## Usage in Your Own Agent

```python
from sentinel import AgentSentinel

# 1. Register your tools and their schemas
tool_schemas = {
    "web_search": {
        "required": ["query"],
        "properties": {"query": {"type": "string"}}
    }
}

sentinel = AgentSentinel(tool_registry=tool_schemas)

# 2. Before each tool call — Tier-1 pre-flight check
is_valid, error = sentinel.pre_flight_validate("web_search", {"query": "latest news"})
if not is_valid:
    print(f"Schema violation caught: {error}")

# 3. After each tool call — Tier-2 telemetry evaluation
result = sentinel.evaluate_step(
    current_step=3,
    trajectory_history=trajectory,
    latest_error=None,  # or the error string from tool execution
)

if result.should_halt:
    print("Circuit breaker tripped! Aborting safely.")
elif result.injected_prompt:
    # Feed this back into the agent's context to steer recovery
    agent_messages.append({"role": "system", "content": result.injected_prompt})
```

---

## Decision Thresholds

| Calibrated Risk | Action | Intervention |
|----------------|--------|--------------|
| < 0.17 | `ALLOW` | None — healthy trajectory |
| ≥ 0.17 | `WARN_STEER` | Inject recovery directive into prompt |
| ≥ 0.45 | `ROLLBACK_RETRY` | Revert to last healthy checkpoint |
| ≥ 0.75 | `CIRCUIT_BREAK` | Abort execution gracefully |
| 3+ consecutive errors | `CIRCUIT_BREAK` | Forced abort regardless of risk score |

The optimal threshold θ* ≈ 0.17 is derived from Bayesian decision theory with asymmetric costs (C_FP = 1.0, C_FN = 5.0), reflecting that missing a failure is 5× costlier than a false alarm.

---

## Authors

- Anamika Thakur, Anshika Sharma, Anya Jain, Aparna Parashar
- **Supervisor**: Prof. Seeja K. R., Department of CSE, IGDTUW

---

## License

Academic use only. Part of the IGDTUW Minor Project on Lightweight Telemetry Classifiers as Runtime Guardrails for LLM-Based Agents.
