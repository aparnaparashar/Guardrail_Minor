"""
Real-Time Causal Telemetry Feature Extractor.
Extracts 14 numeric features strictly up to step t with zero future lookahead.
"""

from typing import Dict, Any, List, Optional
import numpy as np


FEATURE_NAMES = [
    "step_ratio",
    "step_latency",
    "cum_latency",
    "tool_calls_count",
    "tool_error_count",
    "tool_error_rate",
    "consecutive_tool_errors",
    "repeat_tool_ratio",
    "latest_message_len",
    "avg_message_len",
    "token_expansion_ratio",
    "observation_error_flag",
    "lexical_diversity",
    "repetition_ngram_score",
]


class TelemetryFeatureExtractor:
    """Extracts strictly causal feature vectors from live trajectory history."""

    def __init__(self, max_budget: int = 20):
        self.max_budget = max_budget

    def extract(self, trajectory_history: List[Dict[str, Any]], current_step: int) -> np.ndarray:
        """
        Extract 14-feature vector strictly up to current_step.
        Returns a float32 numpy array of shape (14,).
        """
        visible_steps = [s for s in trajectory_history if s.get("step", 0) <= current_step]
        if not visible_steps:
            return np.zeros(len(FEATURE_NAMES), dtype=np.float32)

        curr = visible_steps[-1]
        step_ratio = min(1.0, float(current_step) / max(1.0, float(self.max_budget)))

        # Timing
        t0 = visible_steps[0].get("timestamp", 0.0)
        t_curr = curr.get("timestamp", t0)
        cum_latency = max(0.0, float(t_curr - t0))

        if len(visible_steps) > 1:
            t_prev = visible_steps[-2].get("timestamp", t_curr)
            step_latency = max(0.0, float(t_curr - t_prev))
        else:
            step_latency = 0.0

        # Tool metrics
        tool_calls = []
        tool_errors = 0
        consecutive_errors = 0

        for s in visible_steps:
            if s.get("node") == "tool" or s.get("tool_name"):
                tool_calls.append(s.get("tool_name", "unknown"))
                if s.get("success") is False or s.get("error"):
                    tool_errors += 1
                    consecutive_errors += 1
                else:
                    consecutive_errors = 0

        tool_calls_count = len(tool_calls)
        tool_error_rate = float(tool_errors) / max(1, tool_calls_count)

        if tool_calls_count > 0:
            unique_tools = len(set(tool_calls))
            repeat_tool_ratio = 1.0 - (float(unique_tools) / float(tool_calls_count))
        else:
            repeat_tool_ratio = 0.0

        obs_error_flag = 1.0 if (curr.get("success") is False or curr.get("error")) else 0.0

        # Message context metrics
        messages = [s.get("content", "") for s in visible_steps if s.get("content")]
        msg_lengths = [len(m) for m in messages]

        latest_message_len = float(msg_lengths[-1]) if msg_lengths else 0.0
        avg_message_len = float(np.mean(msg_lengths)) if msg_lengths else 0.0

        task_len = len(visible_steps[0].get("task", "")) if visible_steps else 100
        token_expansion_ratio = latest_message_len / max(1.0, float(task_len))

        # Lexical diversity & Repetition n-grams (rolling window of last 3 assistant messages)
        assistant_msgs = [s.get("content", "") for s in visible_steps if s.get("role") == "assistant" or s.get("node") == "agent"]
        window_msgs = assistant_msgs[-3:] if assistant_msgs else messages[-3:]

        lexical_diversity = self._compute_ttr(window_msgs)
        repetition_ngram_score = self._compute_repetition_trigrams(window_msgs)

        vector = np.array([
            step_ratio,
            step_latency,
            cum_latency,
            float(tool_calls_count),
            float(tool_errors),
            tool_error_rate,
            float(consecutive_errors),
            repeat_tool_ratio,
            latest_message_len,
            avg_message_len,
            token_expansion_ratio,
            obs_error_flag,
            lexical_diversity,
            repetition_ngram_score,
        ], dtype=np.float32)

        return vector

    def _compute_ttr(self, messages: List[str]) -> float:
        text = " ".join(messages).strip().lower()
        words = text.split()
        if not words:
            return 1.0
        unique_words = len(set(words))
        return float(unique_words) / float(len(words))

    def _compute_repetition_trigrams(self, messages: List[str]) -> float:
        text = " ".join(messages).strip().lower()
        words = text.split()
        if len(words) < 3:
            return 0.0
        trigrams = [tuple(words[i:i+3]) for i in range(len(words) - 2)]
        unique_trigrams = len(set(trigrams))
        return 1.0 - (float(unique_trigrams) / float(len(trigrams)))
