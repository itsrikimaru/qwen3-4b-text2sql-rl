"""Multi-stage verifiable reward functions (RLVR) for TRL GRPOTrainer on Text-to-SQL."""

from __future__ import annotations

import re
from typing import Any

from src.prompts import check_format, extract_sql, extract_thinking
from src.sql_executor import check_sql_equivalence, execute_sql_readonly


def _completion_to_text(completion: Any) -> str:
    """Normalize TRL completion inputs (string or conversational message list)."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        last = completion[-1]
        if isinstance(last, dict) and "content" in last:
            return str(last["content"])
    if isinstance(completion, dict) and "content" in completion:
        return str(completion["content"])
    return str(completion)


def format_reward_func(
    completions: list[Any],
    strict_score: float = 0.2,
    partial_score: float = 0.05,
    **kwargs: Any,
) -> list[float]:
    """Reward adherence to the <think>...</think><sql>...</sql> structured format."""
    rewards: list[float] = []
    for completion in completions:
        text = _completion_to_text(completion)
        status = check_format(text)
        if status["strict"]:
            rewards.append(strict_score)
        elif status["has_sql"]:
            rewards.append(partial_score)
        else:
            rewards.append(0.0)
    return rewards


def sql_syntax_reward_func(
    completions: list[Any],
    db_path: list[str],
    executable_score: float = 0.3,
    schema_hallucination_penalty: float = -0.25,
    forbidden_penalty: float = -0.1,
    timeout_sec: float = 5.0,
    **kwargs: Any,
) -> list[float]:
    """Reward executable SQL and explicitly penalize cross-DB schema hallucinations.

    Error-driven design: Stage-1 SFT eliminated syntax errors (22 -> 0) but shifted
    failures toward `schema_hallucination` (2 -> 27). Applying a targeted negative
    penalty whenever SQLite reports missing tables/columns teaches strict grounding.
    """
    rewards: list[float] = []
    for completion, path in zip(completions, db_path):
        text = _completion_to_text(completion)
        sql = extract_sql(text)
        if not sql:
            rewards.append(forbidden_penalty)
            continue
        res = execute_sql_readonly(path, sql, timeout_sec=timeout_sec)
        if res.success:
            rewards.append(executable_score)
        elif res.error_category == "schema_hallucination":
            rewards.append(schema_hallucination_penalty)
        elif res.error_category == "forbidden_or_empty":
            rewards.append(forbidden_penalty)
        else:
            rewards.append(0.0)
    return rewards


def sql_execution_reward_func(
    completions: list[Any],
    db_path: list[str],
    gold_sql: list[str],
    match_score: float = 1.0,
    timeout_sec: float = 5.0,
    **kwargs: Any,
) -> list[float]:
    """Primary RLVR reward: +1.0 iff SQLite execution output matches gold SQL (EX)."""
    rewards: list[float] = []
    for completion, path, gold in zip(completions, db_path, gold_sql):
        text = _completion_to_text(completion)
        pred_sql = extract_sql(text)
        if not pred_sql:
            rewards.append(0.0)
            continue
        verdict = check_sql_equivalence(path, pred_sql, gold, timeout_sec=timeout_sec)
        rewards.append(match_score if verdict["execution_match"] else 0.0)
    return rewards


def _repetition_ratio(text: str, ngram: int = 5) -> float:
    """Detect degenerate repetition loops (a common RL Reward Hacking artifact)."""
    tokens = re.findall(r"\w+", text.lower())
    if len(tokens) < ngram * 2:
        return 0.0
    grams = [tuple(tokens[i : i + ngram]) for i in range(len(tokens) - ngram + 1)]
    unique_ratio = len(set(grams)) / max(len(grams), 1)
    return max(0.0, 1.0 - unique_ratio)


def length_and_repetition_penalty_func(
    completions: list[Any],
    max_think_chars: int = 1000,
    max_penalty: float = 0.2,
    **kwargs: Any,
) -> list[float]:
    """Softly penalize overthinking and repetitive looping to keep latency low."""
    penalties: list[float] = []
    for completion in completions:
        text = _completion_to_text(completion)
        think = extract_thinking(text) or text
        penalty = 0.0

        # Over-length soft penalty
        if len(think) > max_think_chars:
            overflow = min(1.0, (len(think) - max_think_chars) / max_think_chars)
            penalty += overflow * (max_penalty * 0.6)

        # Repetition penalty
        rep = _repetition_ratio(think)
        if rep > 0.35:
            penalty += min(1.0, (rep - 0.35) / 0.4) * (max_penalty * 0.4)

        penalties.append(-round(min(max_penalty, penalty), 4))
    return penalties


def compute_detailed_rewards(
    completion: Any,
    db_path: str,
    gold_sql: str,
    timeout_sec: float = 5.0,
) -> dict[str, float]:
    """Convenience helper to inspect each reward component on a single example."""
    r_fmt = format_reward_func([completion])[0]
    r_syn = sql_syntax_reward_func([completion], db_path=[db_path], timeout_sec=timeout_sec)[0]
    r_ex = sql_execution_reward_func(
        [completion], db_path=[db_path], gold_sql=[gold_sql], timeout_sec=timeout_sec
    )[0]
    r_len = length_and_repetition_penalty_func([completion])[0]
    return {
        "format": r_fmt,
        "syntax": r_syn,
        "execution": r_ex,
        "length_penalty": r_len,
        "total": round(r_fmt + r_syn + r_ex + r_len, 4),
    }
