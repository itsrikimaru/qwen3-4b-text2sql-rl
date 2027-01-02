"""Multi-stage verifiable reward functions (RLVR) for TRL GRPOTrainer on Text-to-SQL."""

from __future__ import annotations

from pathlib import Path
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
    strict_score: float = 0.1,
    partial_score: float = 0.02,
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
    executable_score: float = 0.1,
    schema_hallucination_penalty: float = -0.15,
    forbidden_penalty: float = -0.1,
    timeout_sec: float = 5.0,
    **kwargs: Any,
) -> list[float]:
    """Lightweight execution guardrail calibrated to avoid Proxy-Reward Gaming.

    GRPO v1 diagnosis: A large executable/hallucination swing (+0.3 vs -0.25) relative
    to +1.0 EX encouraged overly conservative single-table SQL (Exec Rate 86.5% -> 88.0%,
    EX 68.0% -> 66.5%). In GRPO v2 we compress this guardrail to [+0.10, -0.15] while
    raising exact EX reward to +2.0.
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
    match_score: float = 2.0,
    partial_shape_score: float = 0.15,
    timeout_sec: float = 5.0,
    **kwargs: Any,
) -> list[float]:
    """Dominant RLVR reward: +2.0 for exact Execution Accuracy (EX) + dense shape bonus.

    If a query executes without error and returns the exact same column width & non-empty
    status as the gold result (but misses exact values), it receives a small dense shaping
    bonus (+0.15) to reduce zero-gradient batches on hard multi-table queries without
    overpowering exact EX (+2.0).
    """
    from src.sql_executor import execute_gold_cached

    rewards: list[float] = []
    for completion, path, gold in zip(completions, db_path, gold_sql):
        text = _completion_to_text(completion)
        pred_sql = extract_sql(text)
        if not pred_sql:
            rewards.append(0.0)
            continue
        verdict = check_sql_equivalence(path, pred_sql, gold, timeout_sec=timeout_sec)
        if verdict["execution_match"]:
            rewards.append(match_score)
        elif verdict["pred_executable"] and verdict["gold_valid"]:
            # Dense shaping: check if column count & non-empty cardinality align
            pred_res = execute_sql_readonly(path, pred_sql, timeout_sec=timeout_sec)
            gold_ok, gold_rows = execute_gold_cached(str(Path(path).resolve()), gold.strip(), timeout_sec)
            if (
                gold_ok
                and pred_res.success
                and len(pred_res.rows) > 0
                and len(gold_rows) > 0
                and len(pred_res.rows[0]) == len(gold_rows[0])
            ):
                rewards.append(partial_shape_score)
            else:
                rewards.append(0.0)
        else:
            rewards.append(0.0)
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


def strict_binary_rlvr_reward_func(
    completions: list[Any],
    db_path: list[str],
    gold_sql: list[str],
    timeout_sec: float = 5.0,
    **kwargs: Any,
) -> list[float]:
    """Minimal anti-hacking RLVR reward (DeepSeek-R1 / Arctic-Text2SQL-R1 recipe).

    Awards +1.0 ONLY when BOTH:
      1. Output strictly follows `<think>...</think><sql>...</sql>` (prevents GRPO v2
         format collapse where `<think>` was skipped for easy EX).
      2. SQLite execution output exactly matches gold SQL (prevents GRPO v1
         proxy-reward gaming where safe-but-wrong SQL collected syntax rewards).
    """
    rewards: list[float] = []
    for completion, path, gold in zip(completions, db_path, gold_sql):
        text = _completion_to_text(completion)
        if not check_format(text)["strict"]:
            rewards.append(0.0)
            continue
        pred_sql = extract_sql(text)
        if not pred_sql:
            rewards.append(0.0)
            continue
        verdict = check_sql_equivalence(path, pred_sql, gold, timeout_sec=timeout_sec)
        rewards.append(1.0 if verdict["execution_match"] else 0.0)
    return rewards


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
