"""Test-Time Scaling for Text-to-SQL: Execution-Guided Voting (Best-of-N) & Self-Repair.

Two orthogonal, zero-retraining inference-time techniques:
1. Execution-Guided Self-Consistency (EG-SC / Best-of-N Majority Voting):
   - Executes N sampled candidate SQL queries in the 4ms SQLite read-only sandbox.
   - Filters out syntax errors & schema hallucinations automatically.
   - Clusters executable candidates by canonical execution result equivalence (not string match)
     and picks the majority-voted execution result (preferring non-empty valid results).
2. 1-Turn Execution-Feedback Self-Repair:
   - If the selected candidate fails SQLite execution (e.g., `no such column`), feeds the
     exact SQLite error message back to the model for one targeted repair turn.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Callable

from src.prompts import build_repair_messages, extract_sql
from src.sql_executor import execute_sql_readonly, normalize_rows


def canonical_result_signature(rows: list[tuple[Any, ...]]) -> tuple[tuple[Any, ...], ...]:
    """Create a hashable, order-agnostic canonical signature for SQLite query results."""
    norm = normalize_rows(rows)
    # Sort by repr so mixed types (str, num, null) never raise TypeError
    return tuple(sorted(norm, key=repr))


def select_best_candidate_by_execution(
    candidates: list[str],
    db_path: str | Path,
    timeout_sec: float = 5.0,
    prefer_non_empty: bool = True,
) -> dict[str, Any]:
    """Select the highest-consensus executable SQL candidate via SQLite execution voting."""
    if not candidates:
        return {
            "best_response": "",
            "best_sql": "",
            "executable": False,
            "num_executable": 0,
            "vote_count": 0,
            "total_candidates": 0,
            "error": "No candidates provided",
            "error_category": "forbidden_or_empty",
        }

    evaluated: list[dict[str, Any]] = []
    for idx, resp in enumerate(candidates):
        sql = extract_sql(resp)
        res = execute_sql_readonly(db_path, sql, timeout_sec=timeout_sec)
        sig = canonical_result_signature(res.rows) if res.success else None
        evaluated.append(
            {
                "idx": idx,
                "response": resp,
                "sql": sql,
                "success": res.success,
                "non_empty": res.success and len(res.rows) > 0,
                "sig": sig,
                "error": res.error,
                "error_category": res.error_category,
            }
        )

    valid = [e for e in evaluated if e["success"]]
    if not valid:
        # Return candidate 0 (typically greedy) with its error for downstream self-repair
        first = evaluated[0]
        return {
            "best_response": first["response"],
            "best_sql": first["sql"],
            "executable": False,
            "num_executable": 0,
            "vote_count": 0,
            "total_candidates": len(candidates),
            "error": first["error"],
            "error_category": first["error_category"],
        }

    pool = valid
    if prefer_non_empty:
        non_empty_pool = [e for e in valid if e["non_empty"]]
        if non_empty_pool:
            pool = non_empty_pool

    sig_counts: Counter[Any] = Counter(e["sig"] for e in pool)
    # Pick signature with max votes; break ties by earliest appearance (favors candidate 0)
    best_sig = max(
        sig_counts.keys(),
        key=lambda s: (sig_counts[s], -min(e["idx"] for e in pool if e["sig"] == s)),
    )
    winner = next(e for e in pool if e["sig"] == best_sig)

    return {
        "best_response": winner["response"],
        "best_sql": winner["sql"],
        "executable": True,
        "num_executable": len(valid),
        "vote_count": sig_counts[best_sig],
        "total_candidates": len(candidates),
        "error": None,
        "error_category": "none",
    }


def apply_execution_self_repair(
    base_prompt: list[dict[str, str]],
    initial_selection: dict[str, Any],
    db_path: str | Path,
    generate_fn: Callable[[list[dict[str, str]]], str],
    max_repairs: int = 1,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """If SQL failed execution, feed exact SQLite error back to the model for repair."""
    result = dict(initial_selection)
    result["repaired"] = False
    result["repair_attempts"] = 0

    if result["executable"] or max_repairs <= 0:
        return result

    current_resp = result["best_response"]
    current_sql = result["best_sql"]
    current_err = result.get("error") or "Unknown SQLite error"

    for attempt in range(1, max_repairs + 1):
        repair_msgs = build_repair_messages(
            base_prompt=base_prompt,
            failed_response=current_resp,
            failed_sql=current_sql,
            sqlite_error=current_err,
        )
        repaired_resp = generate_fn(repair_msgs)
        repaired_sql = extract_sql(repaired_resp)
        exec_res = execute_sql_readonly(db_path, repaired_sql, timeout_sec=timeout_sec)

        result["repair_attempts"] = attempt
        current_resp = repaired_resp
        current_sql = repaired_sql
        current_err = exec_res.error or "Unknown SQLite error"

        if exec_res.success:
            result["best_response"] = repaired_resp
            result["best_sql"] = repaired_sql
            result["executable"] = True
            result["error"] = None
            result["error_category"] = "none"
            result["repaired"] = True
            return result

    # Keep the latest attempt's details even if still failing
    result["best_response"] = current_resp
    result["best_sql"] = current_sql
    result["error"] = current_err
    return result
