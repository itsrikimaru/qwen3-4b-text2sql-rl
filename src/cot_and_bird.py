"""True-CoT data ingestion (SynSQL-2.5M) and BIRD-SQL Mini-Dev benchmark utilities.

1. Streams real step-by-step Chain-of-Thought trajectories from `seeklhy/SynSQL-2.5M`
   (OmniSQL VLDB dataset) and formats them into our unified `<think>...</think><sql>...</sql>`
   schema without downloading multi-gigabyte archives.
2. Prepares the industry-grade `BIRD-SQL Mini-Dev` benchmark (500 real-world dirty-data
   SQLite questions with external domain `evidence` and difficulty tiers).
3. Computes difficulty-stratified Execution Accuracy (`simple` / `moderate` / `challenging`).
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from src.data_prep import build_schema_cache, is_hard_sql
from src.prompts import build_chat_messages, clean_sql, format_assistant_target
from src.sql_executor import execute_sql_readonly, is_read_only_query


def _first_nonempty(row: dict[str, Any], keys: tuple[str, ...]) -> str:
    for k in keys:
        val = row.get(k)
        if val is not None and str(val).strip():
            return str(val).strip()
    return ""


def format_synsql_record(
    raw_row: dict[str, Any],
    idx: int = 0,
    max_schema_chars: int = 4000,
    min_cot_chars: int = 60,
    max_cot_chars: int = 1600,
) -> dict[str, Any] | None:
    """Convert a raw SynSQL-2.5M row into a unified True-CoT SFT chat record.

    Returns None if required fields are missing or CoT/schema exceeds length budgets.
    """
    question = _first_nonempty(raw_row, ("question", "nl_question", "prompt"))
    schema = _first_nonempty(raw_row, ("schema", "database", "ddl", "db_schema", "context"))
    sql = clean_sql(_first_nonempty(raw_row, ("sql", "query", "SQL", "gold_sql")))
    cot = _first_nonempty(raw_row, ("cot", "thought", "reasoning", "cot_solution", "chain_of_thought"))
    evidence = _first_nonempty(raw_row, ("external_knowledge", "evidence", "knowledge"))
    db_id = _first_nonempty(raw_row, ("db_id", "database_name")) or f"synsql_{idx}"

    if not question or not schema or not sql or len(cot) < min_cot_chars:
        return None
    if len(schema) > max_schema_chars:
        return None
    if len(cot) > max_cot_chars:
        cot = cot[:max_cot_chars].rsplit(".", 1)[0].strip() + "."

    assistant_target = format_assistant_target(sql=sql, reasoning=cot)
    messages = build_chat_messages(
        question=question,
        schema=schema,
        db_id=db_id,
        evidence=evidence or None,
        assistant_content=assistant_target,
    )
    return {
        "id": f"synsql_{idx}",
        "source": "synsql_2.5m",
        "db_id": db_id,
        "is_hard": is_hard_sql(sql),
        "cot_chars": len(cot),
        "messages": messages,
    }


def format_gretel_cot_record(
    raw_row: dict[str, Any],
    idx: int = 0,
    max_schema_chars: int = 3600,
    min_cot_chars: int = 40,
) -> dict[str, Any] | None:
    """Convert a lightweight Parquet `gretelai/synthetic_text_to_sql` row into True-CoT SFT format.

    Filters strictly to read-only analytical SELECT queries and builds a rich multi-step
    `<think>` reasoning trace from domain context + complexity + SQL explanation.
    """
    question = _first_nonempty(raw_row, ("sql_prompt", "question"))
    schema = _first_nonempty(raw_row, ("sql_context", "schema"))
    sql = clean_sql(_first_nonempty(raw_row, ("sql", "query")))
    explanation = _first_nonempty(raw_row, ("sql_explanation", "explanation"))
    domain = _first_nonempty(raw_row, ("domain",))
    complexity = _first_nonempty(raw_row, ("sql_complexity",))
    task_type = _first_nonempty(raw_row, ("sql_task_type",))

    if not question or not schema or not sql or len(explanation) < min_cot_chars:
        return None
    if len(schema) > max_schema_chars:
        return None
    # Strictly exclude DDL / INSERT / UPDATE / DELETE tasks
    if task_type and "analytics" not in task_type.lower() and "reporting" not in task_type.lower():
        if not sql.upper().startswith(("SELECT", "WITH")):
            return None
    if not is_read_only_query(sql):
        return None

    parts: list[str] = []
    if domain:
        parts.append(f"Domain: {domain}.")
    if complexity:
        parts.append(f"Query pattern: {complexity}.")
    parts.append(f"Plan: {explanation}")
    cot = " ".join(parts)

    assistant_target = format_assistant_target(sql=sql, reasoning=cot)
    messages = build_chat_messages(
        question=question,
        schema=schema,
        db_id=domain.lower().replace(" ", "_") if domain else f"gretel_{idx}",
        assistant_content=assistant_target,
    )
    return {
        "id": f"gretel_{raw_row.get('id', idx)}",
        "source": "gretel_synthetic_sql",
        "db_id": domain or f"gretel_{idx}",
        "is_hard": is_hard_sql(sql),
        "cot_chars": len(cot),
        "messages": messages,
    }


def prepare_bird_eval_records(
    raw_examples: list[dict[str, Any]],
    db_dir: Path,
    sample_rows: int = 2,
    max_schema_chars: int = 4500,
    verify_gold_execution: bool = True,
    timeout_sec: float = 10.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Build BIRD-SQL evaluation records with explicit FK DDL, sample rows, and evidence."""
    db_ids = {str(ex["db_id"]) for ex in raw_examples if ex.get("db_id")}
    schema_cache = build_schema_cache(
        db_dir=db_dir,
        db_ids=db_ids,
        sample_rows=sample_rows,
        max_chars=max_schema_chars,
    )

    stats = {
        "total_raw": len(raw_examples),
        "kept": 0,
        "skipped_missing_db": 0,
        "skipped_invalid_gold_sql": 0,
    }
    prepared: list[dict[str, Any]] = []

    for idx, ex in enumerate(raw_examples):
        db_id = str(ex.get("db_id", "")).strip()
        question = _first_nonempty(ex, ("question",))
        gold_sql = clean_sql(_first_nonempty(ex, ("SQL", "sql", "query")))
        evidence = _first_nonempty(ex, ("evidence", "external_knowledge"))
        difficulty = _first_nonempty(ex, ("difficulty",)) or "unknown"
        qid = ex.get("question_id", idx)

        if db_id not in schema_cache or not question or not gold_sql:
            stats["skipped_missing_db"] += 1
            continue

        schema, db_path = schema_cache[db_id]
        if verify_gold_execution:
            res = execute_sql_readonly(db_path, gold_sql, timeout_sec=timeout_sec)
            if not res.success:
                stats["skipped_invalid_gold_sql"] += 1
                continue

        prompt_messages = build_chat_messages(
            question=question,
            schema=schema,
            db_id=db_id,
            evidence=evidence or None,
        )
        prepared.append(
            {
                "id": qid,
                "db_id": db_id,
                "db_path": str(db_path.resolve()),
                "question": question,
                "evidence": evidence,
                "difficulty": difficulty,
                "schema": schema,
                "gold_sql": gold_sql,
                "prompt": prompt_messages,
            }
        )
        stats["kept"] += 1

    return prepared, stats


def summarize_by_difficulty(
    detailed_rows: list[dict[str, Any]],
    difficulty_by_id: dict[Any, str],
) -> dict[str, dict[str, Any]]:
    """Compute BIRD-style EX breakdown across simple / moderate / challenging tiers."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in detailed_rows:
        diff = difficulty_by_id.get(row["id"], "unknown")
        buckets[diff].append(row)

    out: dict[str, dict[str, Any]] = {}
    for tier in ("simple", "moderate", "challenging", "unknown"):
        items = buckets.get(tier, [])
        if not items:
            continue
        hits = sum(1 for x in items if x["execution_match"])
        execs = sum(1 for x in items if x["pred_executable"])
        out[tier] = {
            "count": len(items),
            "ex_pct": round(hits / len(items) * 100.0, 2),
            "exec_pct": round(execs / len(items) * 100.0, 2),
        }
    return out


def load_bird_json(json_path: Path) -> list[dict[str, Any]]:
    """Load BIRD mini_dev_sqlite.json (supports both JSON list and JSONL)."""
    text = json_path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return list(json.loads(text))
    return [json.loads(line) for line in text.splitlines() if line.strip()]
