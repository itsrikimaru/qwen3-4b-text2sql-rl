"""Dataset preparation for Spider Text-to-SQL (SFT + GRPO + Dev Eval).

Features:
- Loads Spider splits from Hugging Face (`xlangai/spider`).
- Extracts real SQLite CREATE TABLE DDL (plus optional sample rows) from `.sqlite` files.
- Performs execution-based filtering (Rejection Sampling) so invalid gold SQLs are excluded.
- Exports standardized JSONL files for SFTTrainer, GRPOTrainer, and deterministic evaluation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from typing import Any

from src.prompts import build_chat_messages, format_assistant_target
from src.sql_executor import execute_sql_readonly, extract_sqlite_schema

_HARD_SQL_RE = re.compile(
    r"\b(JOIN|GROUP\s+BY|HAVING|INTERSECT|UNION|EXCEPT|EXISTS|NOT\s+IN|CASE\s+WHEN)\b",
    re.IGNORECASE,
)


def is_hard_sql(sql: str) -> bool:
    """Identify medium/hard/extra-hard SQL queries for GRPO Hard-Query Curriculum.

    Focusing GRPO on multi-table joins, aggregations, nested subqueries, and set
    operations prevents trivial 1-table queries from producing zero-variance groups.
    """
    if _HARD_SQL_RE.search(sql):
        return True
    # Nested subqueries (more than one SELECT)
    if len(re.findall(r"\bSELECT\b", sql, flags=re.IGNORECASE)) >= 2:
        return True
    return False


def find_sqlite_db(db_dir: Path, db_id: str) -> Path | None:
    """Locate `<db_id>.sqlite` inside standard Spider directory layouts."""
    candidates = [
        db_dir / db_id / f"{db_id}.sqlite",
        db_dir / f"{db_id}.sqlite",
    ]
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def build_schema_cache(db_dir: Path, db_ids: set[str], sample_rows: int = 2, max_chars: int = 4000) -> dict[str, tuple[str, Path]]:
    """Extract and cache SQLite schemas once per database ID."""
    cache: dict[str, tuple[str, Path]] = {}
    for db_id in sorted(db_ids):
        db_path = find_sqlite_db(db_dir, db_id)
        if db_path is None:
            continue
        schema = extract_sqlite_schema(db_path, include_sample_rows=sample_rows)
        if len(schema) > max_chars:
            # Retry without sample rows if schema is long
            schema = extract_sqlite_schema(db_path, include_sample_rows=0)
        if len(schema) > max_chars:
            schema = schema[:max_chars] + "\n-- [Schema truncated]"
        cache[db_id] = (schema, db_path)
    return cache


def generate_rule_based_cot(question: str, sql: str, db_id: str) -> str:
    """Create a concise, schema-grounded starter reasoning trace for SFT warm-start.

    Tip for Week 2 ablation:
    You can replace this with teacher-model CoT distilled via Rejection Sampling
    and compare EX against this lightweight baseline.
    """
    sql_upper = sql.upper()
    ops: list[str] = []
    if "JOIN" in sql_upper:
        ops.append("join related tables via foreign keys")
    if "WHERE" in sql_upper:
        ops.append("filter rows matching the question conditions")
    if "GROUP BY" in sql_upper:
        ops.append("group records for aggregation")
    if "HAVING" in sql_upper:
        ops.append("filter aggregated groups with HAVING")
    if "ORDER BY" in sql_upper:
        ops.append("sort the final output")
    if "LIMIT" in sql_upper:
        ops.append("restrict the number of returned rows")
    if any(kw in sql_upper for kw in ("INTERSECT", "UNION", "EXCEPT")):
        ops.append("combine subqueries with set operations")

    steps = ", ".join(ops) if ops else "select the requested columns directly"
    return f"For database `{db_id}`, to answer \"{question.strip()}\", I need to {steps}."


def prepare_records(
    raw_examples: list[dict[str, Any]],
    db_dir: Path,
    sample_rows: int = 2,
    max_schema_chars: int = 4000,
    verify_gold_execution: bool = True,
    timeout_sec: float = 5.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter raw Spider examples against real SQLite DBs and attach extracted schemas."""
    db_ids = {str(ex["db_id"]) for ex in raw_examples}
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
        db_id = str(ex["db_id"])
        question = str(ex["question"]).strip()
        gold_sql = str(ex["query"]).strip()

        if db_id not in schema_cache:
            stats["skipped_missing_db"] += 1
            continue

        schema, db_path = schema_cache[db_id]

        if verify_gold_execution:
            res = execute_sql_readonly(db_path, gold_sql, timeout_sec=timeout_sec)
            if not res.success:
                stats["skipped_invalid_gold_sql"] += 1
                continue

        reasoning = generate_rule_based_cot(question, gold_sql, db_id)
        assistant_target = format_assistant_target(gold_sql, reasoning=reasoning)
        prompt_messages = build_chat_messages(question=question, schema=schema, db_id=db_id)
        sft_messages = build_chat_messages(
            question=question,
            schema=schema,
            db_id=db_id,
            assistant_content=assistant_target,
        )

        prepared.append(
            {
                "id": idx,
                "db_id": db_id,
                "db_path": str(db_path.resolve()),
                "question": question,
                "schema": schema,
                "gold_sql": gold_sql,
                "prompt": prompt_messages,
                "messages": sft_messages,
            }
        )
        stats["kept"] += 1

    return prepared, stats


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """Save list of dicts as UTF-8 JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Spider datasets for SFT, GRPO, and Eval.")
    parser.add_argument("--dataset", default="xlangai/spider", help="Hugging Face dataset name.")
    parser.add_argument("--db-dir", required=True, help="Path to Spider `database/` directory containing .sqlite files.")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory for JSONL files.")
    parser.add_argument("--sample-rows", type=int, default=2, help="Number of sample rows appended to DDL.")
    parser.add_argument("--max-schema-chars", type=int, default=4000, help="Maximum schema prompt length.")
    parser.add_argument("--max-train", type=int, default=0, help="Optional cap on train examples (0 = all).")
    parser.add_argument("--max-dev", type=int, default=0, help="Optional cap on dev examples (0 = all).")
    parser.add_argument("--dev-only", action="store_true", help="Only rebuild spider_dev.jsonl (skip train split).")
    args = parser.parse_args()

    from datasets import load_dataset

    db_dir = Path(args.db_dir)
    out_dir = Path(args.out_dir)

    print(f"[1/3] Loading `{args.dataset}` from Hugging Face...")
    ds = load_dataset(args.dataset)
    dev_raw = list(ds["validation"])
    if args.max_dev > 0:
        dev_raw = dev_raw[: args.max_dev]

    if not args.dev_only:
        train_raw = list(ds["train"])
        if args.max_train > 0:
            train_raw = train_raw[: args.max_train]

        print(f"[2/3] Preparing train split ({len(train_raw)} raw examples)...")
        train_records, train_stats = prepare_records(
            train_raw,
            db_dir=db_dir,
            sample_rows=args.sample_rows,
            max_schema_chars=args.max_schema_chars,
            verify_gold_execution=True,
        )
        print(f"Train stats: {train_stats}")

        sft_rows = [
            {"id": r["id"], "db_id": r["db_id"], "messages": r["messages"]}
            for r in train_records
        ]
        grpo_rows = [
            {
                "id": r["id"],
                "db_id": r["db_id"],
                "db_path": r["db_path"],
                "gold_sql": r["gold_sql"],
                "prompt": r["prompt"],
            }
            for r in train_records
        ]
        write_jsonl(sft_rows, out_dir / "spider_sft_train.jsonl")
        write_jsonl(grpo_rows, out_dir / "spider_grpo_train.jsonl")
    else:
        print("[2/3] Skipping train split (--dev-only).")

    print(f"[3/3] Preparing validation/dev split ({len(dev_raw)} raw examples)...")
    dev_records, dev_stats = prepare_records(
        dev_raw,
        db_dir=db_dir,
        sample_rows=args.sample_rows,
        max_schema_chars=args.max_schema_chars,
        verify_gold_execution=True,
    )
    print(f"Dev stats: {dev_stats}")
    write_jsonl(dev_records, out_dir / "spider_dev.jsonl")
    print(f"Done! Files saved under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
