"""On-Policy Execution-Verified Preference Pair Builder for DPO & ORPO.

Mines (prompt, chosen, rejected) triplets directly from our SFT model's own
SQLite-verified rollouts:
- `chosen`: passes BOTH strict <think>/<sql> format AND exact SQLite EX match.
- `rejected`: fails SQLite execution or returns mismatched rows, with Hard-Negative
  Mining priority (`schema_hallucination` > `wrong_result` > `syntax_error`).
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from src.prompts import check_format, extract_sql
from src.sql_executor import check_sql_equivalence

# Prioritize realistic hard negatives that directly fix our diagnosed failure modes
_NEGATIVE_PRIORITY = {
    "schema_hallucination": 3,
    "wrong_result": 2,
    "syntax_error": 1,
    "ambiguous_column": 1,
    "aggregation_error": 1,
    "other_runtime_error": 1,
    "timeout": 0,
    "forbidden_or_empty": 0,
}


def mine_preference_pair(
    prompt_messages: list[dict[str, str]],
    candidates: list[str],
    db_path: str | Path,
    gold_sql: str,
    timeout_sec: float = 5.0,
    fallback_chosen: str | None = None,
) -> dict[str, Any] | None:
    """Select the highest-signal (chosen, rejected) pair from on-policy rollouts.

    Returns None when all candidates succeed (no negative) or no valid positive exists.
    """
    winners: list[tuple[int, int, str]] = []
    losers: list[tuple[int, str, str]] = []

    seen_sqls: set[str] = set()
    for resp in candidates:
        sql = extract_sql(resp)
        if not sql:
            losers.append((0, "forbidden_or_empty", resp))
            continue

        verdict = check_sql_equivalence(db_path, sql, gold_sql, timeout_sec=timeout_sec)
        if not verdict["gold_valid"]:
            return None

        fmt = check_format(resp)
        if verdict["execution_match"]:
            # Prefer strict-format winners, then shorter concise reasoning
            winners.append((1 if fmt["strict"] else 0, -len(resp), resp))
        else:
            # Avoid duplicate identical SQL negatives
            norm_key = " ".join(sql.lower().split())
            if norm_key not in seen_sqls:
                seen_sqls.add(norm_key)
                cat = str(verdict["error_category"])
                prio = _NEGATIVE_PRIORITY.get(cat, 0)
                losers.append((prio, cat, resp))

    if not losers:
        return None

    if winners:
        winners.sort(key=lambda x: (x[0], x[1]), reverse=True)
        chosen_text = winners[0][2]
        chosen_source = "on_policy"
    elif fallback_chosen:
        chosen_text = fallback_chosen
        chosen_source = "gold_fallback"
    else:
        return None

    losers.sort(key=lambda x: x[0], reverse=True)
    neg_cat = losers[0][1]
    rejected_text = losers[0][2]

    return {
        "prompt": prompt_messages,
        "chosen": chosen_text,
        "rejected": rejected_text,
        "chosen_source": chosen_source,
        "rejected_category": neg_cat,
    }


def build_preference_dataset(
    rollout_records: list[dict[str, Any]],
    timeout_sec: float = 5.0,
    allow_gold_fallback: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build a preference dataset from a list of sampled rollout records.

    Each record expects: `id`, `db_id`, `db_path`, `gold_sql`, `prompt`, `candidates`,
    and optionally `fallback_chosen`.
    """
    pairs: list[dict[str, Any]] = []
    neg_cats: Counter[str] = Counter()
    sources: Counter[str] = Counter()

    for rec in rollout_records:
        pair = mine_preference_pair(
            prompt_messages=rec["prompt"],
            candidates=rec["candidates"],
            db_path=rec["db_path"],
            gold_sql=rec["gold_sql"],
            timeout_sec=timeout_sec,
            fallback_chosen=rec.get("fallback_chosen") if allow_gold_fallback else None,
        )
        if pair is None:
            continue

        pair["id"] = rec.get("id")
        pair["db_id"] = rec.get("db_id", "")
        pairs.append(pair)
        neg_cats[pair["rejected_category"]] += 1
        sources[pair["chosen_source"]] += 1

    stats = {
        "total_prompts": len(rollout_records),
        "pairs_mined": len(pairs),
        "chosen_sources": dict(sources),
        "rejected_categories": dict(neg_cats.most_common()),
    }
    return pairs, stats


def save_preference_jsonl(pairs: list[dict[str, Any]], out_path: Path) -> None:
    """Write mined preference pairs to JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
