"""Evaluation harness for Text-to-SQL Execution Accuracy (EX) and Error Taxonomy."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

from src.prompts import check_format, extract_sql, extract_thinking
from src.sql_executor import check_sql_equivalence


def evaluate_predictions(
    predictions: list[dict[str, Any]],
    timeout_sec: float = 5.0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute Execution Accuracy (EX), executable rate, format compliance, and error taxonomy.

    Each item in `predictions` must contain:
      - `db_path`: path to SQLite DB
      - `gold_sql`: ground truth SQL
      - `raw_response` (or `pred_sql`): model output
    """
    total = 0
    ex_hits = 0
    exec_hits = 0
    strict_fmt_hits = 0
    think_lengths: list[int] = []
    exec_times_ms: list[float] = []
    error_counts: Counter[str] = Counter()
    detailed_rows: list[dict[str, Any]] = []

    for idx, item in enumerate(predictions):
        raw_response = str(item.get("raw_response", ""))
        pred_sql = str(item.get("pred_sql") or extract_sql(raw_response))
        gold_sql = str(item["gold_sql"])
        db_path = str(item["db_path"])

        fmt = check_format(raw_response) if raw_response else {"strict": False, "has_think": False, "has_sql": bool(pred_sql)}
        think_text = extract_thinking(raw_response) or ""

        verdict = check_sql_equivalence(
            db_path=db_path,
            pred_sql=pred_sql,
            gold_sql=gold_sql,
            timeout_sec=timeout_sec,
        )
        if not verdict["gold_valid"]:
            continue

        total += 1
        if verdict["execution_match"]:
            ex_hits += 1
        if verdict["pred_executable"]:
            exec_hits += 1
        if fmt["strict"]:
            strict_fmt_hits += 1

        think_lengths.append(len(think_text))
        exec_times_ms.append(float(verdict["elapsed_ms"]))
        error_counts[verdict["error_category"]] += 1

        detailed_rows.append(
            {
                "id": item.get("id", idx),
                "db_id": item.get("db_id", ""),
                "question": item.get("question", ""),
                "gold_sql": gold_sql,
                "pred_sql": pred_sql,
                "execution_match": verdict["execution_match"],
                "pred_executable": verdict["pred_executable"],
                "strict_format": fmt["strict"],
                "error_category": verdict["error_category"],
                "error": verdict["error"],
                "think_chars": len(think_text),
                "elapsed_ms": round(float(verdict["elapsed_ms"]), 2),
            }
        )

    denom = max(total, 1)
    summary = {
        "total_evaluated": total,
        "execution_accuracy_pct": round(ex_hits / denom * 100.0, 2),
        "executable_rate_pct": round(exec_hits / denom * 100.0, 2),
        "strict_format_rate_pct": round(strict_fmt_hits / denom * 100.0, 2),
        "avg_think_chars": round(sum(think_lengths) / denom, 1),
        "avg_sql_exec_ms": round(sum(exec_times_ms) / denom, 2),
        "error_taxonomy": dict(error_counts.most_common()),
    }
    return summary, detailed_rows


def format_markdown_report(summary: dict[str, Any], model_label: str = "Model") -> str:
    """Format evaluation metrics into a README-ready Markdown summary."""
    lines = [
        f"### Evaluation Report: {model_label}",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Total Evaluated | {summary['total_evaluated']} |",
        f"| **Execution Accuracy (EX)** | **{summary['execution_accuracy_pct']:.2f}%** |",
        f"| SQL Executable Rate | {summary['executable_rate_pct']:.2f}% |",
        f"| Strict Format Compliance | {summary['strict_format_rate_pct']:.2f}% |",
        f"| Avg `<think>` Length | {summary['avg_think_chars']:.1f} chars |",
        f"| Avg SQLite Exec Latency | {summary['avg_sql_exec_ms']:.2f} ms |",
        "",
        "#### Error Taxonomy",
        "| Category | Count |",
        "| :--- | :--- |",
    ]
    for cat, cnt in summary["error_taxonomy"].items():
        lines.append(f"| `{cat}` | {cnt} |")
    return "\n".join(lines)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Text-to-SQL predictions JSONL on SQLite.")
    parser.add_argument("--predictions", required=True, help="Path to predictions JSONL file.")
    parser.add_argument("--out-dir", default="outputs/eval", help="Directory to save metrics & bad cases.")
    parser.add_argument("--label", default="Qwen3-4B", help="Label shown in Markdown report.")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-query SQLite timeout (sec).")
    args = parser.parse_args()

    preds = load_jsonl(Path(args.predictions))
    summary, details = evaluate_predictions(preds, timeout_sec=args.timeout)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    report_md = format_markdown_report(summary, model_label=args.label)
    (out_dir / "report.md").write_text(report_md, encoding="utf-8")

    bad_cases = [row for row in details if not row["execution_match"]]
    (out_dir / "bad_cases.json").write_text(json.dumps(bad_cases[:100], indent=2, ensure_ascii=False), encoding="utf-8")

    print(report_md)
    print(f"\nSaved summary, report.md, and {len(bad_cases)} bad cases under: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
