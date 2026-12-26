"""Safe read-only SQLite execution sandbox and Execution Accuracy (EX) comparator."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
import re
import sqlite3
import time
from typing import Any

# Block mutating or dangerous statements before touching SQLite
_FORBIDDEN_SQL_RE = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|VACUUM|REINDEX|PRAGMA)\b",
    re.IGNORECASE,
)
_ORDER_BY_RE = re.compile(r"\bORDER\s+BY\b", re.IGNORECASE)


@dataclass
class ExecutionResult:
    """Result of executing a single SQL query against a SQLite database."""

    success: bool
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    columns: list[str] = field(default_factory=list)
    error: str | None = None
    error_category: str = "none"
    elapsed_ms: float = 0.0


def classify_sql_error(error_msg: str | None) -> str:
    """Categorize SQLite execution errors for structured error taxonomy analysis."""
    if not error_msg:
        return "none"
    msg = error_msg.lower()
    if "forbidden" in msg or "read-only" in msg or "empty sql" in msg:
        return "forbidden_or_empty"
    if "interrupted" in msg or "timeout" in msg:
        return "timeout"
    if "no such table" in msg or "no such column" in msg:
        return "schema_hallucination"
    if "ambiguous column" in msg:
        return "ambiguous_column"
    if "syntax error" in msg or "incomplete input" in msg or "unrecognized token" in msg:
        return "syntax_error"
    if "misuse of aggregate" in msg or "group by" in msg:
        return "aggregation_error"
    return "other_runtime_error"


def is_read_only_query(sql: str) -> bool:
    """Ensure SQL is non-empty and does not contain write/DDL keywords."""
    cleaned = sql.strip()
    if not cleaned:
        return False
    # Strip string literals before scanning for forbidden keywords
    without_strings = re.sub(r"'[^']*'|\"[^\"]*\"", "''", cleaned)
    if _FORBIDDEN_SQL_RE.search(without_strings):
        return False
    # Disallow multiple statements separated by semicolons
    body = re.sub(r";+\s*$", "", without_strings)
    if ";" in body:
        return False
    return True


def execute_sql_readonly(
    db_path: str | Path,
    sql: str,
    timeout_sec: float = 5.0,
    max_rows: int = 10000,
) -> ExecutionResult:
    """Execute a SQLite query safely in read-only mode with a hard wall-clock timeout."""
    start = time.perf_counter()
    query = sql.strip()

    if not query:
        return ExecutionResult(
            success=False,
            error="Empty SQL query",
            error_category="forbidden_or_empty",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    if not is_read_only_query(query):
        return ExecutionResult(
            success=False,
            error="Forbidden non-read-only or multi-statement SQL",
            error_category="forbidden_or_empty",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    path = Path(db_path)
    if not path.exists():
        return ExecutionResult(
            success=False,
            error=f"Database file not found: {path}",
            error_category="db_not_found",
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )

    conn: sqlite3.Connection | None = None
    try:
        uri = f"file:{path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=timeout_sec)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")

        deadline = time.monotonic() + timeout_sec

        def _progress_handler() -> int:
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_progress_handler, 1000)

        cursor = conn.cursor()
        cursor.execute(query)
        rows = cursor.fetchmany(max_rows)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        elapsed_ms = (time.perf_counter() - start) * 1000
        return ExecutionResult(
            success=True,
            rows=rows,
            columns=columns,
            error=None,
            error_category="none",
            elapsed_ms=elapsed_ms,
        )
    except sqlite3.OperationalError as exc:
        err = str(exc)
        if "interrupted" in err.lower():
            err = f"Query execution timeout after {timeout_sec:.1f}s"
        return ExecutionResult(
            success=False,
            error=err,
            error_category=classify_sql_error(err),
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
        return ExecutionResult(
            success=False,
            error=err,
            error_category=classify_sql_error(err),
            elapsed_ms=(time.perf_counter() - start) * 1000,
        )
    finally:
        if conn is not None:
            try:
                conn.set_progress_handler(None, 0)
                conn.close()
            except Exception:  # noqa: BLE001
                pass


def _normalize_cell(val: Any) -> Any:
    """Normalize cell values so numerically equivalent results match cleanly."""
    if val is None:
        return ("null", None)
    if isinstance(val, bool):
        return ("num", float(int(val)))
    if isinstance(val, (int, float)):
        return ("num", round(float(val), 4))
    if isinstance(val, bytes):
        return ("str", val.decode("utf-8", errors="replace").strip())
    if isinstance(val, str):
        stripped = val.strip()
        try:
            return ("num", round(float(stripped), 4))
        except ValueError:
            return ("str", stripped)
    return ("other", str(val))


def normalize_rows(rows: list[tuple[Any, ...]]) -> list[tuple[Any, ...]]:
    """Canonicalize query output rows for deterministic equivalence checking."""
    return [tuple(_normalize_cell(cell) for cell in row) for row in rows]


def compare_execution_results(
    pred_rows: list[tuple[Any, ...]],
    gold_rows: list[tuple[Any, ...]],
    order_matters: bool = False,
) -> bool:
    """Compare predicted and gold query rows using Spider-style equivalence."""
    norm_pred = normalize_rows(pred_rows)
    norm_gold = normalize_rows(gold_rows)

    if len(norm_pred) != len(norm_gold):
        return False

    if order_matters:
        return norm_pred == norm_gold

    # Multiset equality handles duplicate rows accurately while ignoring row order
    return Counter(norm_pred) == Counter(norm_gold)


@lru_cache(maxsize=4096)
def execute_gold_cached(db_path: str, gold_sql: str, timeout_sec: float = 5.0) -> tuple[bool, tuple[tuple[Any, ...], ...]]:
    """Cache gold SQL execution results to speed up GRPO multi-generation rollouts."""
    res = execute_sql_readonly(db_path, gold_sql, timeout_sec=timeout_sec)
    if not res.success:
        return False, ()
    return True, tuple(res.rows)


def check_sql_equivalence(
    db_path: str | Path,
    pred_sql: str,
    gold_sql: str,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Execute predicted & gold SQL and return structured Execution Accuracy (EX) verdict."""
    db_str = str(Path(db_path).resolve())
    gold_ok, gold_rows_tuple = execute_gold_cached(db_str, gold_sql.strip(), timeout_sec)
    pred_res = execute_sql_readonly(db_str, pred_sql, timeout_sec=timeout_sec)

    if not gold_ok:
        return {
            "gold_valid": False,
            "pred_executable": pred_res.success,
            "execution_match": False,
            "error_category": "invalid_gold_sql",
            "error": "Gold SQL failed to execute",
            "elapsed_ms": pred_res.elapsed_ms,
        }

    if not pred_res.success:
        return {
            "gold_valid": True,
            "pred_executable": False,
            "execution_match": False,
            "error_category": pred_res.error_category,
            "error": pred_res.error,
            "elapsed_ms": pred_res.elapsed_ms,
        }

    order_matters = bool(_ORDER_BY_RE.search(gold_sql))
    match = compare_execution_results(pred_res.rows, list(gold_rows_tuple), order_matters=order_matters)

    return {
        "gold_valid": True,
        "pred_executable": True,
        "execution_match": match,
        "error_category": "none" if match else "wrong_result",
        "error": None if match else "Query executed but returned mismatched rows",
        "elapsed_ms": pred_res.elapsed_ms,
    }


def extract_sqlite_schema(
    db_path: str | Path,
    include_sample_rows: int = 0,
    include_foreign_keys: bool = True,
) -> str:
    """Extract clean CREATE TABLE DDL, explicit foreign-key map, and optional sample rows."""
    path = Path(db_path)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cursor = conn.cursor()
        cursor.execute(
            "SELECT name, sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' AND sql IS NOT NULL "
            "ORDER BY name;"
        )
        tables = cursor.fetchall()
        blocks: list[str] = []
        fk_lines: list[str] = []

        for table_name, create_sql in tables:
            block = create_sql.strip().rstrip(";") + ";"
            if include_foreign_keys:
                try:
                    cursor.execute(f'PRAGMA foreign_key_list("{table_name}");')
                    for fk in cursor.fetchall():
                        # PRAGMA foreign_key_list columns: id, seq, table, from, to, ...
                        ref_table, from_col, to_col = fk[2], fk[3], fk[4]
                        if ref_table and from_col and to_col:
                            fk_lines.append(f"-- {table_name}.{from_col} = {ref_table}.{to_col}")
                except Exception:  # noqa: BLE001
                    pass

            if include_sample_rows > 0:
                try:
                    cursor.execute(f'SELECT * FROM "{table_name}" LIMIT {int(include_sample_rows)};')
                    sample = cursor.fetchall()
                    if sample:
                        sample_lines = "\n".join(f"-- {row}" for row in sample)
                        block += f"\n/* Sample rows from {table_name}:\n{sample_lines}\n*/"
                except Exception:  # noqa: BLE001
                    pass
            blocks.append(block)

        if include_foreign_keys and fk_lines:
            dedup_fks = list(dict.fromkeys(fk_lines))
            blocks.append("-- Foreign Keys:\n" + "\n".join(dedup_fks))

        return "\n\n".join(blocks)
    finally:
        conn.close()
