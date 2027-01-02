"""Prompt templates and structured output parsers for Text-to-SQL."""

from __future__ import annotations

import re
from typing import Any

SYSTEM_PROMPT = """You are an expert SQLite database engineer.
Given a database schema and a user question, carefully analyze the relevant tables, columns, joins, filters, and aggregations, then write a single valid SQLite SQL query that accurately answers the question.

Strictly follow this output format:
<think>
Briefly explain which tables, columns, joins, and conditions are needed.
</think>
<sql>
SELECT ...
</sql>

Rules:
1. Use ONLY table and column names present in the provided schema.
2. Output a single read-only SQLite query inside <sql>...</sql>.
3. Do not include markdown fences inside <sql>...</sql>.
"""

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_SQL_TAG_RE = re.compile(r"<sql>(.*?)</sql>", re.DOTALL | re.IGNORECASE)
_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_STRICT_FORMAT_RE = re.compile(
    r"^\s*<think>\s*.+?\s*</think>\s*<sql>\s*.+?\s*</sql>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def build_user_prompt(
    question: str,
    schema: str,
    db_id: str | None = None,
    evidence: str | None = None,
) -> str:
    """Construct the standardized user prompt with database schema, optional domain evidence, and question."""
    header = f"### Database: {db_id}\n" if db_id else ""
    evidence_block = (
        f"### External Knowledge / Business Rules:\n{evidence.strip()}\n\n"
        if evidence and evidence.strip()
        else ""
    )
    return (
        f"{header}"
        f"### Schema (SQLite DDL):\n{schema.strip()}\n\n"
        f"{evidence_block}"
        f"### Question:\n{question.strip()}\n\n"
        "Provide your reasoning in <think>...</think> and the final SQLite query in <sql>...</sql>."
    )


def build_chat_messages(
    question: str,
    schema: str,
    db_id: str | None = None,
    assistant_content: str | None = None,
    system_prompt: str = SYSTEM_PROMPT,
    evidence: str | None = None,
) -> list[dict[str, str]]:
    """Build OpenAI/TRL-compatible chat messages."""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": build_user_prompt(question, schema, db_id=db_id, evidence=evidence),
        },
    ]
    if assistant_content is not None:
        messages.append({"role": "assistant", "content": assistant_content})
    return messages


def build_repair_messages(
    base_prompt: list[dict[str, str]],
    failed_response: str,
    failed_sql: str,
    sqlite_error: str,
) -> list[dict[str, str]]:
    """Construct a 1-turn execution-feedback self-repair prompt from a SQLite error."""
    messages = [dict(m) for m in base_prompt]
    messages.append({"role": "assistant", "content": failed_response})
    messages.append(
        {
            "role": "user",
            "content": (
                f"Your previous SQL query failed in SQLite:\n"
                f"SQL: `{failed_sql}`\n"
                f"SQLite Error: `{sqlite_error}`\n\n"
                "Carefully re-check the exact table names, column names, and join keys in the schema above. "
                "Fix the query and respond strictly in <think>...</think> and <sql>...</sql>."
            ),
        }
    )
    return messages


def format_assistant_target(sql: str, reasoning: str | None = None) -> str:
    """Format a gold assistant completion for SFT training."""
    think_text = (
        reasoning.strip()
        if reasoning
        else "Identify the target tables, join keys, and filtering/aggregation conditions from the schema."
    )
    return f"<think>\n{think_text}\n</think>\n<sql>\n{clean_sql(sql)}\n</sql>"


def clean_sql(sql: str) -> str:
    """Normalize extracted SQL string by removing code fences and extra whitespace."""
    text = sql.strip()
    fence_match = _SQL_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    # Strip leading 'sql' label if model wrote `sql\nSELECT ...`
    text = re.sub(r"^(?:sql|sqlite)\s*\n", "", text, flags=re.IGNORECASE).strip()
    # Collapse internal redundant trailing semicolons while keeping query clean
    text = re.sub(r";+\s*$", "", text).strip()
    return text


def extract_thinking(response: str) -> str | None:
    """Extract content inside <think>...</think> tags."""
    if not response:
        return None
    match = _THINK_RE.search(response)
    return match.group(1).strip() if match else None


def extract_sql(response: str) -> str:
    """Extract SQL query from model output with graceful fallbacks.

    Priority:
    1. Last <sql>...</sql> block
    2. Last ```sql ... ``` fenced block
    3. Raw text starting from SELECT / WITH if no tags are found
    """
    if not response:
        return ""

    sql_matches = _SQL_TAG_RE.findall(response)
    if sql_matches:
        return clean_sql(sql_matches[-1])

    fence_matches = _SQL_FENCE_RE.findall(response)
    if fence_matches:
        return clean_sql(fence_matches[-1])

    # Fallback: strip <think> block and look for SELECT / WITH statement
    stripped = _THINK_RE.sub("", response).strip()
    stmt_match = re.search(r"\b(WITH|SELECT)\b.*", stripped, flags=re.DOTALL | re.IGNORECASE)
    if stmt_match:
        return clean_sql(stmt_match.group(0))

    return clean_sql(stripped)


def check_format(response: str) -> dict[str, Any]:
    """Inspect whether response obeys the <think> + <sql> structured format."""
    if not response:
        return {"strict": False, "has_think": False, "has_sql": False}
    has_think = bool(_THINK_RE.search(response))
    has_sql = bool(_SQL_TAG_RE.search(response)) and bool(extract_sql(response))
    strict = bool(_STRICT_FORMAT_RE.match(response)) and bool(extract_sql(response))
    return {"strict": strict, "has_think": has_think, "has_sql": has_sql}
