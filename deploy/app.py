"""Qwen3-4B Text-to-SQL Studio — Modern Gradio 6 Interface inspired by WrenAI / DB-GPT / Chat2DB.

Features:
- Clean Data-Studio 2-column layout with Hero Metrics Banner (80.93% Full Spider Dev EX)
- Interactive SQLite Database Explorer (Live DB stats, Table Data Preview, DDL + Foreign Keys)
- Live Test-Time Scaling Controls (Greedy vs. Best-of-4 Execution Voting + 1-Turn Self-Repair)
- Candidate Execution & Voting Diagnostics Table, CSV Export, and Session Query History

Usage:
  python deploy/app.py --api-base http://localhost:11434/v1 --model qwen3-4b-sql --create-sample-db
"""

from __future__ import annotations

import argparse
from datetime import datetime
import html
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import time
import urllib.request
from typing import Any

import gradio as gr
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference_scaling import (
    apply_execution_self_repair,
    canonical_result_signature,
    select_best_candidate_by_execution,
)
from src.prompts import build_chat_messages, extract_sql, extract_thinking
from src.sql_executor import execute_sql_readonly, extract_sqlite_schema

EXAMPLE_QUESTIONS = [
    "What is the total completed order amount for customers in Shanghai?",
    "List each customer's name, city, and total completed spending, ordered from highest to lowest.",
    "Which customers have cancelled orders, and what products did they cancel?",
    "How many customers signed up in each year, ordered by year?",
]

CUSTOM_CSS = """
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
}
.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 55%, #312e81 100%);
    border: 1px solid rgba(129, 140, 248, 0.28);
    border-radius: 16px;
    padding: 20px 26px;
    color: #f8fafc;
    margin-bottom: 14px;
    box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.45);
}
.hero-top {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
}
.hero-title {
    font-size: 1.55rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    margin: 0;
    color: #ffffff;
}
.hero-sub {
    margin: 6px 0 0 0;
    font-size: 0.92rem;
    color: #cbd5e1;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.metric-badge {
    background: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 999px;
    padding: 5px 12px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #e2e8f0;
    white-space: nowrap;
}
.metric-badge.highlight {
    background: rgba(16, 185, 129, 0.20);
    border-color: rgba(52, 211, 153, 0.45);
    color: #a7f3d0;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 6px 0 10px 0;
}
@media (max-width: 768px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    padding: 10px 14px;
}
.kpi-label {
    font-size: 0.74rem;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: var(--body-text-color-subdued);
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--body-text-color);
}
.kpi-value.ok { color: #10b981; }
.kpi-value.warn { color: #f59e0b; }
.kpi-value.err { color: #ef4444; }
.db-stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin: 4px 0 8px 0;
}
.db-stat-box {
    background: var(--background-fill-secondary);
    border: 1px solid var(--border-color-primary);
    border-radius: 10px;
    padding: 8px 10px;
    text-align: center;
}
.db-stat-num {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--body-text-color);
}
.db-stat-lbl {
    font-size: 0.72rem;
    color: var(--body-text-color-subdued);
}
.example-chip button {
    font-size: 0.80rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
}
"""


def create_sample_sqlite_db(db_path: Path) -> Path:
    """Create a realistic e-commerce SQLite DB for immediate local demo testing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        return db_path
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            city TEXT NOT NULL,
            signup_year INTEGER NOT NULL
        );
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            product TEXT NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(customer_id)
        );
        INSERT INTO customers VALUES
            (1, 'Alice Chen', 'Shanghai', 2024),
            (2, 'Bob Wang', 'Beijing', 2025),
            (3, 'Carol Lin', 'Shenzhen', 2025),
            (4, 'David Li', 'Shanghai', 2026);
        INSERT INTO orders VALUES
            (101, 1, 'RTX 4090', 12999.0, 'completed'),
            (102, 1, 'SSD 2TB', 899.0, 'completed'),
            (103, 2, 'MacBook Pro', 16999.0, 'completed'),
            (104, 3, 'Mechanical Keyboard', 699.0, 'cancelled'),
            (105, 4, 'Monitor 4K', 2499.0, 'completed');
        """
    )
    conn.commit()
    conn.close()
    return db_path


def inspect_database(db_path: str | Path | None) -> dict[str, Any]:
    """Inspect table names, row counts, and foreign keys of any SQLite database."""
    if not db_path or not Path(db_path).exists():
        return {"tables": [], "total_rows": 0, "fk_count": 0, "schema": ""}

    path = Path(db_path)
    uri = f"file:{path.resolve().as_posix()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
        )
        tables = [r[0] for r in cur.fetchall()]
        total_rows = 0
        fk_count = 0
        for tbl in tables:
            try:
                cur.execute(f'SELECT COUNT(*) FROM "{tbl}";')
                total_rows += int(cur.fetchone()[0])
            except Exception:  # noqa: BLE001
                pass
            try:
                cur.execute(f'PRAGMA foreign_key_list("{tbl}");')
                fk_count += len(cur.fetchall())
            except Exception:  # noqa: BLE001
                pass
        schema = extract_sqlite_schema(path, include_sample_rows=2, include_foreign_keys=True)
        return {
            "tables": tables,
            "total_rows": total_rows,
            "fk_count": fk_count,
            "schema": schema,
        }
    finally:
        conn.close()


def preview_table_rows(db_path: str | Path | None, table_name: str | None, limit: int = 10) -> pd.DataFrame:
    """Load up to `limit` sample rows from a chosen table in read-only mode."""
    if not db_path or not table_name or not Path(db_path).exists():
        return pd.DataFrame()
    res = execute_sql_readonly(db_path, f'SELECT * FROM "{table_name}" LIMIT {int(limit)}', timeout_sec=3.0)
    if res.success:
        return pd.DataFrame(res.rows, columns=res.columns)
    return pd.DataFrame()


def render_db_stats_html(info: dict[str, Any]) -> str:
    return (
        '<div class="db-stat-strip">'
        f'<div class="db-stat-box"><div class="db-stat-num">{len(info["tables"])}</div><div class="db-stat-lbl">Tables</div></div>'
        f'<div class="db-stat-box"><div class="db-stat-num">{info["total_rows"]}</div><div class="db-stat-lbl">Total Rows</div></div>'
        f'<div class="db-stat-box"><div class="db-stat-num">{info["fk_count"]}</div><div class="db-stat-lbl">Foreign Keys</div></div>'
        "</div>"
    )


def render_kpi_html(
    status_text: str = "Ready",
    status_cls: str = "",
    rows_text: str = "—",
    llm_ms_text: str = "—",
    sql_ms_text: str = "—",
) -> str:
    return (
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">Execution Status</div><div class="kpi-value {status_cls}">{html.escape(status_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">Result Shape</div><div class="kpi-value">{html.escape(rows_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">LLM Latency</div><div class="kpi-value">{html.escape(llm_ms_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">SQLite Sandbox</div><div class="kpi-value">{html.escape(sql_ms_text)}</div></div>'
        "</div>"
    )


def call_openai_compatible_api(
    api_base: str,
    model_name: str,
    messages: list[dict[str, str]],
    api_key: str = "EMPTY",
    temperature: float = 0.0,
    max_tokens: int = 512,
) -> tuple[str, float]:
    """Call an OpenAI-compatible endpoint (Ollama / vLLM / llama.cpp server)."""
    url = api_base.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if reasoning and "<think>" not in content.lower():
        content = f"<think>\n{reasoning.strip()}\n</think>\n{content}"
    return content, elapsed_ms


def build_candidate_diagnostics(
    candidates: list[str],
    db_path: Path,
    winning_sql: str,
) -> pd.DataFrame:
    """Build a transparent per-candidate execution table for the Test-Time Scaling tab."""
    rows: list[dict[str, Any]] = []
    win_res = execute_sql_readonly(db_path, winning_sql, timeout_sec=5.0)
    win_sig = canonical_result_signature(win_res.rows) if win_res.success else None

    for idx, cand in enumerate(candidates, start=1):
        sql = extract_sql(cand)
        res = execute_sql_readonly(db_path, sql, timeout_sec=5.0)
        sig = canonical_result_signature(res.rows) if res.success else None
        is_winner = bool(res.success and win_sig is not None and sig == win_sig)
        rows.append(
            {
                "Candidate": f"#{idx}" + (" (Greedy)" if idx == 1 else " (Sampled)"),
                "Status": "OK" if res.success else res.error_category,
                "Rows": len(res.rows) if res.success else 0,
                "Consensus": "Winner" if is_winner else "",
                "Generated SQL": sql,
            }
        )
    return pd.DataFrame(rows)


def build_demo(default_db: Path | None, api_base: str, model_name: str, api_key: str) -> gr.Blocks:
    init_info = inspect_database(default_db)
    init_tables = init_info["tables"]
    init_table_val = init_tables[0] if init_tables else None
    init_preview_df = preview_table_rows(default_db, init_table_val)

    hero_html = """
    <div class="hero-banner">
      <div class="hero-top">
        <div>
          <h1 class="hero-title">Qwen3-4B Text-to-SQL Studio</h1>
          <p class="hero-sub">Two-Stage Post-Training (SFT + GRPO) · Execution-Guided Test-Time Scaling · Read-Only SQLite Sandbox</p>
        </div>
        <div class="badge-row">
          <span class="metric-badge highlight">Full Spider Dev EX: 80.93%</span>
          <span class="metric-badge highlight">Executable: 98.84%</span>
          <span class="metric-badge">0 Syntax Errors</span>
          <span class="metric-badge">GGUF Q4_K_M · 2.3 GB</span>
        </div>
      </div>
    </div>
    """

    with gr.Blocks(title="Qwen3-4B Text-to-SQL Studio") as demo:
        history_state = gr.State([])
        gr.HTML(hero_html)

        with gr.Row(equal_height=False):
            # ── Left Sidebar: Database & Engine Inspector ─────────────────────
            with gr.Column(scale=4, min_width=320):
                with gr.Group():
                    db_file = gr.File(
                        label="SQLite Database (.sqlite / .db)",
                        value=str(default_db) if default_db and default_db.exists() else None,
                        file_types=[".sqlite", ".db"],
                    )
                    db_stats_html = gr.HTML(render_db_stats_html(init_info))

                with gr.Tabs():
                    with gr.Tab("Table Explorer"):
                        table_dropdown = gr.Dropdown(
                            label="Inspect Table",
                            choices=init_tables,
                            value=init_table_val,
                            interactive=True,
                        )
                        table_preview_df = gr.Dataframe(
                            value=init_preview_df,
                            label="Sample Rows (Top 10)",
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Tab("DDL & Foreign Keys"):
                        schema_box = gr.Code(
                            label="Extracted SQLite Schema + FK Map",
                            language="sql",
                            value=init_info["schema"],
                            lines=15,
                        )

                with gr.Accordion("Inference & Test-Time Scaling Settings", open=False):
                    mode_radio = gr.Radio(
                        label="Test-Time Strategy",
                        choices=["Greedy (Pass@1)", "Best-of-4 Execution Voting"],
                        value="Greedy (Pass@1)",
                        info="Best-of-4 runs 4 candidates in SQLite and votes by canonical execution result.",
                    )
                    repair_chk = gr.Checkbox(
                        label="Enable 1-Turn SQLite Execution-Feedback Self-Repair",
                        value=True,
                    )
                    api_base_in = gr.Textbox(label="OpenAI-Compatible API Base", value=api_base)
                    model_in = gr.Textbox(label="Served Model Name", value=model_name)

            # ── Right Workspace: Prompt -> SQL -> Live Execution Results ──────
            with gr.Column(scale=8, min_width=480):
                question_in = gr.Textbox(
                    label="Ask Your Database in Natural Language",
                    placeholder="e.g., What is the total completed order amount for customers in Shanghai?",
                    lines=2,
                )
                with gr.Row():
                    run_btn = gr.Button("Generate & Execute SQL", variant="primary", scale=3)
                    clear_btn = gr.Button("Clear", variant="secondary", scale=1)

                gr.Markdown("**Quick Examples (click to load):**")
                with gr.Row():
                    ex_btn_1 = gr.Button(EXAMPLE_QUESTIONS[0], size="sm", elem_classes=["example-chip"])
                    ex_btn_2 = gr.Button(EXAMPLE_QUESTIONS[1], size="sm", elem_classes=["example-chip"])
                with gr.Row():
                    ex_btn_3 = gr.Button(EXAMPLE_QUESTIONS[2], size="sm", elem_classes=["example-chip"])
                    ex_btn_4 = gr.Button(EXAMPLE_QUESTIONS[3], size="sm", elem_classes=["example-chip"])

                kpi_html = gr.HTML(render_kpi_html())

                with gr.Tabs():
                    with gr.Tab("SQL & Query Results"):
                        sql_out = gr.Code(label="Generated SQLite Query", language="sql", lines=4)
                        table_out = gr.Dataframe(
                            label="Live SQLite Execution Output",
                            interactive=False,
                            wrap=True,
                        )
                        with gr.Row():
                            csv_download = gr.File(label="Download Results (CSV)", interactive=False, visible=False)

                    with gr.Tab("Test-Time Scaling & Diagnostics"):
                        think_out = gr.Textbox(
                            label="Model Reasoning Trace (<think>)",
                            lines=4,
                            interactive=False,
                        )
                        diag_df = gr.Dataframe(
                            label="Candidate Execution & Majority-Voting Breakdown",
                            interactive=False,
                            wrap=True,
                        )
                        error_md = gr.Markdown(value="")

                    with gr.Tab("Query History"):
                        history_df = gr.Dataframe(
                            label="Session Query Log",
                            headers=["Time", "Mode", "Status", "Rows", "Latency", "Question", "SQL"],
                            interactive=False,
                            wrap=True,
                        )

        # ── Event Handlers ────────────────────────────────────────────────────
        def on_db_change(file_obj):
            info = inspect_database(file_obj)
            tables = info["tables"]
            first_tbl = tables[0] if tables else None
            preview = preview_table_rows(file_obj, first_tbl)
            return (
                render_db_stats_html(info),
                gr.update(choices=tables, value=first_tbl),
                preview,
                info["schema"],
            )

        def on_table_select(file_obj, table_name):
            return preview_table_rows(file_obj, table_name)

        def on_clear():
            return (
                "",
                render_kpi_html(),
                "",
                pd.DataFrame(),
                gr.update(value=None, visible=False),
                "",
                pd.DataFrame(),
                "",
            )

        def on_run(file_obj, question, mode, enable_repair, endpoint, mdl, history):
            if not file_obj:
                return (
                    render_kpi_html("No Database", "warn"),
                    "",
                    pd.DataFrame(),
                    gr.update(value=None, visible=False),
                    "",
                    pd.DataFrame(),
                    "Please upload or select a `.sqlite` database first.",
                    history,
                    pd.DataFrame(history),
                )
            if not question or not question.strip():
                return (
                    render_kpi_html("Empty Prompt", "warn"),
                    "",
                    pd.DataFrame(),
                    gr.update(value=None, visible=False),
                    "",
                    pd.DataFrame(),
                    "Please enter a natural language question.",
                    history,
                    pd.DataFrame(history),
                )

            db_path = Path(file_obj)
            schema = extract_sqlite_schema(db_path, include_sample_rows=2, include_foreign_keys=True)
            messages = build_chat_messages(question=question, schema=schema, db_id=db_path.stem)

            total_llm_ms = 0.0

            def _gen(msgs, temp: float = 0.0):
                nonlocal total_llm_ms
                content, ms = call_openai_compatible_api(
                    api_base=endpoint,
                    model_name=mdl,
                    messages=msgs,
                    api_key=api_key,
                    temperature=temp,
                )
                total_llm_ms += ms
                return content

            try:
                candidates = [_gen(messages, temp=0.0)]
                if mode == "Best-of-4 Execution Voting":
                    for _ in range(3):
                        candidates.append(_gen(messages, temp=0.7))

                selection = select_best_candidate_by_execution(candidates, db_path, timeout_sec=5.0)
                selection = apply_execution_self_repair(
                    base_prompt=messages,
                    initial_selection=selection,
                    db_path=db_path,
                    generate_fn=lambda m: _gen(m, temp=0.0),
                    max_repairs=1 if enable_repair else 0,
                    timeout_sec=5.0,
                )
            except Exception as exc:  # noqa: BLE001
                err_msg = f"**LLM API Error:** `{exc}`\n\nEnsure `ollama serve` (or vLLM) is running at `{endpoint}`."
                return (
                    render_kpi_html("API Error", "err"),
                    "",
                    pd.DataFrame(),
                    gr.update(value=None, visible=False),
                    "",
                    pd.DataFrame(),
                    err_msg,
                    history,
                    pd.DataFrame(history),
                )

            final_resp = selection["best_response"]
            think = extract_thinking(final_resp) or "(Direct SQL generation — no <think> block emitted)"
            sql = selection["best_sql"]
            exec_res = execute_sql_readonly(db_path, sql, timeout_sec=5.0)
            diag_table = build_candidate_diagnostics(candidates, db_path, sql)

            ts = datetime.now().strftime("%H:%M:%S")
            mode_short = "Best-of-4" if mode.startswith("Best-of-4") else "Greedy"

            if exec_res.success:
                df = pd.DataFrame(exec_res.rows, columns=exec_res.columns)
                csv_path = Path(tempfile.gettempdir()) / f"query_result_{int(time.time())}.csv"
                df.to_csv(csv_path, index=False)

                if selection.get("repaired"):
                    status_label = "Auto-Repaired"
                elif mode_short == "Best-of-4":
                    status_label = f"Consensus ({selection['vote_count']}/{selection['total_candidates']})"
                else:
                    status_label = "Success"

                kpi = render_kpi_html(
                    status_text=status_label,
                    status_cls="ok",
                    rows_text=f"{len(df)} rows × {len(df.columns)} cols",
                    llm_ms_text=f"{total_llm_ms/1000:.2f} s",
                    sql_ms_text=f"{exec_res.elapsed_ms:.2f} ms",
                )
                err_note = ""
                new_entry = {
                    "Time": ts,
                    "Mode": mode_short,
                    "Status": status_label,
                    "Rows": len(df),
                    "Latency": f"{total_llm_ms/1000:.2f}s",
                    "Question": question.strip(),
                    "SQL": sql,
                }
                updated_history = [new_entry] + list(history)
                return (
                    kpi,
                    sql,
                    df,
                    gr.update(value=str(csv_path), visible=True),
                    think,
                    diag_table,
                    err_note,
                    updated_history,
                    pd.DataFrame(updated_history),
                )

            status_label = f"Failed ({exec_res.error_category})"
            kpi = render_kpi_html(
                status_text=status_label,
                status_cls="err",
                rows_text="0 rows",
                llm_ms_text=f"{total_llm_ms/1000:.2f} s",
                sql_ms_text=f"{exec_res.elapsed_ms:.2f} ms",
            )
            err_note = f"**SQLite Execution Error (`{exec_res.error_category}`):** `{exec_res.error}`"
            new_entry = {
                "Time": ts,
                "Mode": mode_short,
                "Status": status_label,
                "Rows": 0,
                "Latency": f"{total_llm_ms/1000:.2f}s",
                "Question": question.strip(),
                "SQL": sql,
            }
            updated_history = [new_entry] + list(history)
            return (
                kpi,
                sql,
                pd.DataFrame(),
                gr.update(value=None, visible=False),
                think,
                diag_table,
                err_note,
                updated_history,
                pd.DataFrame(updated_history),
            )

        db_file.change(
            fn=on_db_change,
            inputs=[db_file],
            outputs=[db_stats_html, table_dropdown, table_preview_df, schema_box],
        )
        table_dropdown.change(
            fn=on_table_select,
            inputs=[db_file, table_dropdown],
            outputs=[table_preview_df],
        )

        # Quick example buttons populate question box immediately
        for btn, q_text in zip([ex_btn_1, ex_btn_2, ex_btn_3, ex_btn_4], EXAMPLE_QUESTIONS):
            btn.click(fn=lambda q=q_text: q, inputs=[], outputs=[question_in])

        run_inputs = [db_file, question_in, mode_radio, repair_chk, api_base_in, model_in, history_state]
        run_outputs = [kpi_html, sql_out, table_out, csv_download, think_out, diag_df, error_md, history_state, history_df]
        run_btn.click(fn=on_run, inputs=run_inputs, outputs=run_outputs)
        question_in.submit(fn=on_run, inputs=run_inputs, outputs=run_outputs)
        clear_btn.click(
            fn=on_clear,
            inputs=[],
            outputs=[question_in, kpi_html, sql_out, table_out, csv_download, think_out, diag_df, error_md],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Qwen3-4B Text-to-SQL Studio.")
    parser.add_argument("--api-base", default="http://localhost:11434/v1", help="OpenAI-compatible API base URL.")
    parser.add_argument("--model", default="qwen3-4b-sql", help="Served model name.")
    parser.add_argument("--api-key", default="EMPTY", help="API key if required.")
    parser.add_argument("--db-path", default="", help="Optional default SQLite database path.")
    parser.add_argument("--create-sample-db", action="store_true", help="Create & load a sample SQLite DB.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    args = parser.parse_args()

    default_db: Path | None = Path(args.db_path) if args.db_path else None
    if args.create_sample_db:
        default_db = create_sample_sqlite_db(PROJECT_ROOT / "data" / "sample_shop.sqlite")

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="slate",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )
    demo = build_demo(default_db=default_db, api_base=args.api_base, model_name=args.model, api_key=args.api_key)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        theme=theme,
        css=CUSTOM_CSS,
    )


if __name__ == "__main__":
    main()
