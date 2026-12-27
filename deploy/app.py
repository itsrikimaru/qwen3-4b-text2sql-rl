"""Interactive Gradio Demo for Qwen3-4B Text-to-SQL (supports Ollama/vLLM API or local SQLite).

Usage:
  # 1. With local Ollama / vLLM OpenAI-compatible server:
  python deploy/app.py --api-base http://localhost:11434/v1 --model qwen3-4b-sql

  # 2. Quick UI preview with a built-in sample SQLite database (no GPU needed):
  python deploy/app.py --create-sample-db
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys
import time
import urllib.request

import gradio as gr
import pandas as pd

# Allow running directly via `python deploy/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference_scaling import apply_execution_self_repair, select_best_candidate_by_execution
from src.prompts import build_chat_messages, extract_sql, extract_thinking
from src.sql_executor import execute_sql_readonly, extract_sqlite_schema


def create_sample_sqlite_db(db_path: Path) -> Path:
    """Create a small e-commerce SQLite DB for immediate local demo testing."""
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
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
    if reasoning and "<think>" not in content.lower():
        content = f"<think>\n{reasoning.strip()}\n</think>\n{content}"
    return content, elapsed_ms


def build_demo(default_db: Path | None, api_base: str, model_name: str, api_key: str) -> gr.Blocks:
    with gr.Blocks(title="Qwen3-4B Text-to-SQL (SFT + GRPO) Demo") as demo:
        gr.Markdown(
            "# Qwen3-4B Text-to-SQL Live Demo\n"
            "Upload any SQLite database (`.sqlite` / `.db`), ask a question in natural language, "
            "and inspect the model's `<think>` reasoning, generated SQL, and live execution table."
        )

        with gr.Row():
            with gr.Column(scale=1):
                db_file = gr.File(
                    label="SQLite Database (.sqlite / .db)",
                    value=str(default_db) if default_db and default_db.exists() else None,
                    file_types=[".sqlite", ".db"],
                )
                api_base_in = gr.Textbox(label="Inference API Base (Ollama / vLLM)", value=api_base)
                model_in = gr.Textbox(label="Model Name", value=model_name)
                schema_box = gr.Code(
                    label="Extracted Database Schema (DDL)",
                    language="sql",
                    value=extract_sqlite_schema(default_db, include_sample_rows=2)
                    if default_db and default_db.exists()
                    else "",
                    lines=12,
                )

            with gr.Column(scale=2):
                question_in = gr.Textbox(
                    label="Natural Language Question",
                    placeholder="e.g., What is the total completed order amount for customers in Shanghai?",
                    lines=2,
                )
                repair_chk = gr.Checkbox(
                    label="Enable 1-Turn SQLite Execution-Feedback Self-Repair",
                    value=True,
                )
                run_btn = gr.Button("Generate & Execute SQL", variant="primary")

                think_out = gr.Textbox(label="Model Reasoning (<think>)", lines=4)
                sql_out = gr.Code(label="Generated SQL (<sql>)", language="sql", lines=4)
                status_out = gr.Markdown(label="Execution Status")
                table_out = gr.Dataframe(label="Live SQLite Query Results")

        def on_db_change(file_obj):
            if not file_obj:
                return ""
            return extract_sqlite_schema(file_obj, include_sample_rows=2)

        def on_run(file_obj, question, endpoint, mdl, enable_repair):
            if not file_obj:
                return "", "", "Please upload or select a `.sqlite` database first.", pd.DataFrame()
            if not question or not question.strip():
                return "", "", "Please enter a question.", pd.DataFrame()

            db_path = Path(file_obj)
            schema = extract_sqlite_schema(db_path, include_sample_rows=2)
            messages = build_chat_messages(question=question, schema=schema, db_id=db_path.stem)

            total_llm_ms = 0.0

            def _gen(msgs):
                nonlocal total_llm_ms
                content, ms = call_openai_compatible_api(
                    api_base=endpoint,
                    model_name=mdl,
                    messages=msgs,
                    api_key=api_key,
                )
                total_llm_ms += ms
                return content

            try:
                raw_resp = _gen(messages)
                selection = select_best_candidate_by_execution([raw_resp], db_path, timeout_sec=5.0)
                selection = apply_execution_self_repair(
                    base_prompt=messages,
                    initial_selection=selection,
                    db_path=db_path,
                    generate_fn=_gen,
                    max_repairs=1 if enable_repair else 0,
                    timeout_sec=5.0,
                )
            except Exception as exc:  # noqa: BLE001
                return (
                    "",
                    "",
                    f"**LLM API Error:** `{exc}`\n\nStart Ollama (`ollama serve`) or vLLM first, or check API Base.",
                    pd.DataFrame(),
                )

            final_resp = selection["best_response"]
            think = extract_thinking(final_resp) or "(No <think> block returned)"
            sql = selection["best_sql"]
            exec_res = execute_sql_readonly(db_path, sql, timeout_sec=5.0)

            if exec_res.success:
                df = pd.DataFrame(exec_res.rows, columns=exec_res.columns)
                repair_badge = " | **Auto-Repaired in 1 Turn**" if selection.get("repaired") else ""
                status = (
                    f"**Success**{repair_badge} | Rows returned: `{len(exec_res.rows)}` | "
                    f"LLM latency: `{total_llm_ms:.0f} ms` | SQLite exec: `{exec_res.elapsed_ms:.2f} ms`"
                )
                return think, sql, status, df

            status = (
                f"**SQL Execution Failed** (`{exec_res.error_category}`): `{exec_res.error}` | "
                f"LLM latency: `{total_llm_ms:.0f} ms`"
            )
            return think, sql, status, pd.DataFrame()

        db_file.change(fn=on_db_change, inputs=[db_file], outputs=[schema_box])
        run_btn.click(
            fn=on_run,
            inputs=[db_file, question_in, api_base_in, model_in, repair_chk],
            outputs=[think_out, sql_out, status_out, table_out],
        )

    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch Text-to-SQL Gradio Demo.")
    parser.add_argument("--api-base", default="http://localhost:11434/v1", help="OpenAI-compatible API base URL.")
    parser.add_argument("--model", default="qwen3-4b-sql", help="Served model name.")
    parser.add_argument("--api-key", default="EMPTY", help="API key if required.")
    parser.add_argument("--db-path", default="", help="Optional default SQLite database path.")
    parser.add_argument("--create-sample-db", action="store_true", help="Create & load a sample SQLite DB.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link (handy in Colab).")
    parser.add_argument("--port", type=int, default=7860, help="Server port.")
    args = parser.parse_args()

    default_db: Path | None = Path(args.db_path) if args.db_path else None
    if args.create_sample_db:
        default_db = create_sample_sqlite_db(PROJECT_ROOT / "data" / "sample_shop.sqlite")

    demo = build_demo(default_db=default_db, api_base=args.api_base, model_name=args.model, api_key=args.api_key)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
