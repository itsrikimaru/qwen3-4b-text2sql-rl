"""Qwen3-4B 自然语言查库工作台（Text-to-SQL Studio）— 明亮清新全中文 Gradio 6 界面。

核心特性：
- 明亮清爽浅色主题（亮白卡片 + 浅蓝紫渐变顶部战绩栏），无论系统深浅色均保持明亮通透
- 左侧数据库浏览器：自动统计表数/行数/外键数、数据表实时预览、DDL 与外键图谱高亮
- 右侧自然语言查库工作台：一键中文示例、4 项实时 KPI 卡片、CSV 导出、Best-of-4 投票诊断、历史记录

启动命令：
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
    "上海客户已完成订单的总金额是多少？",
    "列出每位客户的姓名、所在城市以及已完成订单的总消费额，按总消费从高到低排序",
    "哪些客户有已取消的订单？他们分别取消了什么商品？",
    "统计每年注册的客户人数，按注册年份升序排列",
]

LIGHT_MODE_HEAD = """
<script>
(() => {
  const forceLight = () => {
    document.documentElement.classList.remove('dark');
    document.body.classList.remove('dark');
    document.documentElement.style.colorScheme = 'light';
  };
  forceLight();
  const obs = new MutationObserver(forceLight);
  obs.observe(document.documentElement, { attributes: true, attributeFilter: ['class'] });
  obs.observe(document.body, { attributes: true, attributeFilter: ['class'] });
})();
</script>
"""

CUSTOM_CSS = """
:root, body, .gradio-container {
    --body-background-fill: #f8fafc !important;
    --background-fill-primary: #ffffff !important;
    --background-fill-secondary: #f1f5f9 !important;
    --border-color-primary: #e2e8f0 !important;
    --body-text-color: #0f172a !important;
    --body-text-color-subdued: #475569 !important;
    --block-background-fill: #ffffff !important;
    --block-border-color: #e2e8f0 !important;
    --block-label-background-fill: #f8fafc !important;
    --block-label-text-color: #334155 !important;
    --input-background-fill: #ffffff !important;
    --input-border-color: #cbd5e1 !important;
    background-color: #f8fafc !important;
    color: #0f172a !important;
}
.gradio-container {
    max-width: 1440px !important;
    margin: 0 auto !important;
    padding-top: 14px !important;
}
.hero-banner {
    background: linear-gradient(135deg, #eef2ff 0%, #e0f2fe 52%, #ecfdf5 100%);
    border: 1px solid #c7d2fe;
    border-radius: 16px;
    padding: 20px 26px;
    color: #0f172a;
    margin-bottom: 16px;
    box-shadow: 0 8px 24px -12px rgba(79, 70, 229, 0.18);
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
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: #1e1b4b;
}
.hero-sub {
    margin: 6px 0 0 0;
    font-size: 0.92rem;
    color: #475569;
}
.badge-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
}
.metric-badge {
    background: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 999px;
    padding: 5px 13px;
    font-size: 0.80rem;
    font-weight: 600;
    color: #334155;
    white-space: nowrap;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.metric-badge.highlight {
    background: #ecfdf5;
    border-color: #6ee7b7;
    color: #047857;
}
.metric-badge.indigo {
    background: #eef2ff;
    border-color: #a5b4fc;
    color: #3730a3;
}
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin: 8px 0 12px 0;
}
@media (max-width: 768px) {
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
.kpi-card {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 12px;
    padding: 12px 15px;
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.05);
}
.kpi-label {
    font-size: 0.76rem;
    font-weight: 600;
    color: #64748b;
    margin-bottom: 4px;
}
.kpi-value {
    font-size: 1.08rem;
    font-weight: 700;
    color: #0f172a;
}
.kpi-value.ok { color: #059669; }
.kpi-value.warn { color: #d97706; }
.kpi-value.err { color: #dc2626; }
.db-stat-strip {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 8px;
    margin: 6px 0 10px 0;
}
.db-stat-box {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 8px 10px;
    text-align: center;
}
.db-stat-num {
    font-size: 1.12rem;
    font-weight: 800;
    color: #3730a3;
}
.db-stat-lbl {
    font-size: 0.74rem;
    color: #64748b;
}
.example-chip button {
    font-size: 0.82rem !important;
    text-align: left !important;
    justify-content: flex-start !important;
    background: #ffffff !important;
    border: 1px solid #cbd5e1 !important;
    color: #1e293b !important;
}
.example-chip button:hover {
    background: #eef2ff !important;
    border-color: #818cf8 !important;
    color: #3730a3 !important;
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
        f'<div class="db-stat-box"><div class="db-stat-num">{len(info["tables"])}</div><div class="db-stat-lbl">数据表数量</div></div>'
        f'<div class="db-stat-box"><div class="db-stat-num">{info["total_rows"]}</div><div class="db-stat-lbl">总记录行数</div></div>'
        f'<div class="db-stat-box"><div class="db-stat-num">{info["fk_count"]}</div><div class="db-stat-lbl">外键关联</div></div>'
        "</div>"
    )


def render_kpi_html(
    status_text: str = "就绪（等待提问）",
    status_cls: str = "",
    rows_text: str = "—",
    llm_ms_text: str = "—",
    sql_ms_text: str = "—",
) -> str:
    return (
        '<div class="kpi-grid">'
        f'<div class="kpi-card"><div class="kpi-label">执行状态</div><div class="kpi-value {status_cls}">{html.escape(status_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">返回结果规模</div><div class="kpi-value">{html.escape(rows_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">模型推理耗时</div><div class="kpi-value">{html.escape(llm_ms_text)}</div></div>'
        f'<div class="kpi-card"><div class="kpi-label">SQLite 沙箱耗时</div><div class="kpi-value">{html.escape(sql_ms_text)}</div></div>'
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
                "候选编号": f"#{idx}（{'贪心解码' if idx == 1 else '温度采样'}）",
                "沙箱状态": "执行成功" if res.success else f"失败: {res.error_category}",
                "返回行数": len(res.rows) if res.success else 0,
                "投票结果": "多数胜出" if is_winner else "—",
                "生成的 SQL": sql,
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
          <h1 class="hero-title">Qwen3-4B 自然语言查库工作台</h1>
          <p class="hero-sub">端侧私有化 Text-to-SQL · 两阶段后训练（SFT + GRPO）· 执行反馈 Test-Time Scaling · 只读 SQLite 安全沙箱</p>
        </div>
        <div class="badge-row">
          <span class="metric-badge highlight">全量 Spider Dev EX：80.93%</span>
          <span class="metric-badge highlight">SQL 可执行率：98.84%</span>
          <span class="metric-badge indigo">0 语法错误 · 本地离线</span>
          <span class="metric-badge">GGUF Q4_K_M · 2.3 GB</span>
        </div>
      </div>
    </div>
    """

    with gr.Blocks(title="Qwen3-4B 自然语言查库工作台") as demo:
        history_state = gr.State([])
        gr.HTML(hero_html)

        with gr.Row(equal_height=False):
            # ── 左侧栏：数据库浏览器与推理配置 ────────────────────────────────
            with gr.Column(scale=4, min_width=320):
                with gr.Group():
                    db_file = gr.File(
                        label="选择或上传 SQLite 数据库（.sqlite / .db）",
                        value=str(default_db) if default_db and default_db.exists() else None,
                        file_types=[".sqlite", ".db"],
                    )
                    db_stats_html = gr.HTML(render_db_stats_html(init_info))

                with gr.Tabs():
                    with gr.Tab("数据表预览"):
                        table_dropdown = gr.Dropdown(
                            label="选择要预览的数据表",
                            choices=init_tables,
                            value=init_table_val,
                            interactive=True,
                        )
                        table_preview_df = gr.Dataframe(
                            value=init_preview_df,
                            label="表数据样例（前 10 行）",
                            interactive=False,
                            wrap=True,
                        )
                    with gr.Tab("表结构 DDL 与外键"):
                        schema_box = gr.Code(
                            label="自动提取的 SQLite DDL 与外键图谱",
                            language="sql",
                            value=init_info["schema"],
                            lines=15,
                        )

                with gr.Accordion("推理策略与服务设置（可展开切换投票模式）", open=False):
                    mode_radio = gr.Radio(
                        label="推理期扩展策略（Test-Time Scaling）",
                        choices=["单路贪心（快速 Pass@1）", "Best-of-4 执行结果多数投票"],
                        value="单路贪心（快速 Pass@1）",
                        info="Best-of-4 会生成 4 条候选 SQL 并在 SQLite 沙箱试跑，按执行结果一致性投票选优。",
                    )
                    repair_chk = gr.Checkbox(
                        label="开启 1 轮 SQLite 报错自动修复（Self-Repair）",
                        value=True,
                    )
                    api_base_in = gr.Textbox(label="本地推理接口地址（Ollama / vLLM）", value=api_base)
                    model_in = gr.Textbox(label="加载的模型名称", value=model_name)

            # ── 右侧工作区：自然语言提问 → SQL → 实时查库结果 ─────────────────
            with gr.Column(scale=8, min_width=480):
                question_in = gr.Textbox(
                    label="用自然语言向数据库提问（支持中文 / 英文）",
                    placeholder="例如：上海客户已完成订单的总金额是多少？",
                    lines=2,
                )
                with gr.Row():
                    run_btn = gr.Button("生成并执行 SQL", variant="primary", scale=3)
                    clear_btn = gr.Button("清空结果", variant="secondary", scale=1)

                gr.Markdown("**快捷示例问题（点击一键填入）：**")
                with gr.Row():
                    ex_btn_1 = gr.Button(EXAMPLE_QUESTIONS[0], size="sm", elem_classes=["example-chip"])
                    ex_btn_2 = gr.Button(EXAMPLE_QUESTIONS[1], size="sm", elem_classes=["example-chip"])
                with gr.Row():
                    ex_btn_3 = gr.Button(EXAMPLE_QUESTIONS[2], size="sm", elem_classes=["example-chip"])
                    ex_btn_4 = gr.Button(EXAMPLE_QUESTIONS[3], size="sm", elem_classes=["example-chip"])

                kpi_html = gr.HTML(render_kpi_html())

                with gr.Tabs():
                    with gr.Tab("SQL 与查询结果"):
                        sql_out = gr.Code(label="模型生成的 SQLite 查询语句", language="sql", lines=4)
                        table_out = gr.Dataframe(
                            label="SQLite 实时执行结果表",
                            interactive=False,
                            wrap=True,
                        )
                        with gr.Row():
                            csv_download = gr.File(label="导出查询结果（CSV）", interactive=False, visible=False)

                    with gr.Tab("投票诊断与推理过程"):
                        think_out = gr.Textbox(
                            label="模型思考轨迹（<think>）",
                            lines=4,
                            interactive=False,
                        )
                        diag_df = gr.Dataframe(
                            label="候选 SQL 沙箱试跑与多数投票明细",
                            interactive=False,
                            wrap=True,
                        )
                        error_md = gr.Markdown(value="")

                    with gr.Tab("查询历史记录"):
                        history_df = gr.Dataframe(
                            label="本次会话查询日志",
                            headers=["时间", "策略", "状态", "行数", "耗时", "自然语言问题", "生成的 SQL"],
                            interactive=False,
                            wrap=True,
                        )

        # ── 事件回调 ──────────────────────────────────────────────────────────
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
                    render_kpi_html("未选择数据库", "warn"),
                    "",
                    pd.DataFrame(),
                    gr.update(value=None, visible=False),
                    "",
                    pd.DataFrame(),
                    "请先在左侧选择或上传一个 `.sqlite` / `.db` 数据库文件。",
                    history,
                    pd.DataFrame(history),
                )
            if not question or not question.strip():
                return (
                    render_kpi_html("请输入问题", "warn"),
                    "",
                    pd.DataFrame(),
                    gr.update(value=None, visible=False),
                    "",
                    pd.DataFrame(),
                    "请先输入一句自然语言查询问题，或点击上方快捷示例。",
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

            is_voting = mode.startswith("Best-of-4")
            try:
                candidates = [_gen(messages, temp=0.0)]
                if is_voting:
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
                err_msg = f"**推理接口连接失败：** `{exc}`\n\n请确认本地已启动 `ollama serve`（当前地址：`{endpoint}`）。"
                return (
                    render_kpi_html("接口连接失败", "err"),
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
            think = extract_thinking(final_resp) or "（模型直接生成结构化 SQL，未输出冗长思考段）"
            sql = selection["best_sql"]
            exec_res = execute_sql_readonly(db_path, sql, timeout_sec=5.0)
            diag_table = build_candidate_diagnostics(candidates, db_path, sql)

            ts = datetime.now().strftime("%H:%M:%S")
            mode_short = "Best-of-4" if is_voting else "单路贪心"

            if exec_res.success:
                df = pd.DataFrame(exec_res.rows, columns=exec_res.columns)
                csv_path = Path(tempfile.gettempdir()) / f"query_result_{int(time.time())}.csv"
                df.to_csv(csv_path, index=False)

                if selection.get("repaired"):
                    status_label = "报错自修复成功"
                elif is_voting:
                    status_label = f"投票一致 ({selection['vote_count']}/{selection['total_candidates']})"
                else:
                    status_label = "执行成功"

                kpi = render_kpi_html(
                    status_text=status_label,
                    status_cls="ok",
                    rows_text=f"{len(df)} 行 × {len(df.columns)} 列",
                    llm_ms_text=f"{total_llm_ms/1000:.2f} 秒",
                    sql_ms_text=f"{exec_res.elapsed_ms:.2f} ms",
                )
                err_note = ""
                new_entry = {
                    "时间": ts,
                    "策略": mode_short,
                    "状态": status_label,
                    "行数": len(df),
                    "耗时": f"{total_llm_ms/1000:.2f}s",
                    "自然语言问题": question.strip(),
                    "生成的 SQL": sql,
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

            status_label = f"执行失败（{exec_res.error_category}）"
            kpi = render_kpi_html(
                status_text=status_label,
                status_cls="err",
                rows_text="0 行",
                llm_ms_text=f"{total_llm_ms/1000:.2f} 秒",
                sql_ms_text=f"{exec_res.elapsed_ms:.2f} ms",
            )
            err_note = f"**SQLite 沙箱报错（`{exec_res.error_category}`）：** `{exec_res.error}`"
            new_entry = {
                "时间": ts,
                "策略": mode_short,
                "状态": status_label,
                "行数": 0,
                "耗时": f"{total_llm_ms/1000:.2f}s",
                "自然语言问题": question.strip(),
                "生成的 SQL": sql,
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
    parser = argparse.ArgumentParser(description="启动 Qwen3-4B 自然语言查库工作台")
    parser.add_argument("--api-base", default="http://localhost:11434/v1", help="OpenAI 兼容推理接口地址")
    parser.add_argument("--model", default="qwen3-4b-sql", help="模型名称")
    parser.add_argument("--api-key", default="EMPTY", help="API Key（本地 Ollama 可留空）")
    parser.add_argument("--db-path", default="", help="默认加载的 SQLite 数据库路径")
    parser.add_argument("--create-sample-db", action="store_true", help="创建并载入内置电商示例库")
    parser.add_argument("--share", action="store_true", help="生成临时公网演示链接")
    parser.add_argument("--port", type=int, default=7860, help="服务端口")
    args = parser.parse_args()

    default_db: Path | None = Path(args.db_path) if args.db_path else None
    if args.create_sample_db:
        default_db = create_sample_sqlite_db(PROJECT_ROOT / "data" / "sample_shop.sqlite")

    theme = gr.themes.Soft(
        primary_hue="indigo",
        secondary_hue="sky",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "PingFang SC", "Microsoft YaHei", "ui-sans-serif", "sans-serif"],
        font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],
    )
    demo = build_demo(default_db=default_db, api_base=args.api_base, model_name=args.model, api_key=args.api_key)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=args.share,
        theme=theme,
        css=CUSTOM_CSS,
        head=LIGHT_MODE_HEAD,
    )


if __name__ == "__main__":
    main()
