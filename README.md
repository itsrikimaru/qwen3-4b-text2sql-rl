# Qwen3-4B Text-to-SQL: Two-Stage Post-Training (SFT + GRPO) & Deployment

An end-to-end post-training, verifiable reinforcement learning (RLVR), benchmark evaluation, and lightweight deployment project built on **Qwen3-4B** for **Text-to-SQL** (Spider benchmark), engineered to run smoothly on a single **Google Colab Pro L4 (24GB)** GPU.

## Architecture

```mermaid
flowchart LR
    A["Spider Dataset + SQLite DBs"] --> B["src/data_prep.py<br/>DDL Extraction + Execution Filter"]
    B --> C["Stage 1: QLoRA SFT<br/>02_sft_qlora.ipynb"]
    C --> D["Stage 2: GRPO (RLVR)<br/>03_grpo_rlvr.ipynb"]
    E["src/rewards.py + SQLite Sandbox<br/>Format + Syntax + EX + Length"] --> D
    D --> F["src/evaluate.py<br/>Spider Dev EX & Error Taxonomy"]
    D --> G["GGUF Quantization (Q4_K_M / Q8_0)<br/>Ollama + deploy/app.py"]
```

## Project Layout

```text
.
├── configs/
│   └── project_config.yaml      # Centralized hyperparameters (SFT, GRPO, Eval)
├── src/
│   ├── prompts.py               # Standardized DDL prompt + <think>/<sql> parser
│   ├── sql_executor.py          # Read-only SQLite sandbox (timeout + Spider EX comparator)
│   ├── rewards.py               # 4 verifiable GRPO reward functions (TRL-compatible)
│   ├── data_prep.py             # Spider DDL extraction + Rejection Sampling filter
│   └── evaluate.py              # Spider Dev Execution Accuracy (EX) & Error Taxonomy report
├── notebooks/
│   ├── 01_baseline_eval.ipynb   # Week 1: Download Spider DBs + Zero-shot Baseline Eval
│   ├── 02_sft_qlora.ipynb       # Week 2: Stage-1 QLoRA SFT on Colab Pro L4
│   └── 03_grpo_rlvr.ipynb       # Week 3: Stage-2 Execution-Feedback GRPO + GGUF export
├── deploy/
│   └── app.py                   # Gradio interactive SQLite query demo
├── tests/
│   └── test_core.py             # Local unit tests (no GPU required)
└── requirements.txt
```

## 4-Week Execution Roadmap

- [x] **Week 1 (Baseline & Eval Infra)**: Upload repo to Google Drive (`MyDrive/qwen3-4b-text2sql-rl`), run `notebooks/01_baseline_eval.ipynb` on Colab L4 to build processed JSONL splits and record Zero-Shot Baseline EX + Error Taxonomy.
- [ ] **Week 2 (Stage-1 QLoRA SFT)**: Run `notebooks/02_sft_qlora.ipynb` on Colab L4; run an ablation comparing rule-based CoT vs. rejection-sampled CoT; record SFT EX gains.
- [ ] **Week 3 (Stage-2 GRPO / RLVR)**: Run `notebooks/03_grpo_rlvr.ipynb` using `src/rewards.py` (Format + Syntax + SQLite EX + Length/Repetition penalty); log reward curves & verify gains over SFT.
- [ ] **Week 4 (Quantization, Demo & Resume)**: Export GGUF (`Q4_K_M` / `Q8_0`), benchmark VRAM/TTFT/tokens-per-sec vs. EX, launch `deploy/app.py`, and finalize experiment tables & Bad Case analysis below.

## Experiment Results (Spider Dev, N=200 Fast Eval / Full Eval Pending)

| Stage / Model | Quantization | Spider Dev EX (%) | Executable Rate (%) | Strict Format (%) | Avg `<think>` Chars | Avg SQLite Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-4B Zero-Shot (Baseline) | 4-bit | **63.50%** | 86.50% | 0.00% | 0.0 | 3.73 ms |
| Qwen3-4B + Stage-1 SFT (QLoRA + Response-Only Loss) | 4-bit | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Qwen3-4B + SFT + GRPO (RLVR) | 4-bit | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| Qwen3-4B + SFT + GRPO (Deployed) | GGUF `Q4_K_M` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

### Baseline Error Taxonomy (73 / 200 Failures)
- `wrong_result`: **46** (63.0% of failures — SQL executes cleanly, logic/JOIN/aggregation mismatch)
- `syntax_error`: **22** (30.1% — formatting/SQLite dialect errors)
- `forbidden_or_empty`: **3** (4.1%)
- `schema_hallucination`: **2** (2.7% — DDL + 2 sample rows grounding already suppresses schema hallucination)

## Local Quickstart (Verify Code Before Uploading to Colab)

```bash
# Run unit tests (tests prompts, read-only SQLite sandbox, GRPO rewards, evaluation pipeline)
python3 -m unittest discover -s tests -v

# Preview the Gradio Demo UI locally with a built-in sample SQLite DB
python3 deploy/app.py --create-sample-db
```

## Deploying Exported GGUF with Ollama (Week 4)

```bash
# 1. Create an Ollama Modelfile pointing to your exported GGUF
cat << 'EOF' > Modelfile
FROM ./gguf_models/qwen3-4b-text2sql-unsloth.Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 4096
EOF

# 2. Register and serve locally
ollama create qwen3-4b-sql -f Modelfile
ollama serve

# 3. Launch Gradio Demo connected to Ollama
python3 deploy/app.py --api-base http://localhost:11434/v1 --model qwen3-4b-sql --create-sample-db
```
