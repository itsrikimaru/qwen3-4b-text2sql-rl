# Qwen3-4B Text-to-SQL: Two-Stage Post-Training (SFT + GRPO) & Test-Time Scaling

> **Headline Result (Full Spider Dev, N=1,033):** **80.93% Execution Accuracy (EX)** (+17.43% over Zero-Shot Baseline) | **98.84% SQL Executable Rate** | **0 Syntax Errors** | **1.06% Schema Hallucination (11/1,033)** | **3.77 GB Peak VRAM (39.4 tok/s on L4)** | **2.3 GB GGUF (`Q4_K_M`)** — trained and evaluated on a single **Colab Pro L4 (24GB)** GPU.

An end-to-end post-training, verifiable reinforcement learning (RLVR), benchmark evaluation, Test-Time Scaling, and lightweight deployment project built on **Qwen3-4B** for **Text-to-SQL** (Spider benchmark).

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
│   ├── prompts.py               # Standardized DDL prompt, <think>/<sql> parser & repair prompts
│   ├── sql_executor.py          # Read-only SQLite sandbox (timeout + FK DDL + Spider EX comparator)
│   ├── rewards.py               # GRPO v2 EX-dominant (+2.0) & DeepSeek/Arctic strict binary RLVR rewards
│   ├── preference_data.py       # On-Policy SQLite-verified hard-negative preference miner (DPO / ORPO)
│   ├── inference_scaling.py     # Test-Time Scaling: Best-of-N execution voting & 1-turn self-repair
│   ├── data_prep.py             # Spider DDL extraction + Rejection Sampling + Hard-Query Curriculum
│   └── evaluate.py              # Spider Dev Execution Accuracy (EX) & Error Taxonomy report
├── notebooks/
│   ├── 01_baseline_eval.ipynb                 # Week 1: Download Spider DBs + Zero-shot Baseline Eval
│   ├── 02_sft_qlora.ipynb                     # Week 2: Stage-1 QLoRA SFT on Colab Pro L4
│   ├── 03_grpo_rlvr.ipynb                     # Week 3a: Stage-2 GRPO v1 (Proxy-Reward Gaming baseline)
│   ├── 04_grpo_v2_and_test_time_scaling.ipynb # Week 3b: GRPO v2 + Self-Repair + Best-of-8 Voting
│   ├── 05_final_ablation_and_export.ipynb     # Week 4: FK Dev Ablation + Full Dev (1033) + GGUF & Profiler
│   └── 06_frontier_rl_benchmark.ipynb         # Frontier Suite: On-Policy DPO, ORPO, DAPO, MiniMax CISPO, Qwen3 GSPO
├── docs/
│   └── INTERVIEW_AND_RESUME_GUIDE.md          # Tailored STAR resume bullets & LLM interview Q&A
├── deploy/
│   └── app.py                   # Gradio interactive SQLite query demo
├── tests/
│   └── test_core.py             # Local unit tests (no GPU required)
└── requirements.txt
```

## 4-Week Execution Roadmap

- [x] **Week 1 (Baseline & Eval Infra)**: Upload repo to Google Drive (`MyDrive/qwen3-4b-text2sql-rl`), run `notebooks/01_baseline_eval.ipynb` on Colab L4 to build processed JSONL splits and record Zero-Shot Baseline EX + Error Taxonomy.
- [x] **Week 2 (Stage-1 QLoRA SFT)**: Run `notebooks/02_sft_qlora.ipynb` on Colab L4 with Response-Only Loss Masking; record SFT EX gains (`63.50% -> 68.00%`) and diagnose cross-DB `schema_hallucination` shift (`2 -> 27`).
- [x] **Week 3 (Stage-2 GRPO v1/v2 + Test-Time Scaling)**: Run `03_grpo_rlvr.ipynb` and `04_grpo_v2_and_test_time_scaling.ipynb`; diagnose Proxy-Reward Gaming & Format-Reward tradeoff, then combine **Execution-Guided Best-of-8 Majority Voting + 1-Turn Self-Repair** to reach **73.50% EX (+10.00% vs Baseline)** and **97.50% Executable Rate**.
- [x] **Week 4 (Full Dev Eval, GGUF Quantization, Demo & Resume)**: Rebuilt Spider Dev with explicit Foreign Keys, achieved **80.93% EX (836/1,033)** and **98.84% Executable Rate** on Full Spider Dev, exported GGUF (`Q4_K_M`), and finalized resume & interview guide.

## Experiment Results

| Stage / Model | Eval Split | Inference Mode | Execution Accuracy (EX) | Executable Rate | Strict Format | Avg `<think>` Chars | Avg SQLite Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-4B Zero-Shot (Baseline) | Dev (N=200) | Greedy (Pass@1) | 63.50% | 86.50% | 0.00% | 0.0 | 3.73 ms |
| Qwen3-4B + Stage-1 SFT (QLoRA + Response-Only Loss) | Dev (N=200) | Greedy (Pass@1) | 68.00% (+4.50%) | 86.50% | **100.00%** | 183.6 | 4.11 ms |
| Qwen3-4B + SFT + GRPO v1 (Unfiltered, Aux-Heavy) | Dev (N=200) | Greedy (Pass@1) | 66.50% | 88.00% | **100.00%** | 183.5 | 4.06 ms |
| Qwen3-4B + SFT + GRPO v2 (Hard-Curriculum, `EX=+2.0`) | Dev (N=200) | Greedy (Pass@1) | 66.50% | 86.00% | 56.00% | 103.3 | 4.03 ms |
| Qwen3-4B + GRPO v2 + 1-Turn Self-Repair | Dev (N=200) | Greedy + Repair | 67.50% | 91.00% | 48.50% | 87.7 | 3.94 ms |
| Qwen3-4B + GRPO v2 + Best-of-8 Voting + Self-Repair | Dev (N=200) | Test-Time Scaling | 73.50% (+10.00%) | 97.50% | 49.50% | 90.5 | 3.98 ms |
| Qwen3-4B + Stage-1 SFT + Explicit FK + Best-of-8 + Repair | Dev (N=200) | Test-Time Scaling | **74.50% (+11.00%)** | **98.00%** | 86.50% | 157.6 | 5.77 ms |
| **Qwen3-4B Winning Model (SFT) + FK + Best-of-4 + Repair** | **Full Spider Dev (N=1,033)** | **Test-Time Scaling** | **80.93% (836/1,033)** | **98.84%** | **94.87%** | **177.1** | **9.25 ms** |

### Inference Efficiency & Quantization Profile (NVIDIA L4, 20-Query Benchmark)
| Artifact / Runtime | Footprint / Peak VRAM | Avg Latency | Avg New Tokens | Throughput |
| :--- | :---: | :---: | :---: | :---: |
| 4-bit QLoRA Adapter (`outputs/sft_qwen3_4b/final_adapter`) | **3.77 GB** Peak VRAM | **1,570.1 ms** | 61.9 | **39.4 tokens/s** |
| Merged GGUF Quantized (`Qwen3-4B-Instruct-2507.Q4_K_M.gguf`) | **2.3 GB** Disk (~2.8 GB RAM) | Local Mac / Edge CPU+Metal | — | Ollama Ready |

### Error Taxonomy Evolution (Error-Driven Post-Training & Test-Time Scaling)
| Error Category | Baseline (N=200) | Stage-1 SFT (N=200) | GRPO v1 (N=200) | GRPO v2 (N=200) | GRPO v2 + Best-of-8 (N=200) | SFT + FK + Best-of-8 (N=200) | **Full Dev Best + FK + Best-of-4 (N=1,033)** | Key Engineering Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `syntax_error` | 22 (11.0%) | **0** | **0** | **0** | **0** | **0** | **0 (0.00%)** | Eliminated 100% by Stage-1 SFT + Response-Only Loss |
| `forbidden_or_empty` | 3 (1.5%) | **0** | **0** | **0** | **0** | **0** | **0 (0.00%)** | Eliminated 100% by Stage-1 SFT |
| `schema_hallucination` | 2 (1.0%) | 27 (13.5%) | 24 (12.0%) | 28 (14.0%) | 5 (2.5%) | **4 (2.0%)** | **11 (1.06%)** | Explicit FK DDL + Execution Voting + 1-Turn Self-Repair crushed hallucinations by **92%** vs SFT |
| `wrong_result` | 46 (23.0%) | 37 (18.5%) | 43 (21.5%) | 39 (19.5%) | 48 (24.0%) | 47 (23.5%) | **185 (17.91%)** | Fair N=200 ablation proved SFT+FK (74.5%, 86.5% format) beat GRPO v2 (73.5%, 49.5% format) |
| `other_runtime_error` | 0 | 0 | 0 | 0 | 0 | 0 | **1 (0.10%)** | Virtually zero runtime failures across all 20 unseen databases |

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
