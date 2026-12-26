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
│   ├── prompts.py               # Standardized DDL prompt, <think>/<sql> parser & repair prompts
│   ├── sql_executor.py          # Read-only SQLite sandbox (timeout + FK DDL + Spider EX comparator)
│   ├── rewards.py               # GRPO v2 EX-dominant (+2.0) & dense-shaping verifiable rewards
│   ├── inference_scaling.py     # Test-Time Scaling: Best-of-N execution voting & 1-turn self-repair
│   ├── data_prep.py             # Spider DDL extraction + Rejection Sampling + Hard-Query Curriculum
│   └── evaluate.py              # Spider Dev Execution Accuracy (EX) & Error Taxonomy report
├── notebooks/
│   ├── 01_baseline_eval.ipynb                 # Week 1: Download Spider DBs + Zero-shot Baseline Eval
│   ├── 02_sft_qlora.ipynb                     # Week 2: Stage-1 QLoRA SFT on Colab Pro L4
│   ├── 03_grpo_rlvr.ipynb                     # Week 3a: Stage-2 GRPO v1 (Proxy-Reward Gaming baseline)
│   ├── 04_grpo_v2_and_test_time_scaling.ipynb # Week 3b: GRPO v2 + Self-Repair + Best-of-8 Voting
│   └── 05_final_ablation_and_export.ipynb     # Week 4: FK Dev Ablation + Full Dev (1034) + GGUF & Profiler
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
- [ ] **Week 4 (Full Dev Eval, GGUF Quantization, Demo & Resume)**: Run SFT vs GRPO v2 Best-of-8 ablation + Full Spider Dev (`N=1,034`), export GGUF (`Q4_K_M`), benchmark latency/VRAM, launch `deploy/app.py`, and publish model card on Hugging Face.

## Experiment Results (Spider Dev, N=200 Fast Eval / Full Eval Next)

| Stage / Model | Inference Mode | Spider Dev EX (%) | Executable Rate (%) | Strict Format (%) | Avg `<think>` Chars | Avg SQLite Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Qwen3-4B Zero-Shot (Baseline) | Greedy (Pass@1) | 63.50% | 86.50% | 0.00% | 0.0 | 3.73 ms |
| Qwen3-4B + Stage-1 SFT (QLoRA + Response-Only Loss) | Greedy (Pass@1) | 68.00% (+4.50%) | 86.50% | **100.00%** | 183.6 | 4.11 ms |
| Qwen3-4B + SFT + GRPO v1 (Unfiltered, Aux-Heavy) | Greedy (Pass@1) | 66.50% | 88.00% | **100.00%** | 183.5 | 4.06 ms |
| Qwen3-4B + SFT + GRPO v2 (Hard-Curriculum, `EX=+2.0`) | Greedy (Pass@1) | 66.50% | 86.00% | 56.00% | 103.3 | 4.03 ms |
| Qwen3-4B + GRPO v2 + 1-Turn Self-Repair | Greedy + Repair | 67.50% | 91.00% | 48.50% | 87.7 | 3.94 ms |
| **Qwen3-4B + GRPO v2 + Best-of-8 Voting + Self-Repair** | **Test-Time Scaling** | **73.50% (+10.00%)** | **97.50%** | 49.50% | 90.5 | 3.98 ms |
| Best Model (Deployed GGUF `Q4_K_M`) | Full Dev (`N=1,034`) | *Next* | *Next* | *Next* | *Next* | *Next* |

### Error Taxonomy Evolution (Error-Driven Post-Training & Test-Time Scaling)
| Error Category | Baseline | Stage-1 SFT | GRPO v1 | GRPO v2 | + Self-Repair | **+ Best-of-8 + Repair** | Key Engineering Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `syntax_error` | 22 | **0** | **0** | **0** | **0** | **0** | Eliminated 100% by Stage-1 SFT |
| `forbidden_or_empty` | 3 | **0** | **0** | **0** | **0** | **0** | Eliminated 100% by Stage-1 SFT |
| `schema_hallucination` | 2 | 27 | 24 | 28 | 18 | **5** | Self-Repair cut hallucinations by 36%; Best-of-8 + Repair cut them by **82% (28 → 5)** |
| `wrong_result` | 46 | **37** | 43 | 39 | 47 | 48 | Remaining bottleneck is pure semantic/SQL logic; GRPO v2 also revealed format-weight compression (`0.2 -> 0.1`) caused `<think>` skipping (`100% -> 56%`) |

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
