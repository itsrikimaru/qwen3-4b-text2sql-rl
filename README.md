# Qwen3-4B Text-to-SQL: Frontier Post-Training Benchmark (SFT / DPO / ORPO / GRPO / DAPO / CISPO / GSPO) & Test-Time Scaling

> **Headline Results:** **70.50% Pass@1 EX** via Multi-Domain True-CoT SFT (and **100.00% Executable Rate, 0/200 Errors** with Best-of-4 + Repair) | **70.00% Pass@1 EX** via On-Policy ORPO & **68.50%** via MiniMax CISPO | **80.93% EX (836/1,033)** & **98.84% Executable Rate** on **Full Spider Dev** | **BIRD-SQL Mini-Dev OOD Stress Test** exposing SFT Catastrophic Forgetting | **3.77 GB Peak VRAM (39.4 tok/s on L4)** | **2.3 GB GGUF (`Q4_K_M`)** offline Chinese SQL Studio.

An end-to-end post-training, frontier RLVR benchmark (DeepSeek / ByteDance DAPO / MiniMax CISPO / Qwen3 GSPO / On-Policy DPO & ORPO), Test-Time Scaling, and lightweight local deployment project built on **Qwen3-4B** for **Text-to-SQL** (Spider benchmark).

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
│   ├── cot_and_bird.py          # True-CoT streaming (`SynSQL-2.5M`) & BIRD-SQL Mini-Dev evaluator
│   ├── data_prep.py             # Spider DDL extraction + Rejection Sampling + Hard-Query Curriculum
│   └── evaluate.py              # Spider / BIRD Execution Accuracy (EX) & Error Taxonomy report
├── notebooks/
│   ├── 01_baseline_eval.ipynb                 # Week 1: Download Spider DBs + Zero-shot Baseline Eval
│   ├── 02_sft_qlora.ipynb                     # Week 2: Stage-1 QLoRA SFT on Colab Pro L4
│   ├── 03_grpo_rlvr.ipynb                     # Week 3a: Stage-2 GRPO v1 (Proxy-Reward Gaming baseline)
│   ├── 04_grpo_v2_and_test_time_scaling.ipynb # Week 3b: GRPO v2 + Self-Repair + Best-of-8 Voting
│   ├── 05_final_ablation_and_export.ipynb     # Week 4: FK Dev Ablation + Full Dev (1033) + GGUF & Profiler
│   ├── 06_frontier_rl_benchmark.ipynb         # Frontier Suite: On-Policy DPO, ORPO, DAPO, MiniMax CISPO, Qwen3 GSPO
│   └── 07_true_cot_and_bird_benchmark.ipynb   # Upgrade 2.0: SynSQL-2.5M True-CoT SFT + BIRD Mini-Dev Dual Benchmark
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

## Unified Post-Training & Frontier RL Benchmark Leaderboard

All post-training methods start from the **exact same `Stage-1 QLoRA SFT` checkpoint** (`outputs/sft_qwen3_4b/final_adapter`) and are evaluated under controlled greedy Pass@1 decoding on Spider Dev (`N=200` fast benchmark; final system verified on full `N=1,033`).

| Stage / Method | Eval Split | Inference Mode | Execution Accuracy (EX) | Executable Rate | Strict Format | Schema Halluc. | Wrong Result |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| Zero-Shot Baseline (`Qwen3-4B-Instruct`) | Dev (N=200) | Greedy (Pass@1) | 63.50% | 86.50% | 0.00% | 2 | 46 |
| Stage-1 QLoRA SFT (Response-Only Loss) | Dev (N=200) | Greedy (Pass@1) | 68.00% (+4.50%) | 86.50% | **100.00%** | 27 | 37 |
| GRPO v1 (Unfiltered, Aux-Heavy Reward) | Dev (N=200) | Greedy (Pass@1) | 66.50% | 88.00% | **100.00%** | 24 | 43 |
| GRPO v2 (Hard-Curriculum, Aux Reward) | Dev (N=200) | Greedy (Pass@1) | 66.50% | 86.00% | 56.00% | 28 | 39 |
| On-Policy DPO (203 Hard-Negative Pairs) | Dev (N=200) | Greedy (Pass@1) | 67.00% | 87.00% | **100.00%** | 26 | 40 |
| **On-Policy ORPO (203 Hard-Negative Pairs)** 🏆 | Dev (N=200) | **Greedy (Pass@1)** | **70.00% (+6.50%)** | 89.00% | **100.00%** | 22 | 38 |
| **Multi-Domain True-CoT SFT (`Gretel + Spider`, 10k)** 🏆 | Dev (N=200) | **Greedy (Pass@1)** | **70.50% (+7.00%)** | **91.50%** | **100.00%** | **15** (-44%) | 42 |
| DAPO (`Clip-Higher` + Strict Binary RLVR) | Dev (N=200) | Greedy (Pass@1) | 68.00% (+4.50%) | 86.50% | **100.00%** | 27 | 37 |
| **MiniMax CISPO (`Clipped IS-Weight` + Binary RLVR)** 🏆 | Dev (N=200) | **Greedy (Pass@1)** | **68.50% (+5.00%)** | 86.50% | **100.00%** | 27 | **36** |
| Qwen3 GSPO (`Sequence-Level IS` + Binary RLVR) | Dev (N=200) | Greedy (Pass@1) | 66.50% | 86.50% | 45.50% | 26 | 40 |
| GRPO v2 + Best-of-8 Voting + Self-Repair | Dev (N=200) | Test-Time Scaling | 73.50% (+10.00%) | 97.50% | 49.50% | 5 | 48 |
| SFT + Explicit FK + Best-of-8 + Self-Repair | Dev (N=200) | Test-Time Scaling | 74.50% (+11.00%) | 98.00% | 86.50% | 4 | 47 |
| **True-CoT SFT + Explicit FK + Best-of-4 + Repair** 🔥 | Dev (N=200) | **Test-Time Scaling** | **74.50% (½ compute)** | **100.00% (200/200!)** | **92.50%** | **0** 🔥 | 51 |
| **Best Model + Explicit FK + Best-of-4 + Repair** | **Full Spider Dev (N=1,033)** | **Test-Time Scaling** | **80.93% (836/1,033)** | **98.84%** | **94.87%** | **11 (1.06%)** | **185** |

### Out-of-Distribution (OOD) Cross-Benchmark Stress Test: BIRD-SQL Mini-Dev (N=200, Zero BIRD Training Data)

| Model (Evaluated Zero-Shot on BIRD Dirty Schemas) | Overall EX (%) | Exec (%) | `schema_halluc.` | `syntax_err` | Simple (66) | Moderate (96) | Challenging (38) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen3-4B-Instruct` Zero-Shot Baseline | **36.50%** | **74.50%** | **13** | 33 | 45.45% | **33.33%** | **28.95%** |
| Spider-Only On-Policy ORPO (Narrow SFT) | 27.00% (-9.50%) | 58.50% | 63 (+50) | 6 | 45.45% | 21.88% | 7.89% |
| Multi-Domain True-CoT SFT (`Gretel + Spider`) | 28.50% (+1.50%) | 59.00% | 58 (-5) | 5 | 45.45% | 25.00% | 7.89% |
| Multi-Domain True-CoT SFT + Best-of-4 + Repair | 32.50% (+5.50%) | 73.50% | 42 (-21) | **1** | **46.97%** 🏆 | 31.25% | 10.53% |

### Key Empirical Findings (Controlled Ablations on 4B Dense Model)
1. **True-CoT Multi-Domain Distillation (`70.50%` Pass@1, `100.00%` Executable with Best-of-4)**: Replacing 1-sentence rule templates with 6k multi-domain Gretel CoT + 4k Spider lifted Pass@1 SFT from `68.00% → 70.50%` (+2.50%, surpassing Spider-only ORPO), cut `schema_hallucination` by **44% (`27 → 15`)**, and achieved **100.00% SQL Executable Rate (0 syntax/schema errors out of 200)** under Best-of-4 + Self-Repair—matching old Best-of-8 accuracy at half the inference compute.
2. **Quantitative Proof of SFT Catastrophic Forgetting on OOD Dirty Schemas (BIRD Mini-Dev)**: Evaluating strictly OOD on BIRD (wide tables truncated at 4,500 chars, backticked column names with spaces, complex `evidence` formulas) showed narrow Spider-only fine-tuning dropped BIRD EX from `36.50% → 27.00%` (`schema_hallucination 13 → 63`, `Challenging 28.95% → 7.89%`). Multi-domain Gretel CoT + Best-of-4 Repair recovered Simple queries above baseline (`46.97% vs 45.45%`) and overall to `32.50%`, empirically proving why industrial wide-schema deployment requires dynamic **Schema Linking** + dirty-domain data mixing.
3. **Why On-Policy ORPO (`70.00%`) beat DPO (`67.00%`) & SFT (`68.00%`) on 203 hard-negative pairs**: Pure DPO suffers from likelihood displacement on small on-policy preference sets without an SFT anchor, whereas ORPO jointly optimizes SFT NLL + Odds-Ratio preference loss—cutting `schema_hallucination` (`27 → 22`) and lifting Pass@1 EX to **70.00%** & Executable Rate to **89.00%** with 100% format compliance.
4. **Why MiniMax CISPO (`68.50%`) & DAPO (`68.00%`) beat Vanilla GRPO (`66.50%`) & GSPO (`66.50%`)**: Replacing hand-weighted auxiliary rewards with our **Strict Binary RLVR gate** (`strict_format AND EX == 1`) eliminated both GRPO v1's proxy-reward gaming and GRPO v2's format collapse (`56% → 100%`). Clipping IS weights directly (CISPO) achieved the lowest logic errors (`wrong_result: 36`), while sequence-level IS (GSPO, built for large MoE routing stability) degraded format compliance (`45.5%`) on 4B dense models.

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
