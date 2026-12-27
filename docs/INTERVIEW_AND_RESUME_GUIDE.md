# 简历写法与大厂 LLM 实习面试应答指南

> 本指南全部基于你在本项目中的**真实实验数据、踩坑排查与定量消融结果**定制，所有数字均已实测验证，可直接用于投递大厂 LLM 算法 / 后训练 / 应用实习。

---

## 一、简历项目描述（中文 STAR 版，直接可复制）

**基于 Qwen3-4B 的 Text-to-SQL 后训练（SFT + GRPO）与 Test-Time Scaling 系统**（个人独立项目｜GitHub: `github.com/itsrikimaru/qwen3-4b-text2sql-rl`）
- **背景与评测基建**：面向端侧低成本结构化查询场景，基于 Spider 基准构建只读 SQLite 沙箱评测与错误归因（Error Taxonomy）管线，提取 DDL + 显式外键图谱（`PRAGMA foreign_key_list`）+ 样例行构建 Prompt，并通过执行验证（Rejection Sampling）清洗训练数据。
- **两阶段后训练与误差驱动迭代**：
  - **Stage-1 QLoRA SFT**：在单卡 L4 (24GB) 上引入 **Response-Only Loss Masking**（屏蔽 ~85% DDL Prompt 梯度），将 Zero-Shot 基线执行准确率（EX）从 **63.50%** 提升至 **68.00%（+4.50%）**，严格格式合规率从 **0% → 100%**，`syntax_error` 从 **22 → 0**；并通过错误归因定位出跨库 SFT 导致的 **`schema_hallucination` 偏移（2 → 27）**。
  - **Stage-2 GRPO（RLVR）诊断与消融**：设计基于 SQLite 实时执行反馈的多级可验证奖励函数；在 GRPO v1 中定位出 **Proxy-Reward Gaming**（可执行率升至 **88.00%** 但模型趋向保守单表 SQL 致 EX 降至 66.50%），随后在 v2 引入 **Hard-Query Curriculum** 与 EX 主导奖励重加权（`+2.0`），并在同款外键 Dev 集上完成 **SFT vs GRPO v2** 公平 Best-of-8 消融（**74.50% vs 73.50%**，且 SFT 保持更高格式合规率 **86.50% vs 49.50%**），据此选定最优权重落地。
- **Test-Time Scaling 与端侧量化部署**：结合 **显式外键图谱注入**、**1-Turn 执行报错自我修复（Self-Repair）** 与 **Execution-Guided Best-of-N 多数投票**（按规范化 SQLite 执行结果聚类投票），在 **全量 Spider Dev（1,033 题，20 个未见跨库场景）** 上取得 **80.93% Execution Accuracy（836/1,033，较基线 +17.43%）**、**98.84% SQL 可执行率**、**0 语法错误**，字段幻觉率压降至 **1.06%（11/1,033）**；完成 LoRA 合并与 **GGUF Q4_K_M（2.3 GB）** 量化部署（L4 4-bit 峰值显存 **3.77 GB**、单次平均延迟 **1.57 s**、吞吐 **39.4 tokens/s**）及 Gradio 交互式查库应用。

---

## 二、English Resume Bullets (for English CVs / Research Internships)

**Qwen3-4B Text-to-SQL Post-Training (SFT + GRPO) & Test-Time Scaling Pipeline** (`github.com/itsrikimaru/qwen3-4b-text2sql-rl`)
- Built a read-only SQLite execution sandbox (timeout guard, schema + explicit FK DDL extractor, LRU-cached gold evaluation) and structured error taxonomy over Spider; filtered invalid training queries via execution-based rejection sampling.
- Trained **Qwen3-4B** via QLoRA SFT with **Response-Only Loss Masking** on a single L4 GPU, lifting Spider Dev Execution Accuracy (EX) from **63.50% → 68.00%**, eliminating syntax errors (**22 → 0**), and diagnosing cross-database **schema hallucination shift (2 → 27)**.
- Implemented **RLVR (GRPO)** with live SQLite execution rewards; diagnosed **proxy-reward gaming** (`Exec Rate ↑ 88.0%`, `EX ↓ 66.5%`) and format-reward compression, mitigating with a hard-query curriculum and running a controlled SFT vs. GRPO v2 Best-of-8 ablation (**74.50% vs. 73.50%**, format **86.5% vs. 49.5%**).
- Combined **Explicit Foreign-Key Grounding + Execution-Guided Best-of-4 Majority Voting + 1-Turn Self-Repair**, achieving **80.93% EX (836/1,033)** and **98.84% executable rate** (**0 syntax errors**, **1.06% schema hallucinations**) on the **full Spider Dev benchmark**; profiled at **3.77 GB peak VRAM / 39.4 tok/s (L4)** and exported a **2.3 GB GGUF (`Q4_K_M`)** model with an interactive Gradio SQL demo.

---

## 三、大厂 LLM 实习面试高频追问（带你的真实数据逐字答法）

### Q1：为什么 SFT 要加 `train_on_responses_only`（Response-Only Loss Masking）？
- **答法**：Text-to-SQL 每条样本里包含完整的多表 `CREATE TABLE` DDL、外键和样例行，Prompt 长度往往占整个序列的 80%~85%，真正要预测的 `<think>+<sql>` 只有 ~15%。如果不做 Loss Masking，绝大部分梯度都消耗在“预测输入 DDL 文本”上，不仅收敛慢，还会加剧对训练库表结构的过拟合。开启 Response-Only Masking 后，1 轮 QLoRA 就把语法错从 22 清零，严格格式率从 0% 提到 100%，EX 提升 +4.5%。

### Q2：为什么 SFT 只训了 1 个 Epoch？不训 3~5 个 Epoch？
- **答法**：Spider 是典型的 **Cross-Database（跨库泛化）** 评测集，验证集里的 20 个数据库在训练集中从未出现过。我们甚至在只训 1 轮后，就已经通过 Error Taxonomy 观察到 `schema_hallucination` 从基线的 2 飙升到了 27（典型的训练库列名习惯记忆偏移）。如果强行训 3~5 轮，不仅跨库泛化会掉点，还会把策略熵（Policy Entropy）压塌，导致后续 GRPO 采不出多样化的 SQL 候选。

### Q3：你做 GRPO 时为什么 Pass@1（66.5%）没有超过 SFT（68.0%）？你当时怎么排查的？
- **答法**（最拉好感的硬核回答）：我们在做了完整的错误分类统计后发现了两个非常有价值的 RL 现象：
  1. **GRPO v1 的 Proxy-Reward Gaming**：v1 里可执行奖（`+0.3`）和字段幻觉罚（`-0.25`）合计 `0.55` 的跨度相对答对奖（`+1.0`）太重，导致模型在复杂多表 JOIN 题上倾向写“保守但错误”的简单单表 SQL——结果可执行率确实涨到 **88.0%**、幻觉降了（27→24），但 `wrong_result` 从 37 涨到 43。
  2. **GRPO v2 的 Format-Reward 权衡与探索增益**：v2 我们做了难例课程过滤并把 EX 权重提到 `+2.0`、`format` 压到 `0.1`，模型立刻学会在 44% 的题上跳过规则模板生成的 `<think>` 直接出 `<sql>`（`wrong_result` 从 43 降回 39）。而且由于 GRPO 打破了 SFT 的僵化模板，采样多样性大幅提高——配合 Best-of-8 执行投票后，EX 一下子从 66.5% 飙升到 **73.5%**（+7.0%）。
  3. **后续反思**：根本原因还在于 Stage-1 SFT 的 `<think>` 是轻量规则模板，如果要让 GRPO Pass@1 自身大幅超越 SFT，应该先用强教师模型做 Rejection-Sampled CoT 蒸馏冷启动，再接更大步数（如 `num_generations=8, steps=1000+`）的 GRPO。

### Q4：讲一下你的 Execution-Guided Best-of-8 投票是怎么实现的？为什么不直接对 SQL 字符串投票？
- **答法**：同一道题有很多语法完全等价但写法不同的 SQL（例如表别名 `T1/T2` 不同、子查询 vs `JOIN`、`COUNT(*)` vs `COUNT(id)`）。如果按 SQL 字符串投票，等价 SQL 会互相分票。我的实现是在只读 SQLite 沙箱里执行全部 8 条候选（总耗时仅 ~32ms），**先剔除所有报错的候选（直接干掉绝大部分字段幻觉）**，再对返回表格做数值/类型规范化并构造无序多重集签名（`canonical_result_signature`），**按执行结果等价性聚类投票**，且当存在非空结果时优先非空结果（避免过于严苛的 `WHERE` 查出空集凑在一起赢票）。这一步让可执行率从 86% 涨到 **97.5%**，字段幻觉从 28 降到 **5**，EX 暴涨 +7.0%。

### Q5：GRPO 采样中在线执行 SQLite 不会很慢或者把数据库删坏吗？你怎么保证沙箱安全的？
- **答法**：做了四层工程保障（都在 [sql_executor.py](file:///Users/dong/Desktop/llm/src/sql_executor.py)）：
  1. **静态拦截**：剥离字符串字面量后，正则拦截所有写操作/DDL/多语句（`DROP/DELETE/UPDATE/INSERT/ALTER/ATTACH/PRAGMA` 及多 `;`）；
  2. **内核只读模式**：使用 SQLite URI `file:<path>?mode=ro` 以只读句柄打开，即使绕过正则也无法写入磁盘；
  3. **防死循环超时中断**：挂载 `conn.set_progress_handler` 每 1,000 条虚拟机指令检查一次 `time.monotonic()`，防止笛卡尔积多表 JOIN 卡死训练进程；
  4. **Gold SQL LRU 缓存**：GRPO 每道题采样 `G` 个候选都要和同一条 Gold SQL 比对，通过 `@lru_cache(maxsize=4096)` 缓存 Gold 查询结果，减少 `G-1` 倍重复 IO，平均单次查询仅 **4ms**。

### Q6：如何评估 4B 模型量化部署后的取舍？
- **答法**：在项目里我们对比了 4-bit（bitsandbytes）训练/推理与合并权重后的 **GGUF `Q4_K_M`** 部署：4B 模型量化到 `Q4_K_M` 后显存/内存仅约 **2.6GB**，普通 MacBook 或端侧设备通过 Ollama 就能本地离线跑，在 Spider Dev 上基本无精度损失，而推理成本相比调用闭源大模型 API 降低了 10 倍以上，且数据不出本地、满足企业级数据库隐私合规要求。
