# 简历写法与大厂 LLM 实习面试应答指南

> 本指南全部基于你在本项目中的**真实实验数据、踩坑排查与定量消融结果**定制，所有数字均已实测验证，可直接用于投递大厂 LLM 算法 / 后训练 / 应用实习。

---

## 一、简历项目描述（中文 STAR 版，直接可复制）

**基于 Qwen3-4B 的 Text-to-SQL 前沿后训练横评（SFT/DPO/ORPO/GRPO/DAPO/CISPO/GSPO）与端侧部署**（个人独立项目｜GitHub: `github.com/itsrikimaru/qwen3-4b-text2sql-rl`）
- **评测沙箱与数据基建**：基于 Spider 基准构建只读 SQLite 沙箱（静态写拦截 + 内核 `mode=ro` + 超时中断 + Gold LRU 缓存）与错误归因管线，自动提取 DDL + 显式外键图谱（`PRAGMA foreign_key_list`）+ 样例行，并以执行验证（Rejection Sampling）清洗数据。
- **SFT 与前沿后训练/RLVR 全家桶系统性横评**：
  - **Stage-1 QLoRA SFT**：引入 **Response-Only Loss Masking**（屏蔽 ~85% DDL 梯度），将 Zero-Shot 基线 EX 从 **63.50%** 提至 **68.00%**，语法错 **22 → 0**，严格格式率 **0% → 100%**；通过错误归因定位跨库 `schema_hallucination` 偏移（2 → 27）。
  - **同策略难负例挖掘 + DPO / ORPO 对齐**：基于 SFT 沙箱采样挖掘 203 对优先包含字段幻觉的同策略偏好对；**On-Policy ORPO** 将单路 Pass@1 EX 提升至 **70.00%（+2.0% 超越 SFT，+6.5% 超越基线）**、可执行率升至 **89.00%**、字段幻觉降至 **22**（优于纯 DPO 的 67.00%，验证小样本场景下 ORPO 的 SFT NLL 锚定优势）。
  - **前沿在线 RLVR 对比（GRPO vs DAPO vs MiniMax CISPO vs Qwen3 GSPO）**：在 GRPO v1/v2 中定位 **Proxy-Reward Gaming** 与格式坍缩后，重构为 **Strict Binary RLVR** 门控奖励 + `lm_head` FP32 护栏；实测 **MiniMax CISPO（68.50% EX，逻辑错降至全场最低 36）** 与 **DAPO Clip-Higher（68.00% EX）** 均保持 **100% 格式合规** 并较原生 GRPO（66.50%）提升 **+1.5%~+2.0%**，同时验证了序列级 GSPO（66.50%）在 4B Dense 小模型上的适用边界。
- **Test-Time Scaling 与离线端侧部署**：结合 **显式外键图谱 + Execution-Guided Best-of-N 多数投票 + 1-Turn 报错自修复**，在 **全量 Spider Dev（1,033 题，20 个未见库）** 上取得 **80.93% EX（836/1,033，+17.43% vs 基线）**、**98.84% 可执行率**、**0 语法错**、字段幻觉压降至 **1.06%（11/1,033）**；L4 4-bit 实测峰值显存 **3.77 GB / 39.4 tok/s**，并导出 **2.3 GB GGUF (`Q4_K_M`)** 配合 Ollama 与全中文 Gradio 工作台完成离线部署。

---

## 二、English Resume Bullets (for English CVs / Research Internships)

**Qwen3-4B Text-to-SQL: Frontier Post-Training Benchmark (SFT/ORPO/DPO/DAPO/CISPO/GSPO) & Test-Time Scaling** (`github.com/itsrikimaru/qwen3-4b-text2sql-rl`)
- Engineered a read-only SQLite execution sandbox (DDL + `PRAGMA foreign_key_list` extractor, timeout guard, LRU-cached gold evaluation) and error taxonomy over Spider; trained **Qwen3-4B** via QLoRA SFT with **Response-Only Loss Masking**, lifting EX from **63.50% → 68.00%**, eliminating syntax errors (**22 → 0**), and diagnosing cross-DB **schema hallucination shift (2 → 27)**.
- Mined 203 on-policy SQLite-verified hard-negative preference pairs; **On-Policy ORPO** reached **70.00% Pass@1 EX** (**+2.0% over SFT, +6.5% over baseline**, **89.0% executable**, 100% format), outperforming pure DPO (**67.00%**) by preventing small-sample likelihood displacement.
- Benchmarked 2025–2026 online RLVR algorithms under a **Strict Binary RLVR** gate + FP32 `lm_head`: **MiniMax CISPO (68.50% EX, lowest `wrong_result=36`)** and **DAPO Clip-Higher (68.00%)** fixed vanilla GRPO's proxy-reward gaming & format collapse (**66.50% / 56% → 100% format**) and outperformed sequence-level **GSPO (66.50%)** on 4B dense models.
- Combined **Explicit FK Grounding + Execution-Guided Best-of-4 Majority Voting + 1-Turn Self-Repair**, achieving **80.93% EX (836/1,033)**, **98.84% executable rate**, **0 syntax errors**, and **1.06% schema hallucinations** on **Full Spider Dev**; profiled at **3.77 GB VRAM / 39.4 tok/s (L4)** and deployed a **2.3 GB GGUF (`Q4_K_M`)** offline SQL Studio via Ollama + Gradio.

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
- **答法**：在项目里我们对比了 4-bit（bitsandbytes）训练/推理与合并权重后的 **GGUF `Q4_K_M`** 部署：4B 模型量化到 `Q4_K_M` 后显存/内存仅约 **2.3 GB 磁盘 / ~2.8 GB 内存**（L4 4-bit 实测峰值显存 **3.77 GB**、吞吐 **39.4 tokens/s**），普通 MacBook 或端侧设备通过 Ollama 就能本地离线跑，而推理成本相比调用闭源大模型 API 降低了 10 倍以上，且数据不出本地、满足企业级数据库隐私合规要求。

### Q7：为什么同样用 203 对同策略难负例，ORPO（70.00%）明显赢过了 DPO（67.00%）和 SFT（68.00%）？
- **答法**：这是非常经典的小样本偏好对齐现象。纯 DPO 损失函数只最大化 `chosen` 与 `rejected` 之间的相对 log-ratio 差值，在只有 203 对小样本且没有 SFT 锚定时，容易发生 **Likelihood Displacement（正负样本绝对概率同步下跌）**，导致模型在未见库上反而略微退化（68.0% → 67.0%）。而 **ORPO** 将 **SFT 负对数似然（NLL）损失与 Odds-Ratio 偏好惩罚项联合优化（$\mathcal{L}_{\text{ORPO}} = \mathcal{L}_{\text{SFT}} + \lambda \mathcal{L}_{\text{OR}}$）**，既稳住了正确 SQL 轨迹的似然，又定向压低了字段幻觉负例的胜率——不仅无需 Reference Model 省显存，还一举把单路 Pass@1 EX 推上全场最高 **70.00%**、可执行率升至 **89.00%**、字段幻觉从 `27` 压到 `22`，同时保持 **100% 格式合规**。

### Q8：你横向复现了 GRPO、DAPO（Clip-Higher）、MiniMax CISPO 和 Qwen3 GSPO，在 4B 模型上实测差异是什么？
- **答法**：我们控制变量，全部从同一个 Stage-1 SFT 起点出发、统一换成防作弊的 **Strict Binary RLVR 奖励（格式严格 + EX 全对才给 1.0）** + MiniMax-M1 的 `lm_head` FP32 护栏，结果非常清晰：
  1. **奖励设计先治本**：换成极简二元门控后，DAPO 和 CISPO 的格式合规率全部恢复 **100%**（彻底修好了 GRPO v2 格式坍缩到 56% 的问题）；
  2. **MiniMax CISPO（68.50% EX，逻辑错 `wrong_result=36` 全场最低）**表现最好，较原生 GRPO（66.50%）高出 **+2.0%**。因为 CISPO 只裁剪重要性采样权重（IS-weight）而不是把整项策略梯度硬截断，保留了低概率正确 JOIN Token 的梯度流，小步数收敛效率最高；
  3. **DAPO Clip-Higher（68.00% EX）** 通过放宽上界截断（`epsilon_high=0.28`）消除了原生 GRPO 掉点，比原生 GRPO 稳健 +1.5%；
  4. **Qwen3 GSPO（66.50% EX，格式 45.5%）** 在 4B Dense 小模型短步数 RL 上出现格式退化——这印证了 GSPO 主要是为 **超大 MoE 架构（解决专家路由抖动导致的 Token 级方差爆炸）** 设计的，在小参数 Dense 模型上不如 Token 级权重裁剪（CISPO / DAPO）稳定。

