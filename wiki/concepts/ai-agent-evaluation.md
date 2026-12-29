---
type: concept
tags:
  - llm-agents
  - coding-agents
  - evaluation
  - software-engineering
  - anthropic
status: complete
updated: 2026-12-30
related:
  - ../entities/paper-osworld-v2.md
  - ../entities/anthropic-fde-agent-playbook.md
  - ../entities/paper-so-arena.md
  - ../entities/paper-science-prediction-universe.md
  - ../entities/anthropic-claude-api-skill.md
  - ../entities/rle-bench.md
  - ../entities/frontier-design-benchmark.md
  - ../entities/gestalt-stealth-design-model.md
  - ../entities/legoflow.md
  - ../methods/enpire.md
  - ../methods/aspire.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../concepts/agentic-coding-software-fundamentals.md
  - ../entities/agentic-design-patterns.md
  - ../entities/aliyun-ai-agent-handbook.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../queries/real-robot-policy-autoresearch-harness.md
original:
  - ../../sources/blogs/anthropic_demystifying_evals_reading_ev3a.md
sources:
  - ../../sources/papers/kernel_generation_benchmarks_2025_2026.md
  - ../../sources/blogs/anthropic_demystifying_evals_ai_agents_2026-01-09.md
  - ../../sources/blogs/claude_dev_automating_eval_hillclimbing_2026-09-28.md
  - ../../sources/sites/artificial-analysis.md
summary: "AI agent 评测把「输入→多轮工具与环境→终态 outcome」变成可重复试验：组合 code/model/human grader，区分能力 eval 与回归 eval，并警惕 harness 泄漏、grader 错误与 hillclimb 过拟合。"
---

# AI Agent 评测

**AI agent evaluation** 指对 **agent harness（脚手架）+ 模型** 在固定 task 集上的自动化测量：不仅看最终自然语言，还看 **环境终态、工具轨迹与 transcript 约束**，并在开发期提供 **回归基线** 与 **能力 headroom**。

## 一句话定义

Agent 因 **多轮、改状态、路径多样** 而比单轮 LLM 更难评；可靠 eval 需要 **清晰 task、隔离 harness、正确 grader**，并把 **能力爬坡** 与 **回归保护** 分开维护。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| LLM | Large Language Model | 常作 grader 或对话用户模拟器 |
| CI/CD | Continuous Integration / Continuous Delivery | eval 常作为合并前门禁之一 |
| SDK | Software Development Kit | 如 Anthropic Agent SDK 构建 long-running harness |
| GUI | Graphical User Interface | computer-use agent 的评测环境 |
| SME | Subject Matter Expert | 人工 grader 金标准来源 |

## 为什么重要

- **规模化后「凭感觉」失效：** 用户报「变差」时，无 eval 无法区分回归与噪声；有 eval 则 **改一次、测数百 scenario**（Anthropic 内部 Claude Code 从 concision/file-edits 扩展到 over-engineering 等维度）。
- **新模型 adoption：** 有 eval 的团队可在 **数天** 内完成 prompt/harness 调优；无 eval 则 **数周** 手工试探。
- **与本库机器人线：** 仿真侧见 [仿真评测基础设施](./simulation-evaluation-infrastructure.md) 与 [hub-embodied-eval-benchmark](../overview/hub-embodied-eval-benchmark.md)；**coding agent** 测 **改训练代码/交付 artifact** 见 [RLE-Bench](../entities/rle-bench.md)；**真机 autoresearch** 的 verify 接口见 [ENPIRE](../methods/enpire.md) 与 [query](../queries/real-robot-policy-autoresearch-harness.md)——**同一「闭环判分」逻辑，不同 outcome 定义**。
- **Hillclimb 风险：** 在 eval 上改 prompt/skills/harness 易 **过拟合**；需 train/test 拆分、禁粘贴失败 transcript 进 prompt、答案不可被模型直接读取（[claude-api build-eval/hillclimb](../entities/anthropic-claude-api-skill.md) 工作流）。

- **从评测数据到训练闭环：** [LegoFlow](../entities/legoflow.md) 将 GitHub PR 筛成可执行 SWE task，生成 coding-agent 轨迹、训练模型，再把 benchmark 结果回流到下一轮采集策略；它建设的是数据工程管线，与 RLE-Bench 的机器人学习工程资格评测目标不同。

- **设计交付专家偏好测评：** [Frontier Design Benchmark](../entities/frontier-design-benchmark.md) 以真实客户任务与专业设计师两两盲评建立 Elo 排名；[Gestalt (stealth)](../entities/gestalt-stealth-design-model.md) 是匿名参评模型。该榜不是机器人动作成功率基准。

- **真实科学实验结果预测：** [SPU：Science Prediction Universe](../entities/paper-science-prediction-universe.md) 将 outcome 定义为隐藏的湿实验测量排序，隔离 grader 和科学判断同时受检；不是机器人控制或 Sim2Real 基准。

- [OSWorld 2.0 / 2.1](../entities/paper-osworld-v2.md) — 108 项长时程桌面工作流以完整终态、细分得分及独立安全检查评判，按 release、任务子集与预算区分榜单；可借鉴于机器人研发 Agent，但不等同实体机器人控制评测。

## 核心结构

### 术语（Anthropic 工程定义）

| 术语 | 含义 |
|------|------|
| Task | 单次测试用例 + 成功判据 |
| Trial | 对 task 的一次运行（需多次估计方差） |
| Grader | 对 transcript 或 **outcome** 的打分逻辑 |
| Transcript | 全轨迹（含 tool calls、推理块、API 往返） |
| Outcome | 环境终态（如 DB 记录、文件、仿真状态） |
| Eval harness | 并发跑 trial、录 transcript、聚合 |
| Agent harness | 生产/agent 开发用的编排（Claude Code、自定义 loop） |
| Suite | 测一类能力的 task 集合 |

### 三类 Grader

| 类型 | 适用 | 注意 |
|------|------|------|
| Code-based | 单测、静态分析、工具/状态检查 | 快但忌死板工具顺序 |
| Model-based | 开放输出、语气/质量 rubric | 需与人标定；结构化 claim 优于 1–5 分 |
| Human | 校准 judge、主观任务 | 贵；适合 spot-check |

**原则：** 优先评 **产出与 outcome**，而非唯一工具链；多组件 task 应 **部分得分**。

### 能力 eval vs 回归 eval

| 类型 | 通过率目标 | 用途 |
|------|------------|------|
| Capability | 低（有 headroom） | 爬坡、研究-产品对齐 |
| Regression | 近 100% | 防改坏；高通过率 capability 可「毕业」为回归套件 |

### 按 agent 类型的 proven 模式

| Agent 类型 | 典型 grader | 代表 benchmark / 备注 |
|------------|-------------|------------------------|
| Coding | 单测 + 可选 LLM 代码 rubric | SWE-bench Verified、Terminal-Bench |
| Conversational | 状态检查 + 轮数 + LLM rubric；常需 **用户模拟** | τ-Bench、τ2-Bench |
| Research | Groundedness、coverage、来源质量 | BrowseComp 类；开放合成需专家校准 |
| Computer use | 终态 URL/文件/OS artifact | WebArena、OSWorld；DOM vs 截图 tradeoff |
| 结构化决策 | 候选标签 / 动作的概率与终态任务分数 | [Intern-Decision](../entities/paper-intern-decision.md) 通过决策 token 输出有限候选概率；[Karpo Decision](../entities/karpo-decision.md) 使用独立 readout 提供同类多问题概率接口；二者都不是完整 agent harness |

### 非确定性指标

- **pass@k：** k 次中至少 1 次成功（coding 常关注 pass@1）。  
- **采样策略与多样性：** [Reasoning with Sampling](../entities/paper-reasoning-with-sampling.md) 提供无需 RL 更新的幂分布采样对照，评估时应同时核对 pass@1、pass@k 和额外推理 token 成本。
- **pass^k：** k 次全部成功（用户-facing 一致性）。  
- 二者随 k 增大 **发散**——选型取决于产品要「一次做对」还是「每次都稳」。

#### System One 的能力—可靠性双轴评测

- [SO-Arena](../entities/paper-so-arena.md) 将 2,919 个多域决策任务的能力榜 C 与 939 道题的选项重排稳定性 S、597 道客观题的正确答案缺失检测 N 分开测试，并综合为 R；这些指标是结构化决策的抗扰动诊断，**不能替代** agent 的环境终态验收、pass^k 或机器人安全验证。

## 好 eval 设计（claude.dev + 工程文对齐）

1. Task 分布像 **生产**（含「不应触发」负例）。  
2. 强模型 + 高 effort 应更好（否则查 task/grader）。  
3. 前沿配置 **显著低于 100%** 且非永远失败的坏题。  
4. **低 run 方差**（环境隔离、无 git/缓存泄漏、grader 双跑一致）。  
5. 避免 **对抗采样** 只挑当前模型 valleys。  
6. Hillclimb 时 **train/test**；test 平则怀疑过拟合。

### 从 0 到 1 路线图（摘要）

```mermaid
flowchart TD
  S0[20–50 条真实失败] --> S1[手工发布检查 + 工单]
  S1 --> S2[无歧义 task + reference solution]
  S2 --> S3[平衡正负行为]
  S3 --> S4[隔离 harness 环境]
  S4 --> S5[Grader 设计 + 防 hack]
  S5 --> S6[读 transcript 校准]
  S6 --> S7[监控饱和]
  S7 --> S8[专人维护 + 产品贡献 task]
```

### 与其他信号（瑞士奶酪）

| 方法 | 强项 | 弱项 |
|------|------|------|
| 自动化 eval | 快、可 CI、可回归 | 前期建设成本、需防 drift |
| 生产监控 | 真实分布 |  reactive |
| A/B | 真实用户结果 | 慢、需流量 |
| 用户反馈 | 意外失败 | 稀疏、偏严重 |
| 人工读 transcript | 直觉与校准 | 难扩展 |

## 常见误区

- **0% pass@100 = 模型不行：** 更常是 **题面/grader/harness 约束** 错误（CORE-Bench、METR 时间地平线等公开案例）。  
- **只测工具调用顺序：** 惩罚模型合理解法；应评 outcome。  
- **Eval 100% 仍够用：** 饱和后失去改进信号；需更难 task 或新维度（Qodo 对 Opus 4.5 的 agentic eval 即例）。  
- **Hillclimb 在 eval 上加 OCR 等：**  benchmark 涨、生产不变——harness 过拟合。

## 与其他页面的关系

- [anthropic-claude-api-skill](../entities/anthropic-claude-api-skill.md) — `build-eval` / `hillclimb` 工具化  
- [Artificial Analysis](../entities/artificial-analysis.md) — 通用模型与推理服务商的能力、价格和速度对比，可用于候选模型初筛；不替代 agent harness 的任务级评测。  
- [RLE-Bench](../entities/rle-bench.md) — 机器人学习向 coding agent eval  
- [PPTBench](../entities/paper-pptbench.md) — 科学流程图→可编辑 PPTX 的视觉 coding 重建榜（arXiv:2609.29718）  
- [Agentic Coding 软件工程基础](./agentic-coding-software-fundamentals.md) — eval 不替代 SE 取舍  
- [Agentic Design Patterns](../entities/agentic-design-patterns.md) — 书中评测与监控模式需落实到 task、grader 和真实 outcome

## 推荐继续阅读

- [Demystifying evals for AI agents（Anthropic Engineering）](https://www.anthropic.com/engineering/demystifying-evals-for-ai-agents)  
- [Automating eval design and hillclimbing（claude.dev）](https://claude.dev/blog/automating-eval-design-and-hillclimbing/)  
- 框架附录：Harbor、Braintrust、LangSmith、Langfuse、Phoenix  

## 算子生成评测：基线与硬件界限

四种 benchmark 的目标不同，得分不宜直接横向比较：

| Benchmark | 任务与平台 | 核心判据 |
|------|------|------|
| KernelBench | 250 个 PyTorch 工作负载，GPU | 正确且超过软件基线加速阈值的比例 fast_p |
| MultiKernelBench | 285 任务、14 类，GPU / NPU / TPU | 跨平台与类别评估，关注平台泛化 |
| SOL-ExecBench | 235 个 CUDA 问题，Blackwell | 相对发布基线与分析得到的硬件 SOL 界限计算得分 |
| CANN Bench | 53 算子、1060 用例，昇腾 NPU | 编译、正确性、性能三维评分；性能参考软件基线与硬件锚定界限 |

工程上先固定硬件、精度、输入形状与计时方式，再同时检查编译、数值正确性与延迟；软件基线加速并不自动说明已接近硬件极限。SOL / HAP 是论文中的分析界限，实际表现仍受实现和测量条件影响。这些评测可借鉴于机器人推理或仿真算子，但论文摘要未直接验证机器人系统端到端收益。

## 核心原理

Agent 评测的底层逻辑（出自 Anthropic 工程博文通读）：被评对象是 **harness + 模型** 的组合；判分对象优先是 **outcome**（环境终态，例如数据库里是否真有预订记录），而非 agent 自述；因输出非确定，需多 trial 并用 pass@k / pass^k 刻画「至少一次」与「每次都行」。详细术语、grader 与路线图见上文「核心结构」。

## 工程实践

- 起步 **20–50 条真实失败** 即可，来源于手工发布检查与 bug / support 队列；每题配 **reference solution** 以证明可解、grader 配置正确。
- 每个 trial 从 **干净隔离环境** 起跑，避免共享状态（原文观察到 Claude 读取前序 trial 的 git 历史而占便宜）。
- Grader 优先确定性，必要时 LLM judge（给「Unknown」出口、逐维度独立评、与人标定），人工仅作校准；多组件任务给部分得分。
- 定期 **读 transcript** 核对失败是否公平；监控饱和；专职团队维护基础设施，产品与领域人员贡献 task。

## 局限

- 原文自述该领域仍在快速演进，长任务、多 agent 协作与主观任务需要新方法。
- 自动化 eval 前期投入大、需随产品与模型维护以防 drift，且与真实使用不符时会造成虚假信心；须与生产监控、A/B、用户反馈、人工审阅组合使用。
- 公开 benchmark 自身可能有坏题或 grader 偏差（CORE-Bench 修正后分数大幅变化），分数不应不读 transcript 就采信。
- 本页的机器人迁移（仿真、真机 autoresearch）为本库推断，原文并未讨论机器人场景。

## 关联页面

- [SimMarketBench](../entities/simmarketbench.md) — 共享种子、冻结策略、延迟反馈和终期清算；区分软件市场仿真与物理评测。

- [Anthropic FDE 智能体交付手册](../entities/anthropic-fde-agent-playbook.md) — 把评测接到生产影子运行和上线签署，区分测试集通过与业务批准。

- [TCSExam](../entities/paper-tcsexam.md) — 理论计算机科学研究任务的可核验 agent 评测：Lean 证明、Solver 隐藏测试、构造与开放猜想；与具身基准的任务、分数不能混用。

- [阿里云 AI Agent Handbook](../entities/aliyun-ai-agent-handbook.md) — 将 Trace、黄金数据集、回归评估置于 Harness、运行与治理的企业级工程生命周期中；本书是方法论白皮书，不是评测基准。

- [DeliverBench](../entities/paper-deliverbench.md) — 评测连续多阶段专业项目交付与独立终态交付验收。
- [SelfImprove-Bench](../entities/paper-selfimprove-bench.md) — 将自我改进后的收益按 G0–G4 泛化阶梯拆开测试。
- [AmbiHTMLBench](../entities/paper-ambihtmlbench.md) — 对截图到 HTML 的客观结构和主观偏好进行双轨评测。


- [Agent S3 / Behavior Judge](../entities/paper-agent-s3.md) — OSWorld 多轨迹择优和单轨成功率须区分；评测需保持环境隔离，防止共享外部副作用。

见下文「与其他页面的关系」：[仿真评测基础设施](./simulation-evaluation-infrastructure.md)、[RLE-Bench](../entities/rle-bench.md)、[ENPIRE](../methods/enpire.md)、[anthropic-claude-api-skill](../entities/anthropic-claude-api-skill.md)。

## 参考来源

- [SPU 论文与开放状态核读](../../sources/papers/science_prediction_universe_arxiv_2611_15049.md)

- [算子生成 benchmark 论文归档](../../sources/papers/kernel_generation_benchmarks_2025_2026.md)

- [Frontier Design Benchmark 官方一手研究核读](../../sources/sites/contra-frontier-design-benchmark.md)
- [Artificial Analysis 平台归档](../../sources/sites/artificial-analysis.md)
- [Demystifying evals 通读归档](../../sources/blogs/anthropic_demystifying_evals_reading_ev3a.md)
- [Demystifying evals 归档](../../sources/blogs/anthropic_demystifying_evals_ai_agents_2026-01-09.md)
- [Eval 自动化与 hillclimb 归档](../../sources/blogs/claude_dev_automating_eval_hillclimbing_2026-09-28.md)
