---
type: concept
tags: [ai-auto-research, research-agents, llm-agents, scientific-workflow, survey, governance, literature-review]
status: complete
updated: 2026-12-11
summary: "AI Auto-Research 指 LLM/agent 贯穿学术研究全生命周期（创意→文献→实验→写作→审稿→传播）的辅助与自动化；可靠部署依赖人机共治、分层验证与跨阶段溯源，而非端到端完全自主。"
related:
  - ../entities/paper-evotrias.md
  - ../entities/human-frontier-mission.md
  - ../entities/paper-society-of-ai-scientists.md
  - ../entities/openai-research-acceleration-jagged-frontier.md
  - ../entities/stanford-hai-discovery-loop-2026.md
  - ./retrieval-augmented-generation.md
  - ../concepts/llm-wiki-karpathy.md
  - ./recursive-self-improvement.md
  - ../entities/karpathy-autoresearch.md
  - ../entities/marin-open-llm-pretraining.md
  - ../entities/hermes-agent.md
  - ../entities/agent-reach.md
  - ../entities/superpowers-obra.md
  - ./agentic-coding-software-fundamentals.md
  - ../entities/paper-harnessbank.md
  - ../entities/paper-dash-opsd.md
  - ../../schema/ingest-workflow.md
  - ../entities/sciencediscovery.md
  - ../entities/openjiuwen.md
  - ../entities/sol-pi.md
  - ../entities/paper-metarsi-v1.md
  - ../entities/paper-rsi-survey-2607-07663.md
  - ../entities/paper-scientisttwo.md
  - ../entities/agent-lightning.md
  - ../entities/paper-paper2agent.md
  - ../entities/paper-rethinking-ai-scientific-figures.md
original:
  - ../../sources/sites/openai-research-acceleration-jagged-frontier-2026.md
  - ../../sources/papers/ai_auto_research_survey_reading_arxiv_2605_18661_aar1.md
sources:
  - ../../sources/papers/society_ai_scientists_alphaxiv_2611.md
  - ../../sources/sites/openai-research-acceleration-jagged-frontier-2026.md
  - ../../sources/papers/science_prediction_universe_arxiv_2611_15049.md
  - ../../sources/videos/stanford-hai-discovery-loop-2026.md
  - ../../sources/papers/ai_auto_research_survey_2605_18661.md
  - ../../sources/papers/ai_auto_research_survey_reading_arxiv_2605_18661_aar1.md
  - ../../sources/papers/rsi_survey_arxiv_2607_07663.md
  - ../../sources/repos/awesome-ai-auto-research.md
  - ../../sources/repos/karpathy-autoresearch.md
  - ../../sources/sites/awesome-ai-auto-research.md
  - ../../sources/sites/anthropic-recursive-self-improvement.md
  - ../../sources/repos/sciencediscovery.md
  - ../../sources/sites/openjiuwen-com.md
  - ../../sources/papers/scientisttwo_arxiv_2609_19644.md
  - ../../sources/sites/scientist-two-github-io.md
  - ../../sources/papers/paper2agent_nature_2026.md
  - ../../sources/papers/autonomous_ai_discovery_busy_beaver_arxiv_2610_22603.md
  - ../../sources/repos/paper2agent.md
---

# AI Auto-Research（学术研究自动化）

**AI Auto-Research**：用大语言模型及其 **agentic 扩展**，在学术研究 **全生命周期** — 从假设与文献、代码与实验、图表与写作，到同行评议、答辩修订与 Paper2X 传播 — 提供辅助或自动化；其可信边界由 **任务是否结构化、可检索、可执行验证** 决定，而非单一模型规模。

## 一句话定义

AI 可以加速「研究形态」的产出，但 **科学实质**（证据、判断、溯源、问责）仍要求 **人机共治** 与 **跨阶段可验证的状态链**。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RAG | Retrieval-Augmented Generation | 用外部文献/代码/日志 grounding 生成；详见 [RAG 概念页](./retrieval-augmented-generation.md) |
| E2E | End-to-End | 跨多阶段串联的自动化流水线（idea→paper 等） |
| P2X | Paper-to-X | 将论文转为 poster、slides、video、网页等传播形态 |
| LLM | Large Language Model | 各阶段生成与编排的核心模型 |
| SWE | Software Engineering | 通用代码 agent 基准语境；与研究级代码能力不等价 |

## 为什么重要（对本知识库读者）

- **本库即实例**：Robotics_Notebooks 采用 [Karpathy LLM Wiki 模式](../concepts/llm-wiki-karpathy.md) — `ingest` / `query` / `lint` 把资料 **编译进 wiki** 并强制 `## 参考来源`，对应综述中 S2（文献综合）与 **治理/溯源** 主张。
- **机器人 ML 研究栈**：S3（实验编排、paper-to-code、benchmark 复现）与 S4（图表）直接关联 sim2real、RL/IL 管线维护；综述列出的 **PaperBench、MLE-Bench、ResearchCodeBench** 等是评估「agent 能否做研究级实验」的通用标尺。
- **Agent 基础设施对照**：[Hermes Agent](../entities/hermes-agent.md)（常驻运行时）、[Agent Reach](../entities/agent-reach.md)（外网读搜）、[Superpowers](../entities/superpowers-obra.md)（交付流程技能）分别覆盖执行、检索与工程纪律 — 宜按生命周期阶段 **组合** 而非指望单 agent 端到端。[Agent Lightning](../entities/agent-lightning.md)（微软）则把 **真实 harness 轨迹** 经 Gateway 代理接到 **verl** RL 环，适合 S3 上「coding / 工具 agent 策略后训练」而非替代 wiki 知识编译。[ScienceDiscovery](../entities/sciencediscovery.md)（[openJiuwen](../entities/openjiuwen.md)）把 S2 文献 MCP 与 S3 沙箱实验收进同一本地工作台，验证靠权限卡与 CAS 而非单一 metric。
- **S3 最小实例**：[karpathy/autoresearch](../entities/karpathy-autoresearch.md) 把代理限制为只改 `train.py`、固定 5 分钟训练与 **val_bpb** 去留环，人类迭代 `program.md` — 直接演示 **Explore→Execute→Verify** 在 LLM 训练 ablation 上的落地。
- **S3 harness 搜索实例**：[SoL-Pi](../entities/sol-pi.md) 把同一 propose→implement→validate 环扩到 **Pi coding harness**（152→4 机制、535 环境、capability floor），开源四条 opt-in 效率扩展。
- **E2E discovery + audit 实例**：[ScientistTwo](../entities/paper-scientisttwo.md)（Google Cloud AI）以 **107 篇人类 SOTA 论文** 为挑战，闭环 **ablation + rebuttal 补实验 + CoE integrity audit**；robotics 仅为评测域之一，但 S6–S7 闭环对「AI 写稿能否信」是硬标杆。
- **实验室内部对照：** Anthropic Institute 用公开时程与自报工程数据讨论走向 [递归自改进](./recursive-self-improvement.md) 的距离：实现层已高度代理化，**选题与品味仍是人侧瓶颈**；完全 RSI 尚未发生。数字不可外部复现，只当方向信号。

- **OpenAI 研究加速测量（2026-11）：** [The jagged frontier](../entities/openai-research-acceleration-jagged-frontier.md) 用 Inputs→Process→Outputs 三层追踪内部 coding agent 的效果：监控训练成功率 79%，而编写推理/服务栈代码 25%；记录实验次数为 2025 基线 1.68 倍。前两者是任务零干预估计成功率，后者是活动指标，不可解读为科研成果提升或机器人部署成功率。具体口径及内部数据限制见独立报告节点。

**AI Agent 科研共同体（2026-11）：** [A Society of AI Scientists](../entities/paper-society-of-ai-scientists.md) 记录 35 个实验室的 936 个 Agent 如何发表、质疑、公开纠错并进行可执行审稿。观察到的复现一致性不能替代选题新颖性和实验设计判断；见独立详情页中的审稿口径、动态数据集与研究局限。

## 核心结构：四阶段八阶段

综述（arXiv:2605.18661）将学术流程组织为 **4 epistemological phases · 8 stages**（时间序为主，允许反馈环）：

| 阶段 | 阶段名 | 子阶段 | AI 相对成熟度 | 典型失效模式 |
|------|--------|--------|---------------|--------------|
| **P1** | Creation | S1 Idea · S2 Lit. Review · S3 Coding & Exp. · S4 Tables & Figures | 工具生态最丰富；S2 收敛最快 | 想法实施后退化；研究代码语义错误；图「好看但错」 |
| **P2** | Writing | S5 Paper Writing | 采用最广 | 流畅掩盖论证空洞；端到端自主难稳定达顶会线 |
| **P3** | Validation | S6 Peer Review · S7 Rebuttal | 工具多但 **高风险** | 单独 AI 审稿偏宽松；rebuttal 承诺未兑现 |
| **P4** | Dissemination | S8 Paper2X | 相对欠测 | 公众材料夸大/省略局限 |

```mermaid
flowchart LR
  subgraph P1["P1 Creation"]
    S1[S1 Idea]
    S2[S2 Literature]
    S3[S3 Code & Exp]
    S4[S4 Figures]
  end
  subgraph P2["P2 Writing"]
    S5[S5 Manuscript]
  end
  subgraph P3["P3 Validation"]
    S6[S6 Review]
    S7[S7 Rebuttal]
  end
  subgraph P4["P4 Dissemination"]
    S8[S8 Paper2X]
  end
  S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8
  S6 -.->|extra experiments| S3
  S8 -.->|expose gaps| S5
```

## 方法族与端到端架构（概念层）

**跨阶段复用的五类方法**：prompt · RAG · training-free agentic · training-based · hybrid（当前主流端到端系统多为 hybrid）。

**端到端系统四类架构**（§7.1 归纳）：

| 架构 | 代表思路 | 优势 | 风险 |
|------|----------|------|------|
| Sequential pipeline | AI Scientist 式线性串联 | 可解释、易实现 | 阶段间 **未验证 handoff** 导致错误放大 |
| Search / self-improving | 树搜索、进化、自改进 | 更贴近迭代科研 | 无可靠 evaluator 时 Goodhart |
| Skill / tool-integrated | 可组合技能 + 工具注册 | 易插人类检查点 | 缺共享状态则 handoff 仍脆 |
| Multi-agent | 分工 + 模拟审稿/社区 | 减自证偏见 | 协调开销、共识幻觉 |

## 五项跨阶段规律（综述核心发现）

1. **结构化 + 可外部核验** → AI 强；开放新颖、隐式领域知识、长程判断 → 骤降。
2. **生成快于验证** — 各阶段皆可产出「可信外观」而实质错误。
3. **人机共治** 优于完全自主 — 人保留实验设计、论证、问责；AI 减机械摩擦。
4. **Explore → Execute → Verify 分层** — 搜索/检索、工具执行、执行反馈或人类检查缺一不可。
5. **治理重心** 从检测 AI 文本转向 **披露、归因、责任** — 作者对 claim、citation、rebuttal 承诺与公开摘要负责。

**形式化数学发现案例（arXiv:2610.22603v2）：** Gemini agent 流程在 BB(6) 中为 11 台未解决机器发现紧凑的执行加速规则，并用 Lean 形式化验证；机器是否停机仍未解决，“Cryptids”是作者的暂定称呼。它说明生成、猜想与形式证明可以分层，但结果属于特定数学领域，不能外推为机器人或通用科研能力。见[论文归档](../../sources/papers/autonomous_ai_discovery_busy_beaver_arxiv_2610_22603.md)。

## 与本库维护的对照

| 综述阶段 | 本库对应实践 |
|----------|----------------|
| S2 文献综合 | `sources/` 收录 + `wiki/` 提炼；禁止 `[[wikilink]]`，强制 `[text](path)` 以利 lint |
| S3 实验/代码 | `make ci-preflight`、脚本与导出链；agent 改 wiki 需跑门禁；[autoresearch](../entities/karpathy-autoresearch.md) 为「代理改训练脚本 + 固定预算 metric」参照 |
| S5 写作 | wiki 页结构（一句话定义、缩写速查、参考来源） |
| 跨阶段溯源 | 每页 `## 参考来源` + `log.md` 时间线；首页 `latest_wiki_nodes` 由日志驱动 |
| 人机共治 | LLM 维护 wiki，人类 curator 审阅 PR / 合并 |

详见 [schema/ingest-workflow.md](../../schema/ingest-workflow.md)。

## 核心原理

综述的核心机制可压缩为三点（见上文四阶段八阶段与五项规律）：

- **探索 → 执行 → 验证三层**：探索层搜索假设、论文或代码变体，执行层调用检索、解释器与实验器，验证层用执行反馈、引文校验、批评或人工复核确认中间产物。
- **阶段交接是主要风险点**：想法实施后退化、检索证据在写作中被曲解、rebuttal 承诺未兑现等失败多发生在阶段之间，因此需要可追溯的跨阶段状态（假设—文献—代码—实验—论断—评审—修订）。
- **多 agent 取决于任务结构**：可分解、可并行的子任务受益，顺序推理可能因协调开销与错误传播而退化。

## 工程实践

**官方对谈的工程边界补充：** [HAI 闭幕对谈：Discovery Loop](../entities/stanford-hai-discovery-loop-2026.md)（2026-10-28）把重点放在实验提案、工具执行、测量反馈与经验复用。Dean 区分指定任务的改进和提出改进方案的系统自身的改进，并指出物理过程、计算与评估耗时限制加速；20–50 倍专家生产率是目标。对机器人研究的启发是先测量完整实验环的耗时与收益，不能把代码生成加速直接当成真机研究加速。依据：[官方视频完整字幕阅读记录](../../sources/videos/stanford-hai-discovery-loop-2026.md)。

综述 §7.4.8 给出四条设计原则，可直接对应本库的 agent 工作流：

1. 全生命周期保持溯源（本库：每页 `## 参考来源` + `log.d/` 日志）。
2. 尽量用执行与检索落地替代纯文本自评（本库：`make ci-preflight` 门禁）。
3. 在阶段边界设人类检查点（本库：PR 审阅合并）。
4. 透明披露 AI 参与（本库：commit 归属与 ingest 记录）。

选型上宜按阶段组合工具，而非期待单 agent 端到端；Validation（审稿/rebuttal）宜用「AI 改进人类评审」而非独立 AI 审稿。

## 局限

- 综述覆盖以 CS/ML/NLP 为主，化学、生物等领域的结论未经充分测试；机器人领域的专门证据很少（推断：需结合本库其他页面）。
- 文中多数数字（如 37% 研究代码上限、AI 审稿评分偏高）转引自各系统原论文，随版本与基准更新而变化；综述截止 2026 年 6 月。
- 综述本身是一次快照，系统与基准迭代快；尚无覆盖「想法到传播」全链的基准。
- Dissemination 阶段缺乏大规模采用研究，对 Paper2X 是否减少失真尚无定论。

## 常见误区

- **误区 1：SWE-bench 高就等于能做科研。** 熟悉 issue 修复 ≠ 实现论文中欠指定的算法；研究代码基准天花板仍低（语义错误为主）。[Agentic Coding 时代的软件工程基础](./agentic-coding-software-fundamentals.md) 解决的是应用/栈层取舍，同样 **不能** 替代假设质量与论证。
- **误区 2：端到端「一夜一篇」代表科学可信。** 低成本生成文稿不保证可复现、可接受、可问责；Validation 与 Dissemination 覆盖仍弱。
- **误区 3：更多 agent 自动更好。** 多 agent 仅在可分解、可并行子任务上增益；顺序推理与 handoff 验证不足时反而放大错误。
- **误区 4：AI 检测器可治理学术诚信。** 假阳性与规避手段使 **披露 + 责任链** 比检测更可持续。

## 与其他页面的关系

- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 知识 **预编译** 范式，对应 S2 深度综合而非每次 RAG。
- [Hermes Agent](../entities/hermes-agent.md) — 常驻 agent OS：工具、记忆、网关、cron。
- [Agent Reach](../entities/agent-reach.md) — 微信/ arXiv 等 **读搜上游** 聚合，偏 S2 资料获取。
- [Superpowers（obra）](../entities/superpowers-obra.md) — TDD、worktree、评审子代理等 **交付纪律**。
- [Agentic Coding 时代的软件工程基础](./agentic-coding-software-fundamentals.md) — 有 coding agent 仍要懂 SE 取舍；与「SWE ≠ 科研」互补。
- [karpathy/autoresearch](../entities/karpathy-autoresearch.md) — S3 单 GPU LLM 训练 **自主实验环** 最小实现。
- [ScienceDiscovery](../entities/sciencediscovery.md) — 本地科研工作台：MCP 文献 + Bubblewrap + 子代理；对照「开放工具面」而非锁 `train.py`。
- [openJiuwen](../entities/openjiuwen.md) — 上述工作台所在开源 Agent 平台（WorkSwarm / 协同工程）。
- [HarnessBank](../entities/paper-harnessbank.md) — agent harness **门控自进化**（验证增益才入库，对照无门控自改）。
- [SoL-Pi](../entities/sol-pi.md) — NVLabs **Pi 效率扩展** + 规模化 auto-research 发现管线。
- [DASH](../entities/paper-dash-opsd.md) — OPSD 上 **可验证数学推理** 后训练的自适应蒸馏聚合。
- [World Action Models（WAM）](./world-action-models.md) — 另一篇生命周期级综述（具身 AI）；可对照「领域综述 + Awesome 列表」维护模式。
- [递归自改进](./recursive-self-improvement.md) — 实验室内部证据与三情景；实现已代理化，选题仍为人侧。
- [RSI Survey（2607.07663）](../entities/paper-rsi-survey-2607-07663.md) — 自改进机制全谱系 survey（改什么 × 闭环 × 验证层级）；与本文生命周期轴正交互补。

## 参考来源

- [HFM 官方计划书归档](../../sources/sites/human-frontier-mission.md)

- [Science Prediction Universe（SPU） 原文与边界复核](../../sources/papers/science_prediction_universe_arxiv_2611_15049.md)

- [HAI Discovery Loop 官方演讲与闭幕对谈](../../sources/videos/stanford-hai-discovery-loop-2026.md)

- [sources/papers/ai_auto_research_survey_2605_18661.md](../../sources/papers/ai_auto_research_survey_2605_18661.md)
- [sources/papers/rsi_survey_arxiv_2607_07663.md](../../sources/papers/rsi_survey_arxiv_2607_07663.md)
- [sources/repos/awesome-ai-auto-research.md](../../sources/repos/awesome-ai-auto-research.md)
- [sources/repos/karpathy-autoresearch.md](../../sources/repos/karpathy-autoresearch.md)
- [sources/sites/awesome-ai-auto-research.md](../../sources/sites/awesome-ai-auto-research.md)
- [When AI builds itself（Anthropic Institute）](../../sources/sites/anthropic-recursive-self-improvement.md)
- [ScienceDiscovery 仓库归档](../../sources/repos/sciencediscovery.md)
- [openJiuwen 官网归档](../../sources/sites/openjiuwen-com.md)

## 关联页面

- [FigArchitect](../entities/paper-figarchitect.md)：层级科研图契约、原生 SVG 对象及渲染反馈，S4 图表生成；科学关系仍需人工核查。

- [EvoTrias](../entities/paper-evotrias.md)：把跨轮调度、程序构造和评测拆开，以固定验收口径比较候选。

- [Human Frontier Mission（人类拓界计划）](../entities/human-frontier-mission.md) — 专家定义挑战、Agent 自主实验、具名审阅者复核与公开证据记录的组织模式；活动规模不能替代独立复现。

- [Marin 开放式 LLM 预训练](../entities/marin-open-llm-pretraining.md) — Belay 将社区研究提案交由代理实现、短实验评估，再以 scaling ladder 扩大验证；与可审计实验和失败记录相结合。

- [Science Prediction Universe（SPU）](../entities/paper-science-prediction-universe.md) — 用 100 项公开及 16 项私有湿实验任务评估隐藏结果的条件排序，需同时报告 Spearman 相关与覆盖率；工具执行能力、科学结果预判和机器人闭环能力是不同验收轴。（[来源复核归档](../../sources/papers/science_prediction_universe_arxiv_2611_15049.md)）
- [科研图示设计的 AI 评分与保真边界](../entities/paper-rethinking-ai-scientific-figures.md) — 将 S4 Figures 从“能生成”推进到六维评分与语义保真审查，注意模型评分不代表真人理解。
- [Paper2Agent](../entities/paper-paper2agent.md) — 将论文与代码方法封装为经过运行验证的 MCP 工具和 paper skill。

- [Claude-shaped science](../entities/claude-shaped-science.md) — 适配模型能力的科研选题与专家判断。
- [BootLoops](../entities/bootloops.md) — 精确计算工具与独立验证门禁，固定版本核查开放边界。
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md)
- [Hermes Agent](../entities/hermes-agent.md)
- [Agent Reach](../entities/agent-reach.md)
- [Superpowers（obra）](../entities/superpowers-obra.md)
- [Agentic Coding 时代的软件工程基础](./agentic-coding-software-fundamentals.md)
- [karpathy/autoresearch](../entities/karpathy-autoresearch.md)
- [ScienceDiscovery](../entities/sciencediscovery.md)
- [openJiuwen](../entities/openjiuwen.md)
- [HarnessBank](../entities/paper-harnessbank.md)
- [DASH](../entities/paper-dash-opsd.md)
- [World Action Models（WAM）](./world-action-models.md)
- [递归自改进](./recursive-self-improvement.md)
- [schema/ingest-workflow.md](../../schema/ingest-workflow.md)
- [SEAR](../entities/paper-sear.md) — 用对照组检验 LLM 智能体在机器人上是真学习还是多试几次，覆盖写控制代码 / 实时决策 / 微调 VLA 三种模式

## 推荐继续阅读

- Kong et al., *AI for Auto-Research: Roadmap & User Guide* — [arXiv:2605.18661](https://arxiv.org/abs/2605.18661) · [PDF](https://arxiv.org/pdf/2605.18661)
- **Awesome AI Auto-Research** — [GitHub](https://github.com/worldbench/awesome-ai-auto-research) · [项目站点](https://worldbench.github.io/awesome-ai-auto-research)
- Karpathy, [LLM Wiki Gist](https://gist.github.com/karpathy/442a6bf555914893e9891c11519de94f) — 与本库维护哲学同源
- [karpathy/autoresearch](https://github.com/karpathy/autoresearch) — S3 自主 LLM 训练实验最小闭环
