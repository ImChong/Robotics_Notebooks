---
type: concept
tags:
  - software-engineering
  - coding-agents
  - llm-agents
  - ai-engineering
  - vibe-coding
  - production
status: complete
updated: 2026-12-24
summary: "Agentic coding 改变的是写代码的方式，不是软件工程基础是否还值钱：人要用取舍语言转向 agent，而不是把 vibe coding 当成能力本身；当代码吞吐扩张后，源码控制、检出、CI 与评审也会成为基础设施瓶颈。"
related:
  - ./software-singularity.md
  - ./agentic-software-factory-harness.md
  - ./coding-agent-orchestration-and-cognitive-oversight.md
  - ../entities/mattpocock-skills.md
  - ../entities/archify.md
  - ../entities/superpowers-obra.md
  - ../entities/open-code-review.md
  - ../comparisons/coding-agent-verification-vs-code-review.md
  - ../entities/birdview.md
  - ../entities/agent-skills-addyosmani.md
  - ../queries/real-robot-policy-autoresearch-harness.md
  - ./ai-auto-research.md
  - ./data-flywheel.md
  - ../methods/enpire.md
  - ../concepts/llm-wiki-karpathy.md
  - ../entities/huawei-harmonyos-developer-doc-center.md
  - ../entities/learnprompt.md
  - ../entities/easy-vibe.md
  - ../entities/paper-recursive-game-creator.md
  - ../entities/course-spec-driven-development-coding-agents.md
  - ../concepts/ai-agent-evaluation.md
  - ../entities/anthropic-claude-api-skill.md
  - ../entities/nvidia-openshell.md
  - ../entities/nvidia-open-agent-safety-platform.md
  - ../entities/codegraph.md
  - ../entities/paper-agent-friendly-by-design.md
  - ../entities/agentic-design-patterns.md
  - ../entities/tidy-design.md
  - ../entities/openrewrite.md
original:
  - ../../sources/blogs/anthropic_context_engineering_reading_agcsf1.md
sources:
  - ../../sources/blogs/addyosmani_coding_agents_manager_2026-01-08.md
  - ../../sources/blogs/addyosmani_cognitive_surrender_2026-05-05.md
  - ../../sources/sites/anthropic_claude_code_best_practices_2026.md
  - ../../sources/repos/humanfia-humanize.md
  - ../../sources/blogs/anthropic_finding_your_unknowns_2026-07-06.md
  - ../../sources/blogs/anthropic_context_engineering_2026-07-24.md
  - ../../sources/blogs/felix_rieseberg_how_to_be_more_ambitious_2026-10-13.md
  - ../../sources/blogs/runway_building_a_software_factory_2026-11-20.md
  - ../../sources/blogs/openai_harness_engineering_2026-02-11.md
  - ../../sources/blogs/andrew_ng_ai_engineering_skills_se_fundamentals.md
  - ../../sources/blogs/anthropic_redesigning_source_control_2026-10-13.md
  - ../../sources/blogs/boris_cherny_software_singularity_2026-12-21.md
  - ../../sources/blogs/anthropic_claude_code_review_2026-10-15.md
  - ../../sources/blogs/openai_gpt6_software_maintenance_2026-10-14.md
  - ../../sources/papers/agent_friendly_by_design_moonbit_rust_2026.md
---

# Agentic Coding 时代的软件工程基础

**AI Engineering Skills Map: Software Engineering Fundamentals**

## 一句话定义

即便 coding agent 写完全部代码，软件工程基础仍是 **转向（steer）取舍** 的前提：不会用延迟 / 可用 / 一致 / 可靠 / 可维护 / 简洁 / 成本这些语言给上下文，agent 就会替你做坏选择。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| SE | Software Engineering | 本页五项基础技能的总称；不是「会写语法」 |
| SDLC | Software Development Lifecycle | 构建/测试之外还含部署环境、发布策略、CI/CD、IaaS |
| CI/CD | Continuous Integration / Continuous Delivery | 生产运维技能里的部署自动化 |
| IaaS | Infrastructure as a Service | 把运行环境当可配置基础设施，而不是本机脚本 |
| API | Application Programming Interface | 全栈技能中的接口选择与设计，决定前后端边界 |

## 为什么重要（对本知识库读者）

- **把代码生成接到可执行体验评估。** [Recursive Game Creator](../entities/paper-recursive-game-creator.md) 用复用策略收集游戏轨迹，再让 Reviewer 据此推进下一轮修改；它展示了 agent 交付后的评估闭环，也清楚限定在游戏软件场景。
- **本库已有「agent 怎么干活」的页，缺「人还该懂什么」。** [mattpocock/skills](../entities/mattpocock-skills.md) 与 [Superpowers](../entities/superpowers-obra.md) 给的是 **技能文件与流程契约**；[Open Code Review](../entities/open-code-review.md) 把 **diff 级评审** 工程化为可审计 CLI；本页给的是 **判断框架**：没有取舍语言，那些 skill 只会加快产出坏架构。
- **真机 / 仿真闭环同构。** [ENPIRE](../methods/enpire.md) 与 [autoresearch harness](../queries/real-robot-policy-autoresearch-harness.md) 反复强调：有 coding agent **不能**跳过环境工程。吴恩达把同一句话写到通用软件：有 agent **不能**跳过对 latency、可靠性、数据生命周期的理解。
- **数据是难改的地基，也是模型的上下文。** 机器人侧的轨迹集、回放缓冲、[数据飞轮](./data-flywheel.md) 一旦 schema 选错，后续策略与评测都在错误上下文上训练——对应原文「AI doesn’t know what it doesn’t know」。
- **语法记忆正在过时，原理没有。** 过时的是背 API 签名；没过时的是知道原型架构、首版生产架构、规模化架构是三个不同目标。

- **让会话回放成为复盘证据：** [AgentPlay](../entities/agentplay.md) 把 coding agent 留在本机的 transcript 转成可交互地图和时间线，帮助定位文件探索、重复失败、上下文压缩与交付输出；它补充执行过程观察，不能替代测试结果或代码审查。

## 核心原理

吴恩达团队把 AI 工程技能图拆成四支柱：**构建与部署 AI 应用 / 软件工程基础 / 使用 coding agents / 塑造构建（shaping the build）**。本页对应第二支柱（2026-08-28 长文）。主张可以压成一句：

> Agent 改变 **如何写** 软件（包括不含 AI 的软件）；人仍要决定 **哪些取舍存在、当前该选哪一边**。

五项技能不是并列课程清单，而是一条从「能改全栈」到「能上生产」的能力链：

```mermaid
flowchart TD
  A[应用意图<br/>谁用、延迟/成本/可靠性谁优先] --> B[全栈组件认知<br/>UI / API / 状态 / 异步 / 持久化]
  B --> C[数据架构<br/>存什么、存多久、何种模型]
  C --> D[系统架构<br/>分解、状态放置、单体 vs 服务、栈选型]
  D --> E[安全与可靠<br/>测试策略、失败设计、shift left]
  E --> F[生产运维<br/>SDLC、CI/CD、可观测、扩展、技术债]
  C -.->|AI 的输入上下文来自数据源| G[转向 coding agent<br/>用取舍语言给上下文]
  D -.-> G
  E -.-> G
  F -.-> G
```

| 技能 | 人必须保留的判断 | Agent 容易代劳、却容易代劳错的部分 |
|------|------------------|--------------------------------------|
| **全栈** | 前后端边界、认证与会话、缓存该不该有 | 补你不熟的那一层样板代码 |
| **数据** | 访问模式、保留策略、一致性/新鲜度、治理 | schema 迁移脚本、CRUD |
| **架构** | 当前阶段（原型 / 首版生产 / 规模）该多复杂 | 框架脚手架、微服务拆分冲动 |
| **安全可靠** | 测什么、失败时降级到哪、爆炸半径 | 扫漏洞、补测试文件 |
| **生产运维** | 发布策略、告警阈值、真实负载、技术债优先级 | CI YAML、扩容模板 |

关键机制：**转向语言**。不会说「这里要牺牲一点延迟换一致性」的人，无法给 agent 正确上下文；agent 默认优化的是「看起来能跑」，不是你的约束。

## 工程实践（映射到机器人栈）

不要把五项读成 Web 课表。对训练 / 仿真 / 真机栈，对应关系大致是：

| 技能 | 机器人研究与工程里的读法 |
|------|--------------------------|
| **全栈** | 训练脚本、日志/可视化、评测面板、机器人 API、异步采集与回放是同一系统；只会写 `train.py` 或只会改前端 dashboard，都无法转向 agent 改另一层。 |
| **数据** | 轨迹格式、保留多久、train/eval 泄漏、sim 日志 vs 真机日志、谁有权看相机流。schema 选错会污染整个 [数据飞轮](./data-flywheel.md)。面向 agent 的数据基础设施（让 agent 自己读 trace / 写评测）仍在快速变。 |
| **架构** | 单机 Isaac 实验 ≠ 机队采集服务 ≠ 云端训练 + 边缘推理。原型用单体 notebook 没问题；把同一结构直接「agent 拆成微服务」通常是错阶段。 |
| **安全可靠** | 单测脚本 + 集成 sim rollout；真机失败要 **优雅停机 / 缩小爆炸半径**（坏策略不要扩散到整机队）。「先写策略再补安全」等于没做 shift left。 |
| **生产运维** | 策略发布、checkpoint 版本、CI（本库是 `make ci-preflight`）、机队可观测与事故。技术债是训练配方与数据管道的老化，不只是代码风格。 |

落地时优先做三件事：

1. **先写约束，再让 agent 写代码。** 延迟预算、失败时允许的行为、数据保留与隐私，写进 prompt / `CONTEXT.md` / 评测，而不是事后抱怨 agent「乱选」。
2. **用评测闭环代替语感。** 与 [autoresearch harness](../queries/real-robot-policy-autoresearch-harness.md) 一致：没有自动 verify，agent 只能 vibe。软件侧对应单测/集成/负载；真机侧对应 reset + 自动判分。
3. **架构按阶段换，不按潮流换。** 原型简单、生产加可观测与降级、规模化再动数据分片与服务边界。让 agent 「按大厂模板生成」往往跳阶段。

### 从编程 Agent 到可运转的软件工厂

[Agent-first 软件工厂与 Harness Engineering](./agentic-software-factory-harness.md) 汇总 Runway 的「CI→评审→按风险审批→浏览器 QA→主干故障→协调器」逐工位交接，以及 OpenAI 借助仓库知识、隔离 worktree、浏览器和可观测工具提高 agent 自治水平的 Harness Engineering。Felix Rieseberg 的四类雄心提供任务设计维度：目标高度、专业深度与跨领域工具，而不仅是让模型更快打字。这三篇工程/观点文章的内部数据与机器人真机安全不能直接等同。

### Agent 吞吐上升后，开发基础设施会成为瓶颈

Anthropic 的 Scion 案例把上述「生产运维」判断推到极端：该公司报告每日合并量在 2026 年 5 月至 9 月从约 2,500 增至超过 30,000，主分支历史接近 100 GB、CI 每天约 2,500 万次 checkout。团队发现瓶颈逐渐从写代码转向源码控制、构建和 CI。

其内部版本控制系统 Scion 将服务器设为权威端，以增量 changeset 和内容寻址对象保存变更，另建 blame、路径历史等派生索引；客户端按需取稀疏文件，缓存分层提供对象，并通过 API 回答 diff、merge base 等元数据问题。Anthropic 报告 checkout 快约两个数量级、镜像基础设施 CPU 与内存需求下降 200 倍、CI 释放约 25% CPU 容量。数据属于单家公司内部工作负载报告，不能直接外推到普通团队。

对机器人团队更可迁移的做法是先量化 coding agent 带来的提交频率、全量/稀疏 checkout 成本、CI 排队时间和评审吞吐，再决定优化点。Scion 本身未开源，Anthropic 也明确不建议把它视为通用 Git 替代品；它依赖定制的代码评审、代码搜索和 CI 配套系统。详细设计与边界见 [Anthropic 的 Scion 工程文章](../../sources/blogs/anthropic_redesigning_source_control_2026-10-13.md)。[Jujutsu（jj）](../entities/jujutsu.md) 则是公开可用、面向 Git 互通的版本控制工具，重点在更容易恢复的操作模型与无暂存区工作流；它解决的是日常版本控制交互，不是 Scion 面向超大规模基础设施的源码存储问题。


### Agent 吞吐上升后，代码评审也要分层

Anthropic 的 Claude Code 团队把审查目标定义为：降低每项变更消耗的人工时间，同时不提高回滚或事故率。其流程将检查分布在 PR 前后：作者先让 agent 运行测试、构建或界面核验，并请独立上下文检查 diff；PR 上再进行 AI 缺陷审查、安全检查和常规 CI。重复出现的问题沉淀为仓库评审说明或 lint 规则。

人工审批随变更风险调整：低风险文档改动在自动检查通过后可不要求额外审批；普通改动由一人审批；高风险代码由两人审批，CI 等敏感路径始终保留人工把关。合并队列会针对合入 main 后的状态重跑检查，功能开关和分阶段发布则缩小问题影响范围。事故和回滚案例进入 reviewer 评测集；审查轮次设上限，后续聚焦新增 diff，以减少重复发现旧问题造成的返工。

团队报告称，2026 年 6 月至 9 月合并 PR 数量超过翻倍，需要回滚的 PR 占比下降超过 40%。这些数据来自 Anthropic 自身代码库，不能直接外推；尤其涉及真机安全或高风险基础设施时，审批和验证门槛应由实际失效成本决定。方法细节见 [Claude Code 团队的代码评审文章](../../sources/blogs/anthropic_claude_code_review_2026-10-15.md)。

**验证与评审应分开判定。** Claude Code 团队另一篇文章强调 E2E、属性测试、差分测试和固定 commit 的验证证据；风险审批、安全审查及回滚是不同的决策层。两篇官方文章的步骤、证据与机器人代码的安全边界见 [Coding Agent 验证与代码评审分工](../comparisons/coding-agent-verification-vs-code-review.md)。

- **经验数据补充：** [Agent-Friendly by Design](../entities/paper-agent-friendly-by-design.md) 用相同规格与隐藏测试比较 Claude Opus 5.5 写 MoonBit 和 Rust：成本接近、MoonBit 输出源码 token 少约 12%，但编译失败率更高。小样本结果说明语言熟悉度、primer 和测试反馈都应纳入 agent 编程评测；不能据此给编程语言作普遍排名。


### Agent 维护遗留代码与实验：先找证据，再交给人审

OpenAI Core Experimentation 报告了另一类 coding-agent 工作流：GPT-6 Astra 可从代码、历史 PR、配置、讨论记录与生产 profile 汇总证据，协助清理死代码和过期实验；后续用 GPT-6.1 Sol 比较发现数与 API 成本。其内部案例还包括用 CI 历史排序优化机会、修复 flaky tests。细节与原始数据见 [OpenAI 工程博客归档](../../sources/blogs/openai_gpt6_software_maintenance_2026-10-14.md)。

对机器人仓库可迁移的部分是**候选发现 + 证据审查 + 小 PR + 回归**：检查旧实验开关、过期 checkpoint / launch 参数或慢测试时，要求 agent 列出所有引用、配置状态、运行证据、预期收益与不确定项；再由维护者确认仿真/部署行为未变。急停、降级、回滚与事故恢复逻辑可能是刻意少触发的保护路径，不能按普通死代码处理。此机器人映射是基于文章的工程推论；OpenAI 原文讲的是其软件服务。

文中的量化数据属于特定内部仓库和工作负载：GPT-6.1 Sol Ultra 在该次实验里以约 14% API 成本得到 Astra Ultra 92% 的发现数；约 30 个 CI 优化 PR 后，中位耗时由约 10 分钟降至 4.5 分钟。它们适合作为「对照发现率、成本和回归质量」的例子，不构成其他团队可直接复现的收益承诺。文章建议从单个小维护任务开始，review 结果后再逐步扩大范围。

## 用未知、上下文和目标组织 agent 工作

Thariq Shihipar 将实施中的不确定性分为已知的已知、已知的未知、未说出的已知和未知的未知。实施前可让 agent 查盲点、做小原型、就影响架构的歧义提问，再用代码或其他具体参考审阅计划；实施中记录偏离，完成后用解释与检查帮助人理解。计划不能保证发现所有未知，模型提出的问题也要对照实际系统核验。

同一作者建议随模型和任务调整上下文：减少重复、冲突和过度具体的规则，保留项目特有陷阱及关键约束，将详细技能和工具说明按需加载。Anthropic 报告对特定新模型删除 Claude Code 系统提示的 80% 以上且编码评测无可测损失；这个数字不是其他项目应照搬的删除比例。

Felix Rieseberg 则把目标分成速度、高度、深度和广度：除了加快单项任务，还可以明确最终结果、接入原始数据和专业工具、引入跨领域方法，并用外部证据验证。应用到机器人时，例如让 agent 分析控制日志和复现仿真故障；这是对原文的工程映射，涉及真机时仍须由工程师设定安全边界和验证步骤。

三篇资料的细节分别见[发现未知](../../sources/blogs/anthropic_finding_your_unknowns_2026-07-06.md)、[上下文工程](../../sources/blogs/anthropic_context_engineering_2026-07-24.md)和[更有野心地使用模型](../../sources/blogs/felix_rieseberg_how_to_be_more_ambitious_2026-10-13.md)。

## 局限与风险

- **误区：会用 Cursor / Claude Code = 具备软件工程基础。** 工具降低的是击键成本；取舍识别仍是人的技能。吴恩达原文把「语法记忆」标为过时，把「软件如何工作」标为拉开差距的部分。
- **误区：本页五项可以替代「用 coding agent」与「塑造构建」。** 它们是四支柱里的一根；后两篇站内暂未收录。不要把本页读成完整 AI 工程课表。
- **误区：SWE 基础 = 能做机器人科研。** [AI Auto-Research](./ai-auto-research.md) 已区分 SWE-bench 高分与研究级实验；本页解决的是 **应用/栈层的取舍**，不是假设质量或论文论证。
- **商业语境。** 技能图来自职位与招聘访谈，也服务 DeepLearning.AI 的教育叙事。当学习清单用，不要当中立劳动力市场论文。
- **无代码可复现。** 步骤 2.5：**不适用**（论述文，无项目仓）。

## 关联页面

- [Unity Codex Astra Games](../entities/unity-codex-astra-games.md) — 以编辑器场景、运行时日志、正负输入和构建验收建立可回滚工程闭环。

- [华为 HarmonyOS 开发者文档中心](../entities/huawei-harmonyos-developer-doc-center.md) — 官方知识 MCP 与 llms.txt 提供可检索、可溯源的开发文档；AI 代码生成仍须核实 API 版本并做实际构建验证。

- [Astra Games / Awesome GPT-6 Astra](../entities/astra-games.md) — 从可演示作品观察参数交互、暂停和测试边界；目录归因不构成模型基准。

- [Spec-Driven Development（DeepLearning.AI 短课）](../entities/course-spec-driven-development-coding-agents.md) — constitution + feature spec 的 plan-implement-verify 可跟做模板
- [Skills For Real Engineers（mattpocock）](../entities/mattpocock-skills.md) — 用 grill / TDD / 架构卫生对抗 vibe coding 的可安装技能
- [Archify](../entities/archify.md) — 把已决定的服务边界 / 数据流画成可校验 HTML；不替代本页的架构取舍
- [Birdview](../entities/birdview.md) — 改码前先 map 仓库模块与计划 scope；不替代 diff 或架构判断本身
- [Superpowers（obra）](../entities/superpowers-obra.md) — brainstorm → worktree → TDD → 评审的代理交付管线
- [Agentic Design Patterns](../entities/agentic-design-patterns.md) — 通用 agent 模式目录及 coding agents 附录；不是软件工程验证的替代品
- [Tidy Design](../entities/tidy-design.md) — 将可编辑设计画布接入 coding agent 的 MCP 工作流
- [OpenRewrite](../entities/openrewrite.md) — 用可组合的语义级 Recipe 批量重构代码；变更仍须构建、CI 与人工评审
- [NVIDIA OpenShell](../entities/nvidia-openshell.md) — 带外沙箱与 YAML 策略；与 prompt 级「安全可靠」互补
- [CodeGraph](../entities/codegraph.md) — 通过本地代码关系图向 coding agent 提供符号上下文与变更影响线索；静态图不能替代测试与运行时核验
- [真机策略 autoresearch 闭环](../queries/real-robot-policy-autoresearch-harness.md) — 有 agent 仍要先做 reset/verify 环境工程
- [ENPIRE](../methods/enpire.md) — coding agent 真机策略自改进；核心贡献是环境接口不是模型
- [AI Auto-Research](./ai-auto-research.md) — 研究全生命周期自动化；SWE 能力与科研能力不等价
- [Data Flywheel](./data-flywheel.md) — 数据生命周期与回流；对应本页「Managing data」
- [Agent-first 软件工厂与 Harness Engineering](./agentic-software-factory-harness.md) — 风险审批、CI/QA、主干监控与反馈闭环
- [软件奇点（Software Singularity）](./software-singularity.md) — Boris Cherny 从摩擦下降视角解释为何实现变快后，瓶颈转向问题表述、高层设计与验证流程
- [LLM Wiki（Karpathy 模式）](../concepts/llm-wiki-karpathy.md) — 把判断编译进持久 wiki，而不是每次让 agent 从零 vibe

## 多 Agent 管理与认知把关

[多 Agent 编码管理与认知把关](./coding-agent-orchestration-and-cognitive-oversight.md) 补齐「把 coding agents 当团队管理」与「不把 AI 结论直接当自己的判断」两条约束：任务简报明确非目标、验收与文件所有权；分支隔离和 WIP 限额保护 review 容量；测试、独立 diff 审查与人对关键取舍的解释共同构成交付证据。Claude Code 官方进一步区分依靠模型遵循的指引（prompt、skills）和由 harness / CI 执行的硬门禁（hooks、权限、sandbox）。在机器人栈中，评测通过不自动等于安全上机。

## 软件分析与重建

[Craft Anything](../entities/craft-anything.md) 将目标检查、coding agent 构建与结果比较串联；输出仍需按任务验证功能与边界。

## Humanize 工作流入口

[Humanize](../../sources/repos/humanfia-humanize.md) 提供 CLI、终端与 Web 工作流来编排 coding agent；其 README 明确提示运行时绕过审批，应先在临时仓库验证。将其用于机器人代码时，仍需由项目自己的测试与评审定义交付条件。

## 参考来源

- [Addy Osmani，多编码代理的管理（本站归档）](../../sources/blogs/addyosmani_coding_agents_manager_2026-01-08.md)
- [Addy Osmani，认知投降与理解债（本站归档）](../../sources/blogs/addyosmani_cognitive_surrender_2026-05-05.md)
- [Anthropic，Claude Code 最佳实践（官方文档归档）](../../sources/sites/anthropic_claude_code_best_practices_2026.md)

- [Humanize 仓库归档](../../sources/repos/humanfia-humanize.md)

- [Thariq Shihipar，Finding your unknowns（本站归档）](../../sources/blogs/anthropic_finding_your_unknowns_2026-07-06.md)
- [Thariq Shihipar，The new rules of context engineering（本站归档）](../../sources/blogs/anthropic_context_engineering_2026-07-24.md)
- [Felix Rieseberg，How to be more ambitious（本站归档）](../../sources/blogs/felix_rieseberg_how_to_be_more_ambitious_2026-10-13.md)
- [Runway，Building a Software Factory（本站归档）](../../sources/blogs/runway_building_a_software_factory_2026-11-20.md)
- [OpenAI，Harness engineering（本站归档）](../../sources/blogs/openai_harness_engineering_2026-02-11.md)
- [Andrew Ng，AI Engineering Skills Map: Software engineering fundamentals（本站归档）](../../sources/blogs/andrew_ng_ai_engineering_skills_se_fundamentals.md)
- [Anthropic，Redesigning source control at Anthropic（本站归档）](../../sources/blogs/anthropic_redesigning_source_control_2026-10-13.md)
- [Anthropic，How the Claude Code team does code review（本站归档）](../../sources/blogs/anthropic_claude_code_review_2026-10-15.md)
- [Boris Cherny，We are entering the software singularity（本站归档）](../../sources/blogs/boris_cherny_software_singularity_2026-12-21.md)
- [OpenAI，Maintaining software with the GPT-6 family（本站归档）](../../sources/blogs/openai_gpt6_software_maintenance_2026-10-14.md)
- 触发推文：<https://x.com/andrewyng/status/2093388974194872781>
- X Article：<https://x.com/i/article/2093384274372419585>
- *The Batch* 同文：<https://www.deeplearning.ai/the-batch/the-ai-engineering-skills-map-in-detail-software-engineering-fundamentals>

## 推荐继续阅读

- Andrew Ng，[The AI Engineering Skills Map](https://www.linkedin.com/pulse/ai-engineering-skills-map-andrew-ng-m479c) — 四支柱总图（职位/访谈依据）
- Andrew Ng，[AI Engineering Skills Map: Building and deploying AI applications](https://www.linkedin.com/pulse/ai-engineering-skills-map-building-deploying-ai-applications-andrew-ng-gyn5e) — 同系列上一篇（LLM、grounding、agentic systems、eval-driven、生产、ML 基础）
- [mattpocock/skills](https://github.com/mattpocock/skills) — 把「不要 vibe coding」落成可安装工程习惯

- 课程实践入口：[CS146S：The Modern Software Developer](../entities/cs146s-modern-software-developer.md)（2026 秋季）。
