---
type: concept
tags: [agents, agent-memory, context-engineering, dreaming, sleep-time-compute, claude]
status: complete
updated: 2026-11-24
original:
  - ../../sources/blogs/anthropic_components_of_agent_memory_2026-11-06.md
related:
  - ../entities/paper-you-dont-need-long-context.md
  - ../entities/claude-cookbook-dreaming-dynamic-workflow.md
  - ../concepts/llm-wiki-karpathy.md
  - ../concepts/robot-in-context-learning.md
  - ../concepts/ai-agent-evaluation.md
  - ../concepts/agentic-coding-software-fundamentals.md
  - ../entities/paper-life-learning-to-live.md
  - ../entities/paper-memforest.md
  - ../entities/paper-mape-agent-memory-program-evolution.md
  - ../entities/paper-cortex-parametric-memory.md
  - ../entities/paper-robocasa-mem.md
  - ../entities/paper-false-belief-mandela-effect-multi-agent.md
  - ../entities/paper-self-improvement-memory-crsi.md
  - ../entities/paper-reme-procedural-memory.md
sources:
  - ../../sources/blogs/anthropic_components_of_agent_memory_2026-11-06.md
  - ../../sources/sites/claude_cookbook_dreaming_dynamic_workflow_2026-11-02.md
  - ../../sources/videos/google-cloud-tech-agent-memory-architecture-2026-10-28.md
  - ../../sources/papers/self_improvement_memory_arxiv_2611_18856.md
summary: "Agent 记忆 = 会话间保留的经验笔记；Anthropic 把它拆成「当场写笔记」与「dreaming 后台整理」（纠错、建 wiki 表示、提升到上层、按目标塑形、补缺口），并用 CL-Bench、Pokémon Red、企业文档 wiki 的评测说明：强模型自己判断显著性优于写死规则。"
---

# Agent 记忆与 dreaming（Anthropic：记忆的组成）

## 一句话定义

**Agent 记忆**是 Claude 从经验（与用户的交互、被指派的任务）中获得、在会话之间保留、并以上下文形式存放以供之后读取的知识；**dreaming** 是在空闲时回看过往转写与笔记、用事后信息改进记忆的后台整理过程（Anthropic 博客《The components of agent memory》，2026-11-06，作者表述）。它**不包括**权重更新、上下文内学习与压缩（compaction）。

## 英文缩写速查

| 缩写 / 术语 | 英文全称 | 简要说明 |
|-------------|----------|----------|
| Dreaming | — | 后台回看转写与笔记、整理记忆（类比睡眠时的海马体重放） |
| Sleep-time compute | Sleep-time Compute | 利用交互间隙的空闲算力预先整理上下文（Letta 与 UC Berkeley，arXiv:2504.13171） |
| CL-Bench | Continual Learning Bench | 衡量 agent 用记忆完成长程任务的基准（博文用 1.0 版的数据库问答任务） |
| Harvey LAB | — | 给一批文档、要求生成法律简报并按清单评分的基准（博文自述） |
| Wiki（记忆表示） | — | Claude 自己维护的、相互链接的页面集合，当作记忆的「地图」 |
| Compaction | — | 用摘要替换旧对话轮次以继续工作（不算记忆） |

## 为什么重要

- 当场写笔记需要在「还不知道接下来会发生什么」时判断什么值得记；博文的核心观点是：**记忆有时就是一次预测**——写下规则就是预测该模式会再次相关，而强模型越来越会做这种预测。
- 笔记会写错或随环境漂移，而后来的会话会信任它；dreaming 提供用原始转写这一「事实依据」回头校验的机会。
- 记忆越长越难检索；dreaming 可以建立导航用的表示（wiki、索引），并把最该常驻的内容提升到上层。
- 对具身 / 机器人 agent 的启发是我的推断（博文没有写机器人）：长期运行的机器人同样要在会话间保留「游戏没明说的东西」（环境规律、失败教训、验证过的规则），并防止过时地图类记录污染决策。

## 核心原理

```mermaid
flowchart LR
  S["会话 / 任务<br/>转写与日志"] --> N["当场写记忆笔记<br/>（Claude 自判显著性）"]
  S --> D["Dreaming（后台）<br/>回看转写 + 笔记"]
  N --> D
  D --> C["纠错<br/>对照转写校验笔记"]
  D --> W["建表示<br/>wiki + 索引"]
  D --> P["提升到上层<br/>小而准的常驻索引"]
  D --> G["按目标塑形<br/>反思失败并改建 wiki 的指令"]
  D --> F["补缺口<br/>修断链、合并、加索引页"]
  C --> M["记忆存储<br/>（下次会话读取 / 检索）"]
  W --> M
  P --> I["每会话预加载<br/>（harness 注入）"]
  M --> NEXT["下一次会话"]
  I --> NEXT
```

### 当场写笔记：显著性由模型判断

- **CL-Bench 1.0 数据库任务**（每题新会话，仅有持久记忆目录）：Sonnet 4.6 只到提出未检验的猜测；Opus 4.7 合并成单一参考文档并标注已验证 / 未确认；Sonnet 5 在评分后标注确认并写更正；**Opus 5 首次闭环**（规则 + 验证依据 + 先前答案 + 陷阱警告）；Opus 5.5 与 Sonnet 5.5 同样闭环（作者表述）。
- **Pokémon Red**（约 10,000 步）：Sonnet 3.7 写 413 个文件、1 枚徽章，记录迅速过时；Fable 5 写 9 个文件加 `global.md`（目标 / 计划 / 规则）、4 枚徽章；Opus 5.5 同样用小文件夹并通关。要点：存屏幕上读不到的东西（策略、计划、验证过的规则）。
- **引导：** 告诉模型记忆是干什么的，不教它怎么用；规则「只记录失败」让 Opus 5 / 4.7 丢掉大部分记忆收益；引导对较旧模型帮助最大。

### Dreaming 的五种用法

| 用法 | 例子与结果（作者表述） |
|------|------------------------|
| 纠错 | Mt. Moon：笔记误记宠物中心位置；未纠正的运行三次掉回原路线且未到下一城，dreaming 纠正后直接回洞并抵达 Cerulean City |
| 建 wiki 表示 | Stainless 约 35 万文件 / 约 4.2 亿 token，25 题；128 个会话建 wiki，得分 13% → 48%；wiki + 检索 54% → 61%（仅检索 53%，仅 wiki 48%），每题省约 2 万 token；Harvey LAB 并购题（需跨文档综合）wiki 87% 对检索 73%；单文档任务 wiki 无明显增益；另一任务 wiki 比原文还大 |
| 提升到顶层 | harness 在每会话开头预加载；顶层须很小（Claude Code auto memory 只加载 `MEMORY.md` 前 200 行或 25 KB，作索引） |
| 按目标塑形 | 合同事实：多代理共写一张表只保住 41/57（72%）；改为每份合同一页、逐字引条款，57/57（100%） |
| 补缺口 | 第二轮把 9 个指向缺失页的链接改指现有页，新增 3 页（含索引） |

## 工程实践

- **只告诉模型记忆是干什么的**；对前沿模型把「何时写笔记」交给模型自己（有人要求时、或显然值得记时）。
- **让 dreaming 在后台跑：** 可用更强的模型、按易变信息聚焦、按访问频率调节节奏（博文建议方向，未给统一配方）。
- **保持上层小：** 预加载的记忆占 token、错误会带进每个会话；细节下沉并留链接。
- **wiki 与检索搭配：** wiki 对需跨文档综合的问题最有用，与检索工具一起最好；要警惕 wiki 膨胀到比原文还大。
- 动手实现见 [Claude Cookbook：用动态工作流做 dreaming](../entities/claude-cookbook-dreaming-dynamic-workflow.md)（读取已结束会话 → analyzer 蒸馏 → organizer 整理 → 只读挂载 → cron 每晚运行）。

## 局限

- 来源是公司工程博客，评测由作者自己跑、数字多来自文中图表（**图片本身我没读，只读正文与图注**），Pokémon 与 CL-Bench 的比较都是单次运行或少量任务，不是严格统计；模型名与基准版本按原文转述，未独立核实。
- 作者自述的开放问题：何时创建记忆（当场写会分散主任务注意力，dreaming 产物不一定立刻可用）；如何保持更新（dreaming 要算力，持续检查所有记忆不现实）；表示需要维护算力并防止累积错误或幻觉；以转写检索为基础是否足够。
- 文章没有涉及机器人或具身场景，对机器人的含义是本页的推断。

## 延伸：错误记忆如何在多 Agent 群体传播

- [False Belief Dissemination（arXiv:2610.33026）](../entities/paper-false-belief-mandela-effect-multi-agent.md)：不同于本文的个体记忆维护研究，该论文在隔离的社交网络模拟中分析邻居消息、私有记忆和共享网页搜索如何共同维持虚假断言；其通道消融表明共享搜索在该设置中比单独使用记忆更易导致错误接受。涉及机器人的意义是工程延伸推论，并非论文真机实验。

## 具身长时记忆对照：LIFE

- [LIFE / Learning to Live（arXiv:2611.00180v2）](../entities/paper-life-learning-to-live.md)：RoboBeats 事件门控选择视觉证据、Plastic Memory 保留原始影像与可更新索引，EDM 将经验转成可复用能力；与本页的语言 agent 笔记及 dreaming 不同，公开代码当前重点是视觉门控与 SSS-Bench 评测，尚不能视为完整长期自主控制栈。

## 权重级记忆巩固的对照

[Cortex（arXiv:2610.20399）](../entities/paper-cortex-parametric-memory.md) 研究把上下文指定的能力蒸馏成 FFN 参数更新，部署时可以不再注入原上下文；与本页 Claude/dreaming 的**外部文件型持久记忆**不同。Cortex 的实验是文本型知识、行为与 agent 经验巩固，不是对真实机器人运动控制的证明（[论文核读](../../sources/papers/cortex_arxiv_2610_20399.md)）。

## 补充参考：Google Cloud Tech 的双层 Agent 记忆设计（待完整核读）

[Google Cloud Tech 视频](https://www.youtube.com/watch?v=8C4bh59FtsI)及其 [Fashion Mind 演示代码短链接](https://g.dev/ai/fashion-mind)讨论另一种记忆分工：需要按 ID / 日期进行**精确查询的事实**由 SQL 类结构化存储管理，依赖**语义相似度的偏好与模式**通过向量检索或 Memory Bank 召回；面向实时语音交互时，将语义抽取放在时延敏感路径之外。这与本页的 dreaming 都强调将耗时整理工作与当前交互分离，但**不是同一套实现或评测**。

**证据边界：** 目前仅核对公开的视频说明，尚未通读官方视频字幕或取得短链接后的源码，不能声称已验证真实数据库、API 或运行链路。详见[原始资料核对记录](../../sources/videos/google-cloud-tech-agent-memory-architecture-2026-10-28.md)。这条资料讨论通用 Agent；机器人实测结论仍需独立证据。

## Strata 同名架构对照（2026-11-20）

以下系统彼此独立，不能因为都叫 Strata 而合并原始论文、程序及测评：

| 系统 | 解决的问题 |
|---|---|
| [STRATA 论文](../entities/paper-strata-experience-graphs.md) | 三层经验图、反思与防负迁移 |
| [kytheros/strata](../entities/kytheros-strata-mcp-memory.md) | MCP 跨编码代理的质量门控持久检索 |
| [Jeremy Kamber/strata-memory](../entities/jeremykamber-strata-tiered-memory.md) | Markdown 冷热迁移 + 冷归档影子索引；早期博客与当前源码需区别 |
| [Niko1221/Strata](../entities/niko-strata-local-inference.md) | 本地模型推理引擎（不是记忆库） |
| [PolyStrata](../entities/polystrata-local-inference.md) | 多引擎 MoE 本地推理，部分模型复用 Niko Strata |
| [Linger](../entities/linger-simplexai.md) | 本地个人 Agent、知识 Wiki、电脑工具与权限控制 |

## 改进过程记忆对照：SIM / CRSI（2026-11-21）

- [Self-Improvement Memory（SIM / CRSI，arXiv:2611.18856v1）](../entities/paper-self-improvement-memory-crsi.md)：不同于本页关注「执行任务的策略 agent 在会话间记什么、如何 dreaming」，SIM 是提供给 **harness proposer 与 selector** 的改进过程记忆——在单 JSON 中记录每次修改的根因、评测前预测、评测后已修/未修项及跨域迁移线索，用于接口兼容条件下的持续递归自改进（CRSI）。跨模型 Workspace 实验报告 Full SIM 84.75 vs 仅继承 harness 73.42（coding 10 组配对平均 +2.36 分），但也有跨代际（4 Argon CRSI 94.8 vs Fresh RSI 95.6）非必胜实例；当前无公开完整实现，且无机器人真机或在线力控验证（[SIM 原文精读归档](../../sources/papers/self_improvement_memory_arxiv_2611_18856.md)）。

## 对照：MAPE 的程序进化式 Agent 记忆（2026-11-23）

- [MAPE：通过程序进化发现有效的智能体记忆设计（arXiv:2611.17068）](../entities/paper-mape-agent-memory-program-evolution.md)：与本文的在线写笔记 / dreaming 事后校验不同，MAPE 将 Build、Retrieve、Compose 组成可执行程序，在离线进化循环里同时评价答案准确率与 token 服务成本。论文消融显示保留原始轮次有助于弥补笔记抽取遗漏，RQS 对检索到的证据执行日期、计数与偏好相关编排；结论仅来自 LoCoMo / LongMemEval 文本问答，不能外推为机器人真机记忆收益。详见[论文原文归档](../../sources/papers/mape_agent_memory_program_evolution_arxiv_2611_17068.md)。

## 类脑机制与测试时可塑性的原始文献对照

下列原始工作分别研究视觉残差、记忆整合、目标偏置、预测占用与快权重更新，并非一条已证实的单一技术传承链。现代 Agent 的应用仍须独立验证。

- [视觉皮层预测编码](../entities/paper-rao-ballard-predictive-coding-1999.md)：反馈预测和前馈残差；非未来视频预测。
- [CLS](../entities/paper-complementary-learning-systems-1995.md)：快速事件存储、慢速结构学习及交错回放。
- [引导激活理论](../entities/paper-prefrontal-cortex-guided-activation-2001.md)：任务目标活动偏置通路竞争。
- [海马预测地图](../entities/paper-hippocampus-predictive-map-2017.md)：奖励变化条件下的后继占用与价值重估。
- [TTT RNN](../entities/paper-ttt-rnn-2024.md)：固定快权重作为序列状态，测试时自监督更新。

## 关联页面

- [GBrain](../entities/gbrain.md)：跨智能体共享 Markdown 记忆，关键词/向量/类型图检索及来源引用；关注旧事实与访问范围，不等于模型权重更新。

- [HanaAgent（OpenHanako）](../entities/openhanako.md)：桌面智能体实例，区分同步会话、摘要与事实存储，以及后台记忆处理。

- [You don't need long context：短上下文与语义状态](../entities/paper-you-dont-need-long-context.md) — 同一任务内以有损交接状态控制活动上下文；与跨任务记忆、后台 dreaming 不同，必要时仍需回查原始历史。

- [Self-Improvement Memory（SIM / CRSI）](../entities/paper-self-improvement-memory-crsi.md) — 面向 harness 优化器（proposer/selector）的过程改进记忆，与本页任务执行记忆互补

- [Cortex：上下文到参数记忆](../entities/paper-cortex-parametric-memory.md) — 对比外部持久笔记与权重级巩固

- [Claude Cookbook：用动态工作流做 dreaming](../entities/claude-cookbook-dreaming-dynamic-workflow.md)
- [LLM Wiki（Karpathy）](../concepts/llm-wiki-karpathy.md) — 本库自身的 wiki 模式，与「wiki 作为记忆表示」同构
- [Robot In-Context Learning](./robot-in-context-learning.md)
- [AI Agent 评测](./ai-agent-evaluation.md)
- [JitRL：免梯度的测试时经验检索与 logit 修正](../entities/paper-jitrl-just-in-time-rl.md)（经验库 + 推理时修正，论文实验在 WebArena / Jericho）
- [Agentic Coding 软件基础](./agentic-coding-software-fundamentals.md)
- [ReMe：动态程序性记忆](../entities/paper-reme-procedural-memory.md) — 从成败轨迹提炼可复用操作经验，按使用情境召回并按贡献度淘汰；与 Anthropic 的后台 dreaming 是不同的更新机制
- [MemForest（agent 记忆论文节点）](../entities/paper-memforest.md)
- [RoboCasa-Mem（长程移动操作中的环境与过程记忆基准）](../entities/paper-robocasa-mem.md)
- [False Belief Dissemination：多 Agent 错误信念传播](../entities/paper-false-belief-mandela-effect-multi-agent.md)
- [Memory Clock（arXiv:2611.14488）](../entities/paper-memory-clock.md) — 零事件与暂停实验揭示固定时间采样记忆将等待误判成任务进度

## 参考来源

- [Anthropic：The components of agent memory（归档）](../../sources/blogs/anthropic_components_of_agent_memory_2026-11-06.md)
- [Claude Cookbook：Dreaming with a dynamic workflow（归档）](../../sources/sites/claude_cookbook_dreaming_dynamic_workflow_2026-11-02.md)
- [Sleep-time Compute（arXiv:2504.13171）](https://arxiv.org/abs/2504.13171)
- [SIM / CRSI 原文精读归档（arXiv:2611.18856v1）](../../sources/papers/self_improvement_memory_arxiv_2611_18856.md) — 改进过程记忆对照（2026-11-21）

## 推荐继续阅读

- [Anthropic 博客原文](https://www.anthropic.com/research/components-of-agent-memory)
- [Cookbook 页面](https://platform.claude.com/cookbook/managed-agents-cma-dreaming-with-a-dynamic-workflow)
