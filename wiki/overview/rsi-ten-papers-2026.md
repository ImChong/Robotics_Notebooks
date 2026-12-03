---
type: overview
status: complete
updated: 2026-12-03
tags: [rsi, auto-research, agent, evaluation]
summary: "十篇研究的去重阅读索引；分别核对改进对象、验证信号和保留下来的产物。"
original:
  - ../../sources/blogs/deepblue-ai-2026-ten-rsi-papers.md
sources:
  - ../../sources/blogs/deepblue-ai-2026-ten-rsi-papers.md
related:
  - ../concepts/recursive-self-improvement.md
  - ../concepts/ai-auto-research.md
  - ../methods/coding-agent-verification-loops.md
---

# 十篇 RSI 论文：改什么、谁验证、留下什么 | Ten Papers on Recursive Self-Improvement and Research Automation

## 一句话定义

这是基于一份策展清单编成的阅读索引：每行只指向一篇论文的独立详情页，用同一组工程问题比较，不把不同基准的分数拼成排行榜。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSI | Recursive Self-Improvement | 改进后的系统对后续改进也有所帮助的研究问题 |
| DGM | Darwin Gödel Machine | 通过编码任务评估挑选改写后的智能体 |
| HGM | Huxley–Gödel Machine | 用谱系表现而非当前个体分数分配改进预算 |
| SLD | Scaling Law Discovery | 发现规模和性能之间的经验关系 |

## 为什么重要

自动生成稿件、改代码、优化改进规则、学习记忆技能和发现经验公式，都能形成迭代，但这些工作保存的东西不同。判断「这次变好算不算」时，应先问测试由谁控制、是否保留独立验证集，以及换任务或换底座后还能否复用。

## 核心机制与流程

| 文献 | 改动对象 | 核心证据的边界 |
|---|---|---|
| [The AI Scientist（Nature 论文）](../entities/paper-ai-scientist-nature.md) | 实验程序与稿件 | 自动审稿可作为反馈；研讨会评审经历不等于论文正式录用或达到主会标准。 |
| [ERA](../entities/paper-era-empirical-software.md) | 候选经验软件 | 能严格打分的候选实现可反复比较；不代表模型权重自改。 |
| [Co-Scientist](../entities/paper-co-scientist.md) | 候选假设与排序 | 系统内部评分与经人工复核的外部观察是不同证据。 |
| [Robin](../entities/paper-robin-scientific-discovery.md) | 假设与分析 | 原始工作中，人仍负责实验；不是无人科研闭环。 |
| [Darwin Gödel Machine](../entities/paper-darwin-godel-machine.md) | 编码智能体的程序与档案 | 编码基准结果不等同于底座变强。 |
| [Huxley–Gödel Machine](../entities/paper-huxley-godel-machine.md) | 谱系选择与搜索预算分配 | 56.67% 属于 SWE-Verified-60 的受限对照，不是 Polyglot 成绩。 |
| [Hyperagents](../entities/paper-hyperagents.md) | 任务角色和改进角色 | 在选定领域和迁移任务上有量化证据；不表示任意任务都可安全自改。 |
| [MemSkill](../entities/paper-memskill.md) | 记忆操作技能与选用策略 | 对记忆质量或交互表现的改善不是对通用底座能力的直接测量。 |
| [SkillMaster](../entities/paper-skillmaster.md) | 使用及编辑技能的策略 | 按任务、技能编辑和验证成本分开读结果。 |
| [SLDAgent / SLDBench](../entities/paper-sldagent-scaling-laws.md) | 公式结构与参数拟合程序 | GPT-5 配置八项对照七胜一平，U 形任务两者 R² 仍为负。 |

## 工程实践

拿任一篇论文做复核时，记录四项内容：修改的文件或状态、候选与基线共享的资源预算、谁掌握保留评测集、以及成功产物能否在新条件下重用。独立验证要检查失败与回退，不只检查单次最高分。

## 局限与风险

这十篇由媒体策展选出，并非综述论文，也不是严格意义都实现了递归自改进。技术和实验以上表链接到的官方原文为准；未复跑十组实验。自动评分、历史数据外推、人工独立评议和物理复核不能互相替代。

## 结论

比较 RSI 工作时，先辨认改动在哪里、最终由谁验收，再看它在下次有没有被实际用上。

## 关联页面

- [递归自改进](../concepts/recursive-self-improvement.md)
- [AI 科研自动化](../concepts/ai-auto-research.md)
- [编码智能体验证闭环](../methods/coding-agent-verification-loops.md)
- [RSI 纵深路线](../../roadmap/depth-rsi.md)

## 参考来源

- [清单来源与核验范围](../../sources/blogs/deepblue-ai-2026-ten-rsi-papers.md)
- 十篇论文的官方链接、原文归档和开源状态分别列在各条独立节点。

## 推荐继续阅读

- [从四层标准判断证据强度](../queries/rsi-four-tier-five-pushes.md)
