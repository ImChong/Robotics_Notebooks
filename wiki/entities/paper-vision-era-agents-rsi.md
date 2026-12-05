---
type: entity
project_id: vision-era-agents-rsi
title: "Vision in the Era of Agents: Toward Recursive Self-Improvement / 智能体时代的视觉：迈向递归自我改进"
tags: [paper, visual-agents, recursive-self-improvement, agent-harness, survey, mbzuai, ucl, xmu, fudan]
status: complete
updated: 2026-12-05
arxiv: "2611.41879"
project: https://visual-agent-survey.github.io/
original:
  - ../../sources/papers/vision_in_the_era_of_agents_arxiv_2611_41879v1.md
sources:
  - ../../sources/papers/vision_in_the_era_of_agents_arxiv_2611_41879v1.md
  - ../../sources/sites/visual-agent-survey.md
  - ../../sources/repos/awesome-visual-agent.md
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
summary: "视觉智能体综述按经验改变的对象区分 L1 任务内适配、L2 用固定更新器跨任务保留模型或框架改动，以及 L3 修改更新器并在后续轮次使用；区分看到机制复用与证明机制因果增益。"
---

# Vision in the Era of Agents: Toward Recursive Self-Improvement / 智能体时代的视觉：迈向递归自我改进

## 一句话定义

这篇综述用「经验改的是当前做法、可复用资源，还是产生改进的机制」来区分视觉智能体的三类能力变化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSI | Recursive Self-Improvement | 改动更新机制，并在后续轮次用它产生更新 |
| VLM | Vision-Language Model | 理解视觉观测、参与规划与输出的视觉语言模型 |
| GUI | Graphical User Interface | 视觉智能体可能执行操作的一类环境 |
| VLA | Vision-Language-Action Model | 将视觉与语言映射为动作的模型；是具身子域的例子 |

## 为什么重要

对机器人来说，换一个视角后重新抓取、把恢复步骤写成长期技能，以及改写以后如何获取和验证恢复技能，是三种不同结果。都叫「自进化」，就会把适配增益、跨回合收益和更新器改进混成一项。论文提供分类与验证思路，不提出一个通用视觉智能体。

| 核心信息 | 内容 |
|---|---|
| 版本 | arXiv v1，2026-11-30；20 页，同行评审状态不由预印本保证 |
| 作者 | Dong Chen、Shuai Ge、Yu Fu、Xiangyu Ren、Zhihao Zhang、Hao Wang、Changshuo Wang、Jiayi Ji、Henghui Ding、Shuting He |
| 机构 | 上海财经大学、穆罕默德·本·扎耶德人工智能大学、伦敦大学学院、厦门大学、复旦大学 |
| 研究范围 | 视觉理解、视觉生成与编辑、计算机使用、具身交互 |

## 核心机制

模型负责解释观测、规划与产生输出；harness 负责组织调用、管理记忆和技能、连接环境与工具、监控和恢复。论文第 II 节从两个时间尺度区分工作流变动：任务步骤递增，更新轮次另外计数。

| 层级 | 经验改变什么 | 下一次怎么用 |
|---|---|---|
| L0 固定流程（参照） | 当前的预定流程不因反馈改写 | 各步沿用既定策略 |
| L1 任务内适配 | 根据当前画面与反馈改观察、计划、调度、输出或动作 | 在同一任务内纠错，不以跨任务留存为条件 |
| L2 自演化 | 用固定的更新器改变权重、记忆、技能/工具、调度资源或持续训练的数据与任务 | 保留改变后的模型或外部资源，在以后任务、试验或训练轮复用 |
| L3 迈向 RSI | 改写选择学习经验、管理记忆、产生更新或评价候选的机制 | 后续轮次实际使用被改变的更新器组件；元改写过程可以固定 |

### 流程总览

以下是论文图 3 和式 (4)–(9) 的关系重绘，不是可部署架构。

```mermaid
flowchart TD
  A["视觉观测、任务目标与执行反馈"]
  M["模型与 harness 执行当前任务"]
  A --> M
  M --> F["环境结果与经验记录"]
  F --> L1["L1：改当前工作流或候选动作"]
  L1 --> M
  F --> U0["L2：固定更新器"]
  U0 --> R["持久更新模型或 harness 资源"]
  R --> M
  F --> G["L3：修订更新器的选择、写入或评价机制"]
  G --> U1["后续轮实际使用修订后的更新器"]
  U1 --> R
```

## 评测与对比

| 待证问题 | 论文示例（第 VI 节） | 工程验法 |
|---|---|---|
| 当前任务是否更会做 | OpenEQA 的主动问答、OSWorld 2.0 的长流程 | 同初始状态比较任务结果，另记录观察步数、工具调用和过程错误 |
| 持久资源是否有用 | LIBERO 的增益与遗忘、Embodied-CLBench 未见组合 | 匹配经验和预算，测新任务前后、旧任务保持、独立的未见任务 |
| 改过的更新器是否更会改 | Flex-RSI 的多轮复用；单次 reward/评估器设计题仅证实局部机制设计能力 | 对比固定旧更新器与修订更新器，留出同预算测试，记录改动在后轮哪里生效 |

## 结论

这是一张判据地图，不是一个新模型的统一实验报告。

- 先写明被改变的对象和重置点，别把单轮反馈纠错写成跨任务学习。
- L2 的增益、遗忘和跨任务迁移分别报，不用单一成功率替代。
- L3 至少追到后续一轮；更新器参与过，不代表增益由它带来。
- 固定经验、计算预算、评测集和验收规则做对照，排除数据累计与重复优化等解释。

## 工程实践

机器人实验可把过程记录拆成观察证据、动作结果、保留的资源、执行资源修改的更新器四栏。把仿真内奖励与留出的真机结果分开，额外记录复位和人工工时。放在 [RSI 纵深路线 Stage 0](../../roadmap/depth-rsi.md) 作为边界判别读物。

## 源码运行时序图

**不适用。** 作者仓是公开的论文及基准策展目录；没有可辨识的综述自带训练、推理或执行入口。论文数值和方法示例来自被综述工作，本次没有运行这些系统。

## 局限与风险

L0–L3 是本综述的术语，不应机械对应本仓库的四层判据。固定元过程下 L3 并不等于开放式递归加速；外部真值、任务授权、安全边界与成本仍需独立核验。综述列出的基准或数字不能当作同条件重跑排名。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [机器人 Agent Harness](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)

## 参考来源

- [原文 PDF/HTML 归档与证据范围](../../sources/papers/vision_in_the_era_of_agents_arxiv_2611_41879v1.md)
- [作者项目页核查](../../sources/sites/visual-agent-survey.md)
- [作者文献索引仓与开放边界](../../sources/repos/awesome-visual-agent.md)

## 推荐继续阅读

- [arXiv v1 PDF：第 II、VI–VII 节](https://arxiv.org/pdf/2611.41879v1)
- [作者索引仓](https://github.com/heshuting555/Awesome-Visual-Agent)
