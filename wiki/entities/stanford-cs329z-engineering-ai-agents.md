---
type: entity
project_id: stanford-cs329z-engineering-ai-agents
project: https://cs329z.stanford.edu/
code: https://github.com/cs329z/lecture5-frameworks
tags: [course, stanford, ai-agent, agent-harness, evaluation]
status: complete
updated: 2026-12-22
summary: "斯坦福 CS 329Z（2026 秋季）从检索、工具与决策循环出发，比较工作流和智能体，并通过两份作业及期末项目练习构建、评估与限定系统行为。"
original:
  - ../../sources/courses/cs329z-engineering-ai-agents.md
  - ../../sources/repos/cs329z-course-code.md
sources:
  - ../../sources/courses/cs329z-engineering-ai-agents.md
  - ../../sources/repos/cs329z-course-code.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-tool-use-interface.md
  - ../methods/ai-benchmark-evaluation.md
  - ./little-book-agent-engineering.md
  - ./cs146s-modern-software-developer.md
  - ../overview/hub-embodied-eval-benchmark.md
---

# CS 329Z: Engineering AI Agents · 斯坦福大学 AI 智能体工程

## 一句话定义

斯坦福大学 2026 年秋季的 AI 智能体工程课：先独立搭建检索、工具调用和反馈循环，再比较框架设计、数据、评测和安全边界。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| LLM | Large Language Model | 流程中用于判断或生成的模型 |
| RAG | Retrieval-Augmented Generation | 检索证据后再生成回答 |
| MCP | Model Context Protocol | 接入工具与资源的一种协议 |
| HW | Homework | 课程作业，此处为 HW1 与 HW2 |
| SDK | Software Development Kit | TinyCal 提供给框架的 Python 工具接口 |

## 为什么重要

课程把“用工具的模型”“谁决定下一步”和“怎样确认任务做完”分开。步骤已知时，固定工作流通常更容易测试；当下一步取决于执行反馈时，可引入受资源和权限限制的决策循环。复杂度提高后，需要独立的终止条件与结果检查，不宜靠模型自报成功。

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 斯坦福大学（Stanford University） |
| 学期与教师 | 2026 年秋季；Diyi Yang、Michael Ryan、John Yang |
| 课程主页 | [课表、课件与已公开视频](https://cs329z.stanford.edu/) |
| 第 1 讲 | [Stanford Online：What Are AI Agents?](https://www.youtube.com/watch?v=DGI4vucR71w) |
| 代码入口 | [课程组织](https://github.com/cs329z)、[Lecture 5](https://github.com/cs329z/lecture5-frameworks)、[HW1](https://github.com/cs329z/assignment1-harness)、[HW2](https://github.com/cs329z/assignment2-evals) |

## 课表怎么读

| 周次 | 官方课表主题 | 自学时重点检查什么 |
|---|---|---|
| 1–3 | 智能体基础、给应用开发者的 LLM、检索、工具调用、框架编排 | 同一个任务先做固定流程，然后对照自己手写的工具循环和框架版本。 |
| 4–5 | 设计模式与上下文、记忆、多智能体、优化 | 先验证失败来自状态、工具还是评分，再决定改提示、模型或编排。 |
| 6–7 | Terminal-Bench 客座课、智能体数据、数据质量、基准设计 | 把优化用轨迹与保留评测分开；定义任务请求、初始环境、停止条件、评分器。 |
| 8–9 | Andrew Ng 对谈、评估器与基础设施、SWE-bench 客座课、安全边界 | 用可测终态验证能验证的部分，再校准模型评分；权限和隐私约束另测。 |
| 10–期末 | 第 10 周停课；第 11 周讲编程与主动式智能体，之后展示期末项目 | 用可复现的试验和对照评价项目，不把单次 demo 当作成功率。 |

课程主线可按三份交付物练习：**HW1 做执行框架、HW2 做独立评分、期末项目做基线对比和失败分析**。官方还要求期中原型和期末代码都有可运行的 README；期末复现评分会依照 README 跑一个实例，不会重跑整套评测。[项目要求](https://cs329z.stanford.edu/project.html)

## 核心机制与流程总览

| 建议学习次序 | 可交验的产物 |
|---|---|
| 基础组件：模型、检索、工具接口 | 一条简单基线，以及工具输入和状态输出契约 |
| 运行框架：工作流、智能体循环、记忆与多智能体 | HW1 从流水线过渡到手写运行框架；再用 Lecture 5 比较 DSPy 组件、LangGraph 状态转移和 Temporal 活动 |
| 评测与优化：数据选择、评估器、轨迹检查 | 用请求、环境、停止条件、评分器四元组写一项任务；HW2 先验证参考解能通过同一评分器，再记录多次试验的差异 |
| 权限与验证：安全课、期末项目 | 先定义允许的动作与失败行为，再提交基线对比、错误分析和可复现入口 |

```mermaid
flowchart LR
  A["明确任务、环境和验收条件"] --> B["建立检索或固定工作流基线"]
  B --> C{"下一步是否依赖工具反馈"}
  C -->|否| D["保留明确的固定步骤"]
  C -->|是| E["在限定工具和预算中循环"]
  D --> F["运行独立评测并记录轨迹"]
  E --> F
  F --> G["分析错误、成本和终态"]
  G --> H["修订系统与测试，保留回退"]
  H --> F
```

这是按课程材料归纳的学习流程，并非每次作业的唯一解法。

## 源码运行时序图

下图只对应 Lecture 5 Notebook 的 LangGraph 条件工作流与 TinyCal，不把 Temporal、DSPy 或尚待实现的作业拼成一条链。

```mermaid
sequenceDiagram
  autonumber
  participant N as "lecture5.ipynb"
  participant G as "CalendarState 状态图"
  participant L as "语言模型调用"
  participant S as "TinyCal SDK"
  participant H as "localhost HTTP Handler"
  participant J as "本地 events.json"
  N->>S: ensure_server
  N->>G: 输入示例邮件
  G->>L: extract_node 提取结构化字段
  L-->>G: details
  alt 标题、日期和开始时间存在
    G->>L: pick_emoji_node 选择标记
    L-->>G: emoji
    G->>S: add_to_calendar_node 调用 add_event
    S->>H: POST /api/events
    H->>J: 校验后写事件
    H-->>S: JSON 事件
    S-->>G: 返回结果
    G-->>N: 更新状态
  else 缺少必填字段
    G-->>N: END，不写日历
  end
```

上一轮入库用公开 SDK 和本地服务验证了 7 项读写与错误处理；没有运行 Notebook 模型调用或外部日历。

## 工程实践

先用虚构工单做 5–10 条可重放样本，包含成功、信息不足、超时、重复请求和应拒绝的输入。为工具写清参数和副作用，给每次试验记录模型、版本和预算，评分优先检查最终环境状态。迁移到机器人任务时，日历案例只提供编排与评测思路；真机另需状态检查、权限、急停与独立控制保护。

### 迁移到机器人平台 SDK：先做一条闭环验收

用纯仿真的桌面抓放做练习。固定同一个初始快照，让固定脚本和智能体分别执行一次正常任务、一次目标不可达任务、一次重复请求。评测记录至少包含：

| 四元组 | 一个可落地的写法 |
|---|---|
| 请求 | 把蓝色方块放进指定托盘。 |
| 环境 | 固定仿真版本、初始快照和工具权限。 |
| 停止条件 | 成功、超时或执行端拒绝；任务结束后不继续调用动作。 |
| 评分器 | 读仿真终态判断物体是否留在托盘内；超时、拒绝、重复执行分开记录，不靠模型自报。 |

每个请求保留工具输入、执行回执和终态；在不同种子和留出任务复测后，再比较方案。这个例子是本站对课程四元组的迁移建议，不是课程原有机器人实验。

## 局限与风险

- 学期课表为动态页面。公开第一讲与课表上已有的播放链接可以使用，不等于全部录像均公开。
- 两个作业仓库是起步材料。HW1 的 adapter 留空是作业设计，不能把它当可直接部署的成品；HW2 的示例也不代表评测已完成。
- Lecture 5 的完整演示涉及外部模型和额外依赖。上一轮实测未调用 provider、未运行 Temporal 或 Harbor；本次只复核课程原文，没有重跑示例；不以 TinyCal 的通过结果证明整个系统可靠。

## 关联页面

- [机器人智能体运行框架](../methods/robot-agent-harness.md)
- [智能体工具接口](../methods/agent-tool-use-interface.md)
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)
- [Agent 工程小书](./little-book-agent-engineering.md)
- [Stanford CS146S：现代软件开发者](./cs146s-modern-software-developer.md)
- [具身评测基准选型闭环（知识链汇总）](../overview/hub-embodied-eval-benchmark.md)：边界对照——本课程聚焦工具调用、轨迹评分与权限限制等通用 AI 智能体工程，迁移至机器人闭环评测还需补齐物理执行、仿真保真度与 sim↔real 校准。

## 参考来源

- [Stanford CS 329Z 官方课程核对](../../sources/courses/cs329z-engineering-ai-agents.md)
- [公开示例与作业代码核对](../../sources/repos/cs329z-course-code.md)

## 推荐继续阅读

- [Stanford CS 329Z 项目成功条件与可复现性要求](https://cs329z.stanford.edu/project.html)
- [课程首页与各课次材料](https://cs329z.stanford.edu/)
- [学生论文短讲](https://cs329z.stanford.edu/paper-videos.html)：选看记忆、Harness 和评测专题。这是学生讲解，不是作者原文。
