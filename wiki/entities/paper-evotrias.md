---
type: entity
project_id: evotrias
arxiv: "2611.15309"
project: https://evotrias.github.io/
code: https://github.com/openJiuwen-ai/FAST-Evolve
tags: [paper, agents, ai-auto-research, evolutionary-algorithms, open-source, huawei]
status: complete
updated: 2026-12-13
related:
  - ../methods/genetic-programming.md
  - ../methods/ai-benchmark-evaluation.md
  - ../concepts/ai-auto-research.md
  - ../concepts/recursive-self-improvement.md
sources:
  - ../../sources/papers/evotrias-arxiv-2611-15309.md
  - ../../sources/sites/evotrias-project.md
  - ../../sources/repos/fast-evolve.md
original:
  - ../../sources/papers/evotrias-arxiv-2611-15309.md
summary: "EvoTrias 将跨轮搜索调度、候选程序构造、有效性与适应度判定分给三个角色；FAST-Evolve 是其开源工具链。论文 v2 在指定数学任务预算下较 CORAL-4 的平均 token 计价成本约低 64%。"
---

# Where Autonomy Belongs: A Separation of Powers for Agentic Program Evolution · EvoTrias：程序进化中的自主权分工

## 一句话定义

EvoTrias 把跨轮搜索管理、候选程序构造、有效性和适应度判定分给三个不同的角色。FAST-Evolve 是公开工具链名称，当前通过其中的 EvoTrias 实现程序进化；GitHub 与 AtomGit 是同一项目的发布入口，不另建重复节点。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| LLM | Large Language Model | 支持编码智能体构造候选程序的语言模型 |
| MCP | Model Context Protocol | 公开实现用于向宿主暴露进化控制接口 |
| CP-SAT | Constraint Programming and SAT | 论文工业案例所用的 OR-Tools 求解器 |

## 为什么重要

让写代码的人也决定哪些结果算成功，会混淆“找到更好的程序”和“得到更高的评测分数”。EvoTrias 把写程序的自由保留给编码智能体，但让跨轮排程和最终评分由不同角色完成。对机器人仿真实验的启发是：可优化的控制程序与固定验收协议应分别管理；论文未评测机器人策略或真机。

## 核心原理

- **结构化治理：** 根据已记录的候选结果分配预算与方向，选择下一轮的父候选或参考候选。
- **开放提案：** 编码智能体在当前任务约束内构造候选程序；它不掌管跨轮的全部搜索状态。
- **受保护判定：** 独立评测器检查产物并返回适应度。主实验采用评测实现不向提案者开放的设置；这是一种评测边界，不是通用安全保证。

```mermaid
flowchart LR
    G["治理：选择方向与预算"] --> P["提案：构造候选程序"]
    P --> J["判定：有效性与适应度"]
    J --> G
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant A as Claude Code 宿主
    participant M as EvoTrias MCP
    participant C as 进化控制器
    participant H as Claude 调度钩子
    participant S as 任务调度器
    A->>M: 请求父候选与参考候选
    M->>C: 获取当前任务的选择结果
    C-->>A: 返回供任务使用的候选信息
    Note over A,C: 候选由任务评测器检查并写出验证结果
    A->>M: record_attempt 提交验证结果引用
    M->>C: 读取结果并登记尝试
    A->>H: 执行者退出
    H->>S: 依据已记录尝试标记任务完成或失败
```

按 [固定源码快照](https://github.com/openJiuwen-ai/FAST-Evolve/tree/8a5842bd6ba5255a684a8dd3fa7f9f6a814d14ba) 的 MCP 接口与 Claude 钩子静态核对。图展示任务生命周期，不把记录结果等同于执行评测，也不把 Claude 钩子的实现外推到其他宿主。

## 工程实践

| 项目 | 核查结果 |
| --- | --- |
| 机构 | 华为 Taylor Lab、上海财经大学（论文署名） |
| 开放材料 | Apache-2.0 源码、文档和示例；README 给出 Circle Packing 示例 |
| 依赖 | Python 3.11+；另需相应宿主与模型服务，代码开放不等于模型或服务开放 |
| 实测范围 | 静态阅读论文与源码；未运行示例或复现实验 |

## 论文结果与局限


- **成本（§6.2，图 6）：** 七个 Math 任务、GLM-5.2、完整 50 轮下，作者按 token 计价的平均成本为 41.37 美元，CORAL-4 为 115.10 美元，约低 64%。三种控制器主导基线成本更低；这个数字既不是所有任务上的原始 token 降幅，也不是普遍省钱比例。
- **工业案例（§6.1，图 5）：** 以未修改的 OR-Tools CP-SAT 为基线，全部 300 个实例与 60 实例子集分别提升 13.2% 和 16.9%；后者不能当作全量结果。
- **留出对照（§6.4，表 4）：** 在 Signal Processing 上，EvoTrias 可见评测时原始得分 0.803、分布外留出 0.721；受保护时分别为 0.733 和 0.741。这是三次运行均值，不代表所有任务。
- **局限：** 提案质量依赖底座与宿主；论文区分内部适应度与原始指标。受保护评测不替代新的留出测试或独立复核。

## 对比

控制器主导方案更省 token 计价成本；EvoTrias 的比较优势是给提案者更多构造空间，同时避免像 CORAL-4 那样让四个顶层智能体各自维护搜索。

## 结论

最可复用的设计是把候选构造交给智能体，同时把预算和验收留给独立组件。

- 比较成本时固定任务、底座和预算，并同时报告结果质量。
- 全量与子集分别报告，保留原始指标的方向和单位。
- 将调度、候选登记与独立验证分别观测，不把论文结果当作机器人性能证明。

## 关联页面

- [遗传编程](../methods/genetic-programming.md)：都用适应度选候选，但 EvoTrias 由编码智能体生成候选而非只用预定义变异算子。
- [AI 基准评测](../methods/ai-benchmark-evaluation.md)：区分搜索期间的评测反馈与留出评测。

- [AI 自主研究](../concepts/ai-auto-research.md)
- [递归自我改进](../concepts/recursive-self-improvement.md)

## 推荐继续阅读

- [论文正文 §4–6](https://arxiv.org/html/2611.15309v2)
- [FAST-Evolve 官方文档与代码](https://github.com/openJiuwen-ai/FAST-Evolve)

## 参考来源

- [arXiv v2 核对记录](../../sources/papers/evotrias-arxiv-2611-15309.md)
- [项目页归档](../../sources/sites/evotrias-project.md)
- [官方源码归档](../../sources/repos/fast-evolve.md)
