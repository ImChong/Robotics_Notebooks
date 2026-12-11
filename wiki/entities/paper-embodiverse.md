---
type: entity
project_id: embodiverse
tags: [paper, benchmark, simulation, embodied-ai]
status: complete
updated: 2026-12-10
arxiv: "2612.04362"
project: "https://embodiverse.github.io/"
code: "https://github.com/MirroS-Lab/EmbodiVerse"
summary: "以 143 种机器人形态、1,000 项仿真任务及部署扰动评测模型对陌生具身的适应能力。"
original: ../../sources/papers/embodiverse_arxiv_2612_04362.md
sources:
  - ../../sources/papers/embodiverse_arxiv_2612_04362.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/robot-policy-learning.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
---

# EmbodiVerse：面向开放世界机器人形态的通用物理智能评测 | EmbodiVerse: Benchmarking General Physical Intelligence for Open-World Embodiments

## 一句话定义

用跨机器人形态的实景来源仿真任务，测模型能否理解陌生的观测与控制接口、完成任务并应对部署扰动。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| MCP | Model Context Protocol | 智能体与仿真控制工具交互的接口 |
| USD | Universal Scene Description | 公布任务包中的场景资产格式 |
| VLA | Vision-Language-Action | 视觉语言动作策略 |

## 为什么重要

换了机器人，不只是同一条动作轨迹难以复用，可控部件、观测和约束也会变化。论文把形态广度、精细执行和遇到故障后的适应分开看，避免把一种机械臂上的成功率当作通用能力。

## 核心机制与流程

工程、交通、服务、农业及科学场景经重建、机构与物理参数配置、任务装配和人工验证进入仿真。每回合给指令与接口说明，智能体可以直接控制、在隔离环境运行控制代码，或调用策略。每次指定控制通道目标及仿真步数，未指定的通道保持此前目标。评估器逐步判断成功条件、任务定义的失败和仿真超时；资源指标与任务成功率另计。

```mermaid
flowchart LR
    A["实景任务与机器人形态"] --> B["重建资产并校验物理行为"]
    B --> C["包装控制接口、任务与验收条件"]
    C --> D["名义设置或受扰设置"]
    D --> E["智能体观察并选动作"]
    E --> F["仿真推进及验收"]
    F -->|未终止| E
    F -->|结束| G["任务成功与资源统计"]
```

## 工程实践

优先从固定版本的同一项基础任务开始，锁定机器人传感和控制列表及任务超时。单独记录控制步数、仿真时长、调用资源和异常终止，再比较是否能在发现异常后恢复。不要在本地回归中以正式远程榜单结果作替代。

### 源码运行时序图

**不适用**：官方入口 https://github.com/MirroS-Lab/EmbodiVerse 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 公开客户端运行时序

```mermaid
sequenceDiagram
    participant P as 用户策略
    participant R as SDK 策略循环
    participant S as LocalClient 或评测端
    participant E as 仿真任务
    R->>S: 获取回合初始观测
    S->>E: 读取任务与状态
    loop 每回合直到终止
        R->>P: 传入观测
        P-->>R: 返回动作
        R->>S: 提交动作
        S->>E: 推进仿真及任务验收
        S-->>R: 返回新状态和终止标记
    end
```

## 实验与评测

- 论文总库 1,000 项、143 种形态；名义实验是 **EmbodiVerse-100** 与 **EmbodiVerse-500** 两个子集。在 100 项中评测 10 个模型，GPT-6.2 Astra 47.0%、GPT-6.2 Sol 40.0%。不是在 1,000 项上取得的均值。
- **Disruptions** 是 12 项任务 × 10 种扰动设置（7 个单维和 3 个组合），每模型 120 个任务条件对，不含名义对照。扰动指配置缺失、传感器或执行器故障，不是重新采样 120 个任务。
- 公开 `v1.0.0` 的 EmbodiVerse-100 发布说明为 100 个 L1 基础任务场景。12/04 固定的主分支快照实际列出 98 个任务压缩包：两个任务暂撤调优。另有轻量客户端；不能把论文的 500 或 1,000 项标记为都可开箱下载。

## 与其他工作对比

[具身智能体基准评测](../methods/embodied-agent-benchmarking.md) 中很多基准固定几种机器人，把任务、环境泛化作为主要变量。这里还变化了执行主体及接口，建议把名义结果、受扰结果和接口改写成本分别比较。

## 结论

最有价值的是统一测试陌生硬件与配置、感知、执行层扰动；复现时先锁定子集和终止口径，再看失效模式和资源消耗。

## 局限与风险

论文仅在仿真中评测，模型推理期间物理时间暂停，个别复杂交互为启发式近似。因此高成功率不是实时控制保证、真机故障恢复凭据或安全认证。客户端的研究与评测条款也不自动覆盖第三方资产或商业使用。

## 关联页面

- [具身智能体基准评测](../methods/embodied-agent-benchmarking.md)
- [机器人策略学习](../methods/robot-policy-learning.md)
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)

## 参考来源

- [论文、公开客户端与数据归档](../../sources/papers/embodiverse_arxiv_2612_04362.md)
- [项目主页](https://embodiverse.github.io/) · [公开任务包](https://huggingface.co/datasets/MirroS-Lab/EmbodiVerse)

## 推荐继续阅读

- [本地与正式评测模式](https://github.com/MirroS-Lab/EmbodiVerse/tree/0eff261ccf58940190c3095da67f7d80d0ef7323/docs)
