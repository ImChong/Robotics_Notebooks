---
type: entity
project_id: agencode
arxiv: "2612.20951"
project: https://agencodeweb.github.io/
code: https://github.com/Panda-Shawn/AGenCode
tags: [paper, agentic-robotics, dexterous-manipulation, humanoid]
status: complete
updated: 2026-12-18
summary: "编程智能体在训练仿真中反复修订非神经闭环策略，冻结代码和参数后，在隔离的留出实例上评估。"
original: ../../sources/papers/agencode-arxiv-2612-20951.md
sources:
  - ../../sources/papers/agencode-arxiv-2612-20951.md
  - ../../sources/repos/agencode.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
---

# AGenCode：由智能体合成低层闭环策略 | AGenCode: Agents Synthesize Generalizable Low-Level Code Policies for Dexterous Manipulation and Humanoid Control

## 一句话定义

语言模型在开发阶段写控制程序、看仿真结果、再修代码；评估时冻结程序，程序直接读观测并给出动作，不在控制环里询问语言模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| VLM | Vision-Language Model | 开发阶段的编程智能体 |
| PPO | Proximal Policy Optimization | 抓取与举升的神经闭环对照 |
| MPC | Model Predictive Control | 人形策略在仿真中滚动预测 |
| MPKPE | Mean Per-Keybody Position Error | 平均关键身体点位置误差 |

## 为什么重要

它把编程智能体的预算与机器人执行的成本拆开，也让人可以检查最终控制逻辑。公平比较仍取决于观测、动作和信息权限是否一致。

## 核心机制

任务包先固定资产、训练实例、观测动作契约、频率和指标。智能体在训练集内生成并迭代候选；指标停滞或预算用完后冻结代码与参数，独立运行留出评测。抓取案例依据场景几何和手状态规划，再用闭环阶段推进；人形案例则使用完整仿真状态做在线 MPC，信息条件不同。

```mermaid
flowchart LR
    T["只读任务包与训练实例"] --> A["编程智能体生成代码"]
    A --> S["仿真运行与失效分析"]
    S --> A
    S --> F["冻结代码和参数"]
    F --> H["独立留出评测"]
```

## 评测与证据

| 口径 | 作者报告 |
|---|---|
| XHand 仿真抓取，18,200 留出实例 | 98.95%，闭环 PPO 96.92%；开放环 TROGrasp++ 协议不同 |
| 双臂仿真举升，10,140 留出实例 | 97.19%，PPO 79.42% |
| Allegro 手内旋转，4,096 留出实例 | 94.4%，HORA 68.4%；平均旋转量较低，平均力矩较高 |
| G1 仿真 | 跟踪 100%，搬箱 71%，不是与神经基线匹配接口的比较 |
| xArm7–XHand 真机 | 50 个物体中 48 个在最多三次内抓取成功，不是单次试验成功率；双臂和 LEAP 手内旋转是演示 |

## 与其他工作对比

在同观测与同训练实例的闭环协议下，AGenCode 冻结的非神经代码策略在 XHand 灵巧抓取（18,200 留出实例）达到 98.95% 成功率，高于闭环 PPO（96.92%；开环 TROGrasp++ 为 84.74%，协议不同不直接排序）；在双臂举升（10,140 留出实例）达到 97.19%，高于闭环 PPO（79.42%）；在 Allegro 手内旋转（4,096 留出实例）达到 94.4% 成功率，高于 HORA Stage-1 冻结策略（68.4%），但平均旋转角度更低且平均力矩更高。相比端到端神经策略，AGenCode 将试错开销转移到开发阶段的编程智能体，换取评估期可读、可审计的确定性控制代码，但仍依赖任务包契约与感知前端（如真机抓取使用 SAM 2 分割）。

## 结论

冻结的可读代码可以成为低层策略，但可运行性由实际观测和计算预算决定。

- 神经网络不在冻结策略里，不表示整个感知链无神经网络；真机抓取用 SAM 2 分割。
- 留出实例不得参与迭代、停止条件或策略选取。
- 部署前剔除仿真特权输入并重新比较时延和闭环指标，不把 G1 仿真结果外推到真机。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant E as 抓取 evaluate.py
    participant S as Isaac 仿真评估
    participant W as policy_worker.py
    participant P as 冻结控制器
    E->>S: evaluate_native 选择 split 和场景索引
    loop 评估步
        S->>W: 传入当前观测
        W->>P: controller.act
        P-->>S: 经 worker 返回关节目标及阶段
    end
```

## 工程实践

先选一个抓取场景验证固定策略的输入、输出和评测口径；运行前需备妥场景数据与对应仿真环境。本次只检查论文和源文件。

## 局限与风险

公开实现不含原始开发日志与全部数据；未在当前提交确认独立双臂举升任务包。人形 MPC 依赖仿真完整状态与在线预测，不能直接部署到实机。

## 关联页面

- [智能体操作策略](../methods/agentic-manipulation-policies.md)。
- [编程智能体验证闭环](../methods/coding-agent-verification-loops.md)。
- [Agentic Robotics 纵深](../../roadmap/depth-agentic-robotics.md)。

## 参考来源

- [论文全文核对](../../sources/papers/agencode-arxiv-2612-20951.md) · [源码归档](../../sources/repos/agencode.md)。

## 推荐继续阅读

- [项目页](https://agencodeweb.github.io/) · [官方实现](https://github.com/Panda-Shawn/AGenCode)。
