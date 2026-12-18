---
type: entity
project_id: robotouch
arxiv: "2612.24575"
project: https://yanglei18.github.io/RoboTouch-Project/
code: https://github.com/yanglei18/RoboTouch
tags: [paper, robotics, robot-learning]
status: complete
updated: 2026-12-18
original:
  - ../../sources/papers/robotouch-arxiv-2612-24575.md
sources:
  - ../../sources/papers/robotouch-arxiv-2612-24575.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/tactile-impedance-control.md
summary: "在物理任务不变的条件下，将触觉观测故障注入闭环策略。"
---

# RoboTouch：视觉触觉操作的观测故障基准 | RoboTouch: Benchmarking the Robustness of Visuo-Tactile Manipulation under Tactile Observation Failures

## 一句话定义

在物理任务不变的条件下，将触觉观测故障注入闭环策略。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| VT | Visuo-Tactile | 视觉触觉融合 |
| RGB | Red Green Blue | 图像三通道 |
| API | Application Programming Interface | 评测与策略适配接口 |

## 为什么重要

正常触觉提高成绩，并不代表磨损、延迟、丢帧或通道错配时仍然可靠。

## 核心机制

用可用性、保真度、时间完整性和上下文一致性四类组织 14 种故障，只改策略接收的触觉流，保留视觉及物理环境。用配对条件区分正常触觉、故障触觉及无触觉。

附录 A 区分覆盖与可比性：29 个模型—任务配对，每个配对以相同初始种子做正常与 14 个故障条件、各 100 回合，406 只计故障条件。四种模型真正共有的是五项任务。每类故障只采用一个强度，不代表故障在真实部署的发生概率。

```mermaid
flowchart LR
    A["固定任务与条件"] --> B["读取仿真观测"] --> C["仅对触觉注入故障"] --> D["策略预测并执行"] --> E["统计闭环成败"]
```

## 实验与评测

8 项操作、4 类模型、406 个模型／任务／故障条件。作者报告平均成功率相对下降 8.5%–41.2%，故障下两类模型低于各自无触觉基线；这里不是下降 8.5–41.2 个百分点。

## 与其他工作对比

与现有视觉触觉操作基准（Table 1）相比，VTDexManip（6 项任务、仿真二值力传感、仅 1 种噪声）、ManiFeel（9 项任务、GelSight R1.5）、UniVTAC（8 项任务、GelSight Mini）与 SoftVTBench（40 项任务、GelSight Mini）均在理想触觉或单一噪声下评测；RoboTouch（8 项任务、GelSight Mini）则是首个专注触觉观测鲁棒性的闭环基准，系统覆盖可用性、保真度、时间完整性与上下文一致性四维共 14 类故障，并通过配对条件将故障表现与无触觉基线直接对照。

## 工程实践

官方仓默认提供评测框架和适配示例，接入自己的策略时跟踪原始帧、交付帧和动作时戳；完整任务的资产和 Isaac Sim 环境需按作者说明准备。


```mermaid
sequenceDiagram
    participant S as 仿真任务
    participant R as 评测运行器
    participant P as 策略适配器
    S-->>R: 原始图像、触觉和状态
    R->>R: 应用当前触觉故障
    R->>P: predict（变换后观测）
    P-->>R: 动作目标
    R->>S: 执行动作
    S-->>R: 下一帧与任务状态
    R->>R: 累计结果并复位下一试验
```

## 局限与风险

观测注入模拟的是预先定义的故障，不等同于真实传感器寿命、全硬件链路或真实工作站故障验收。

## 结论

在物理任务不变的条件下，将触觉观测故障注入闭环策略。 选型时以论文给定的任务、协议与证据范围为准。

## 关联页面

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)
- [tactile-impedance-control](../methods/tactile-impedance-control.md)

## 参考来源

- [原文与核查记录](../../sources/papers/robotouch-arxiv-2612-24575.md)
- [arXiv v1](https://arxiv.org/abs/2612.24575v1) · [PDF](https://arxiv.org/pdf/2612.24575v1) · [作者项目页](https://yanglei18.github.io/RoboTouch-Project/) · [官方仓库](https://github.com/yanglei18/RoboTouch)

## 推荐继续阅读

- [embodied-agent-benchmarking](../methods/embodied-agent-benchmarking.md)：对照如何设计或选择实验。
- [tactile-impedance-control](../methods/tactile-impedance-control.md)：对照方法的邻近技术。
