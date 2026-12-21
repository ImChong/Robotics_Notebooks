---
type: entity
project_id: agccd
arxiv: "2612.23116"
project: https://agentic-design.github.io/
institution: UC Berkeley
tags: [paper, gripper, manipulation, agentic-robotics, sim2real]
status: complete
updated: 2026-12-20
summary: "AGCCD 用中间机械事件和仿真失败轨迹协同设计单执行器欠驱动夹爪与闭环技能图，六项仿真任务平均成功率 83%，另见干燥台面真机演示。"
original:
  - ../../sources/papers/agccd_arxiv_2612_23116.md
sources:
  - ../../sources/papers/agccd_arxiv_2612_23116.md
related:
  - ./paper-gap-graph-as-policy.md
  - ./robosimstudio.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/sim2real-transfer-workflow.md
  - ../tasks/manipulation.md
---

# AGCCD：用失败追踪协同设计夹爪与控制器 / Agentic Gripper and Controller Co-Design with Causal Failure Tracing

## 一句话定义

把一个平行夹爪的开合行程变成任务所需的多阶段运动，同时生成闭环控制图；仿真失败时按最早未达成的机械事件定位究竟该改机构、控制、策略还是观测条件。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| AGCCD | Agentic Gripper and Controller Co-Design | 智能体协同设计夹爪附件与控制程序 |
| CAD | Computer-Aided Design | 检查仿真部件能否对应可装配的实物 |
| FEA | Finite Element Analysis | 估算正常任务和卡死工况下的应力与变形 |
| GaP | Graph-as-Policy | 由技能节点和带条件的边构成控制器 |

## 为什么重要

在有限传感和执行器数量下，硬件可以承担一部分控制工作。例如水槽取物仿真中，夹到物体不代表收回时握得住；把「收回阶段不断开夹持」交给机构保持，和增加控制重试，是两类不同改法。只记录任务成功或失败，无法识别该选哪种。

## 核心原理

1. 输入自然语言任务、物体和环境几何、初始物体配置分布与成功条件。机械臂、夹爪基座、环境和传感配置固定，夹爪附件不增加执行器。
2. 先写分阶段运动程序，每段包含机械臂动作、夹爪行程、目标传力和接触事件。28 种参数化机构与 CAD 零件库提供选件；运动约束、干涉、装配可达性和结构强度分别检查。
3. 控制侧用 [GaP](./paper-gap-graph-as-policy.md) 将动作、观测和恢复写成有向图。接触段主要读关节状态、夹爪位移和电机负载。LLM 用来设计和修改，不参与运行时控制回路。
4. [RoboSimStudio](./robosimstudio.md) 提供仿真设计工作流，文中六项任务明确用 MuJoCo。最早失败事件用于提出假说，再做针对性修改与重复仿真；不可观测状态不能用仿真特权数据代填。

```mermaid
flowchart LR
    A["任务、物体几何与成功条件"] --> B["运动程序：各阶段运动、力与接触"]
    B --> C["生成夹爪机构和闭环技能图"]
    C --> D["验证运动、装配与强度并仿真"]
    D --> E{"阶段条件是否满足"}
    E -->|否| F["追踪首个异常：机构、控制、策略或观测"]
    F --> B
    E -->|是| G["在留出场景评估成功率与节拍"]
```

## 实验、对比与边界

- **仿真：** 取卡片、开盖、带钥匙的锁具操作、破壳、拔网线、水槽取物六项，每项 40 个未用于设计的初始放置。作者报告平均成功率 **83%**。原装夹爪仅在拔网线有成功，AGCCD 在该项每小时成功次数提高 **446%**。这不是六项平均提速，也不是只统计成功轨迹耗时。
- **结构：** FEA 指导修改后的峰值应力下降 **56%–96%，中位数 91%**；取物机构在卡死工况下仍比 PLA 强度上限高 **13%**。仿真成功不等于设计通过所有强度检查。
- **真机：** 作者制造了取物机构，并在干燥桌面验证伸展、抓取和收回；没有给出六任务真机指标、真水槽试验或真机吞吐统计。预印本把更全面的协同对照、故障诊断消融与制造成本统计列为后续工作。

## 工程实践

把[智能体操作策略](../methods/agentic-manipulation-policies.md)的每个阶段拆成可观察的验收项，再走[仿真到真机](../methods/sim2real-transfer-workflow.md)复核。先在同一机构和相同初始条件下验证单因素改动，记录失败耗时；对正常运行、机构卡死与材料变化分别验证，别用一段成功视频替代准入与安全裕量。

## 局限与风险

官方工具包注明 AGCCD 尚未公开实现，公开的 GaP 和 RoboSimStudio 不含本文专用协同设计模块；因此不附推测的 AGCCD 源码时序图，也不把设计验算当现场认证。

## 结论

最值得复用的是「把首个失败的接触事件和选定的机械/控制改动对应起来」，而不是把单个任务的拔线吞吐当作通用协同设计收益。

## 关联页面

- [机器人操作](../tasks/manipulation.md)：比较本体、末端机构和控制的能力边界。
- [GaP](./paper-gap-graph-as-policy.md)：控制程序如何拆成可验证、可修改的技能节点。
- [RoboSimStudio](./robosimstudio.md)：仿真交互、证据采集与工具范围。

## 参考来源

- [论文与核读记录](../../sources/papers/agccd_arxiv_2612_23116.md)

## 推荐继续阅读

- [作者项目页：对比仿真与干燥桌面演示](https://agentic-design.github.io/)
