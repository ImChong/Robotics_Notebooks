---
type: entity
project_id: humanoiddojo
tags: [paper, humanoid, benchmark, loco-manipulation, tactile, hitsz]
status: complete
updated: 2026-12-10
arxiv: "2612.11989"
project: "https://humanoiddojo.github.io/"
summary: "面向 Unitree G1 的工作流式全身移动操作测评，区分整任务成功与分阶段进度，附设五指、仿真触觉和实机协议。"
original: ../../sources/papers/humanoid_dojo_arxiv_2612_11989.md
sources:
  - ../../sources/papers/humanoid_dojo_arxiv_2612_11989.md
  - ../../sources/sites/humanoiddojo-project.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/embodied-agent-benchmarking.md
  - ./paper-locomanilab.md
  - ./paper-humanoid-world.md
  - ./robodojo.md
---

# HumanoidDojo：全身协调与长程移动操作基准 | HumanoidDojo: A Comprehensive Humanoid Loco-Manipulation Benchmark for Whole-Body Coordination and Long-Horizon Tasks

## 一句话定义

HumanoidDojo 在 Unitree G1 上用有阶段依赖的工作流测试腿、躯干和手的协同能力，将完整任务成功与中间进度分开统计。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| BLM / ELM / CLM | Basic / Extended / Coupled Loco-Manipulation | 基础、扩展、全身耦合三类难度 |
| SR | Success Rate | 完整任务成功率 |
| PS | Progress Score | 按难度和重要度加权的阶段进度分 |
| VLA / WAM | Vision-Language-Action / World-Action Model | 两类受测学习策略 |

## 为什么重要

有的工作流需要一只脚压住踏板，同时手在有限空间里投放物体；有的必须先装满篮子，才能提篮并推车。仅拼接孤立技能无法同样检验姿态承载和阶段依赖。这个基准将[人形移动操作](../tasks/loco-manipulation.md)的这些依赖写进[具身基准评测](../methods/embodied-agent-benchmarking.md)协议。

## 核心原理

- **Main**：公寓、办公室、商店、工业区共 40 项仿真任务，分 12 项基础、20 项扩展、8 项耦合，附录 A 列 129 个可评分阶段。**Dex** 用单手 20 DoF 的 Wuji v1 做四项新增灵巧任务；**Tac** 复用 Main 四项及 Dex 四项，引入仿真接触深度图，**不是**独立八种新工作流或真实触觉力测量。**Real** 另设四项实机任务，只有二元成功判据，不与仿真任务一一匹配。作者报告四设置共 2,800 条遥操作示范，Tac 部分复用示范。
- **仿真分工**：MuJoCo 负责物理和接触，将关节状态及物体位姿同步给 Isaac Sim 渲染，后者不另跑一套物理。学习策略以 SONIC 为低层基座；论文对智能体另描述视觉及执行反馈驱动的工具调用和逆运动学。
- **过程与终态**：仿真每策略每任务 20 回合。阶段按预设难度和重要度的乘积归一加权，每阶段最多得分一次，失败后也保留之前得分。完整成功还必须满足全部必选阶段、最终目标以及任务操作约束。

## 流程总览

```mermaid
flowchart LR
    A["选择 Main、Dex 或 Tac 任务"] --> B["策略读取视觉与本体状态"]
    B --> C["控制器执行，MuJoCo 推进物理"]
    C --> D["向 Isaac Sim 同步状态并渲染"]
    D --> B
    C --> E["核验阶段依赖与完成条件"]
    E --> F["分别统计进度分 PS 与完整成功 SR"]
    G["Real 独立真机任务"] --> H["仅按各任务成功判据报告"]
```

## 工程实践

跑基准前先固定本体、手型、任务 ID、阶段条件和预算，输出每回合 SR、各阶段布尔结果与 PS；长程任务可额外记录第一个没有通过的必要阶段。

### 源码运行时序图

**不适用**：官方入口 https://github.com/HumanoidDojo/HumanoidDojo-Benchmark 经核查仅包含项目静态主页或占位说明，未提供可独立运行的训练/推理代码入口。

## 实验与评测

| 协议 | 论文 v1 结果 | 读法 |
|---|---|---|
| Main（表 1–2） | Xiaomi-Robotics-1 最高 30.8% SR / 44.0 PS；六个学习模型平均 SR：基础 28.9%、扩展 18.4%、耦合 3.6% | 40 项仿真；不同难度对应不同任务，不是单任务逐档加扰 |
| 阶段诊断（图 9） | 四项耦合任务中，480 回合有 201 次过第一阶段，只有 14 次到最后阶段 | 样本是四项任务，不代表全部耦合任务 |
| Dex / Tac（表 4–5） | 无触觉 Dex 上 XR-1 31.3% SR；加入触觉后六个模型平均 SR 在 Dex3-1 任务 8.1% → 9.6%，在 Wuji 任务 17.9% → 11.9% | 两手的测试任务不同；不是实物触觉传感器效果 |
| Real（表 6） | π0.5、Xiaomi-Robotics-1、XR-1 各 20% 平均 SR，并列但成功的任务不同 | 4 项独立实机任务；人工复位和安全监督，不支持匹配 sim↔real 排名结论 |

## 与其他工作对比

[LocoManiLab](./paper-locomanilab.md)侧重在统一任务集里拆开策略与控制器，并有三项匹配 sim↔real 对照；HumanoidDojo 更适合查依赖阶段为何断链，并拆出五指和仿真触觉设置。[RoboDojo](./robodojo.md)是不同基准，不能混记任务或榜单。

## 结论

**用它诊断“在哪一步断掉”，不要把阶段进度当成已完成率。**

1. 对照同时报告 SR 与 PS，把成功回合才计的模拟控制时长另列，不当成真实耗时。
2. 比较触觉时固定手型与任务集合，把仿真接触图和真机传感区分开。
3. 真机赛道记录复位和监督，独立报告，不以四个不同任务校准仿真排名。
4. 复现前核对官方仓库、资产和示范的可下载状态；已有论文和文档不证明源码可获取。

## 局限与风险

公开项目页、文档和论文可访问，但匿名探测未确认代码与数据开放。本文只绘制论文章节给出的评测逻辑，不将文档流程冒充源码时序，未运行模拟或真机。主协议集中在 G1，不外推到不同机体、多房间或无监督现场部署。

## 关联页面

- [AWKN-Mark](./paper-awkn-mark.md) — 阶段完成与自动切换指令；独立于全自主规划能力。

- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：按任务成功率和阶段进度定位；真机套件不用于配对排名校准。
- [具身模型测评纵深路线](../../roadmap/depth-embodied-eval.md)
- [LocoManiLab](./paper-locomanilab.md) · [Humanoid World](./paper-humanoid-world.md)

## 参考来源

- [论文原文核对归档](../../sources/papers/humanoid_dojo_arxiv_2612_11989.md)
- [官方项目与开放状态](../../sources/sites/humanoiddojo-project.md)

## 推荐继续阅读

- [人形移动操作](../tasks/loco-manipulation.md) · [具身智能体评测设计](../methods/embodied-agent-benchmarking.md)
