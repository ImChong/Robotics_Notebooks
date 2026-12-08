---
type: entity
title: "RESET: One Demonstration, One Verified World, Self-Improved Skills Across Embodiments · 从一次示范构建可核查世界并迁移技能"
tags: [paper, robot-learning, real2sim, sim2real, cross-embodiment, cuhk, cuhk-sz, nankai, hkust]
institutions: [cuhk, cuhk-sz, nankai, hkust]
status: complete
updated: 2026-12-08
project_id: reset-2611-31894
arxiv: "2611.31894"
project: https://zainzh.github.io/RESET/
code: https://github.com/ZainZh/RESET
summary: "RESET 用单次成功示范重建环境、固定成功条件并核查仿真，再根据节点失败改写技能；复用的是世界与评分标准，而非强制照搬源机器人动作。"
original:
  - ../../sources/papers/reset-arxiv-2611-31894.md
sources:
  - ../../sources/papers/reset-arxiv-2611-31894.md
  - ../../sources/sites/reset-2611-31894.md
  - ../../sources/repos/zainzh-reset.md
related:
  - ./paper-bennufork.md
  - ./paper-reskill-residual-skill-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ../tasks/bimanual-manipulation.md
---

# RESET: One Demonstration, One Verified World, Self-Improved Skills Across Embodiments · 一次示范、可核查世界与跨本体技能

## 一句话定义

每个任务只用一条源机器人示范来搭建、核查和定义仿真任务，再让编码智能体练出可直接执行的技能代码；换机器人时保留任务世界与评分条件，必要时重新写控制器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RGB-D | Red, Green, Blue and Depth | 实景几何输入 |
| IoU | Intersection over Union | 渲染轮廓与示范物体掩码的重合度 |
| RSI | Recursive Self-Improvement | 这里迭代的是任务图和技能程序，不是基础模型权重 |

## 为什么重要

[编码智能体的验证闭环](../methods/coding-agent-verification-loops.md)通常假设已经有可复位环境和评分器。RESET 将两者建立在真实示范上，并将评分器从候选程序中隔离。对[双臂操作](../tasks/bimanual-manipulation.md)而言，这使不同机构或夹具可以使用相同任务目标，而不必复制源本体轨迹。

## 核心机制

首帧 RGB-D 提供场景，末态提供几何成功条件，人逐任务确认一次；已知成功的轨迹用于开环接触回放并对照渲染轮廓。Examine 是筛查，不辨识质量或摩擦；研究另通过随机化覆盖部分不确定性。诊断、采纳和盲测分别使用 DEV 0–19、DEV 20–39 与 TEST 0–49。编码智能体看节点失败原因改写技能，评分器保持只读；部署时冻结代码，无运行时 LLM 调用，不等于无需视觉感知。

```mermaid
flowchart LR
  demo["每任务一条成功示范"] --> rebuild["Rebuild：建世界并固定几何评分条件"]
  rebuild --> examine["Examine：接触回放与轮廓对照"]
  examine --> improve["Self-improve：节点失败、修订、留出采纳"]
  improve --> run["Execute：冻结程序上真机"]
  examine --> transfer["Transfer：共享世界与评分条件"]
  transfer --> improve
```

## 源码运行时序图

以下是公开仿真评测的 Franka 分支，不是开发流水线或真机运行时。

```mermaid
sequenceDiagram
  participant CLI as eval.py run_cell
  participant Runner as Franka runner.py
  participant Env as MuJoCo world 与 IO facade
  participant Ctrl as 冻结 controller.py
  participant Sc as 独立 scorer
  CLI->>Runner: TEST 布局文件及指定种子
  Runner->>Runner: 固定程序快照并启动逐种子子进程
  Runner->>Env: 创建世界并按布局复位
  Runner->>Ctrl: load_controller 后调用 run
  Ctrl->>Env: 读取观测和执行技能
  Runner->>Sc: 执行后评分并检查失败/无效物理
  Runner-->>CLI: 写入逐回合 verdict
  CLI->>CLI: collect 汇总成功数
```

## 工程实践

[发布快照](../../sources/repos/zainzh-reset.md)包含 32 个冻结策略、MuJoCo 世界、布局和评分实现；未发布原始示范、完整开发智能体流水线或真机接口。G1 与其余平台的官方环境分别钉住 MuJoCo 3.3.7 和 3.2.3；SAM3 检查点需按上游条件另取。本次运行了 CPU 帮助、参考表和聚合检查，没有运行仿真或硬件。

## 方法、评测与对比

- **仿真：** 源平台八任务各 50 个盲测布局，97.0%，对一次生成代码 26.8%、逐任务微调 π0.5 30.8%、Diffusion Policy 49.8%。后两者都使用每任务 100 条仿真轨迹；比较不控制开发算力。
- **真机：** xTrainer 73/80，双臂 Franka 76/80，ARX LIFT2 61/80，Unitree G1 13/40，合计 223/280（约 80%）。后三台没有目标本体示范，却仍需在共同世界内开发/练习；G1 只跑 4 项，同 4 项仿真为 84%，真机约 33%。每回合的初始物体由人摆放，执行中无介入不等于自动复位。
- **消融：** Examine 识别了 16 个使控制器失效的几何缺陷中的 13 个；单次示范未辨识质量和摩擦。三倍重量的抽屉仍未解决。Franka 多数技能函数可复用，而 G1 多数重新编写，不能把「无新示范」理解为「无适配」。

## 结论

让示范约束仿真与评分，比把示范直接当动作脚本更便于迁移；验证通过只是对已测试接触与布局的证据。与 [BennuFork](./paper-bennufork.md) 的互补点在于：RESET 研究仿真世界和评分怎样成立，BennuFork 研究既有评测环境中的控制器怎样通过并行分支改进。

## 局限与风险

G1 的仿真固定下身，真机控制器会因手臂运动移动机身；差异足以让仿真结果高估真机。论文没有验证布料、抛掷或任意新任务；仿真核查与只读评分器不保证没有漏报或奖励误用。

## 关联页面

- [BennuFork](./paper-bennufork.md) · [ReSkill](./paper-reskill-residual-skill-policies.md) · [RSI 纵深路线：打分器与验证锚](../../roadmap/depth-rsi.md)

## 参考来源

- [论文 v3 归档](../../sources/papers/reset-arxiv-2611-31894.md) · [项目页](../../sources/sites/reset-2611-31894.md) · [仿真源码快照](../../sources/repos/zainzh-reset.md)

## 推荐继续阅读

- [RESET 项目演示及代码入口](https://zainzh.github.io/RESET/)
