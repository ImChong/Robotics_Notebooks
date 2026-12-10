---
type: entity
title: "BennuFork｜开发时并行试错，部署时执行冻结技能"
project_id: bennufork-2612-07080
arxiv: "2612.07080"
project: https://embodion.github.io/BennuFork/
code: https://github.com/Embodion/BennuFork
tags: [paper, robot-learning, code-as-policy, bimanual, sim2real, simulation]
status: complete
updated: 2026-12-08
original:
  - ../../sources/papers/bennufork-2612.07080.md
  - ../../sources/repos/embodion-bennufork.md
sources:
  - ../../sources/papers/bennufork-2612.07080.md
  - ../../sources/repos/embodion-bennufork.md
related:
  - ./robodojo.md
  - ../methods/agentic-manipulation-policies.md
  - ../methods/coding-agent-verification-loops.md
  - ../tasks/bimanual-manipulation.md
summary: "BennuFork 让多个编码智能体在开发期探索控制器，按预先固定的成对门槛合并候选；发布冻结的闭环技能与 RoboDojo 评测适配器，部署时不调用 LLM/VLM。"
---

# BennuFork: Scaling Agent Forks at Development Time for LLM-Free Robot Policies｜开发时并行试错，部署时执行冻结技能

## 一句话定义

BennuFork 把大模型的计算花在写和验证机器人控制器上，交付时只运行冻结程序与本地感知模型。

## 英文缩写速查

| 缩写 | 全称 | 用途 |
|---|---|---|
| LLM | Large Language Model | 开发阶段写代码，不参与冻结控制器推理 |
| VLM | Vision-Language Model | 发布策略不在推理阶段调用 |
| RGB-D | Red, Green, Blue and Depth | 真机重建场景时使用的几何信息 |
| SR | Success Rate | 与 RoboDojo progress score 分开报告 |

## 为什么重要

同一个智能体持续小修，往往反复验证同一假设。BennuFork 的价值不是单纯多跑几个智能体，而是用可比复测过滤仿真噪声和幸运结果。可和[编码智能体验证循环](../methods/coding-agent-verification-loops.md)及[机器人智能体策略](../methods/agentic-manipulation-policies.md)一起看。

## 核心机制

Sprout-and-Graft 先由 trunk 持有每项任务的冻结控制器，遇到瓶颈再分叉多个有不同任务说明的代码智能体。分支提交一个冻结候选；裁判按事先固定的规则，在一致布局上交错复测候选与 trunk，只有通过并不破坏规定布局时才合回。技能可共享代码但并非一套通用动作策略。

```mermaid
flowchart LR
  A["每个任务的冻结 trunk"] --> B["独立分支探索不同假设"]
  B --> C["预注册门槛与交错成对复测"]
  C --> D{"通过且满足退化约束？"}
  D -->|是| E["嫁接进入技能库"]
  D -->|否| A
  E --> F["本地冻结技能闭环执行"]
```

## 工程实践

仓库公开的是 [RoboDojo](./robodojo.md) 评测适配器与冻结技能。源码中 `deploy.py` 循环取观测并执行动作，`model.py` 用指令及首帧选择技能，进程桥接载入技能 worker。复现成本应同时预算策略侧感知与 Isaac Sim，不能由“零 LLM 调用”推断低显存。

## 源码运行时序图

```mermaid
sequenceDiagram
  participant R as RoboDojo 评测环境
  participant D as deploy.py
  participant M as model.py
  participant S as selector.py
  participant W as 冻结技能 worker
  R->>D: 观测和指令
  D->>M: 请求一个动作
  M->>S: 首次按指令和头部 RGB 选技能
  S-->>M: 技能或保持
  M->>W: 后续观测交给已选择技能
  W-->>M: 返回动作
  M-->>D: 经评测接口返回
  D->>R: 施加动作并继续闭环
```

## 方法、评测与对比

12 轮共 147 个分支、31 个合回。54 个任务变体共 2,100 次公开 seed-2 自测，得分 **86.4**、成功率 **81.0%**。表 5 的 74.2 / 68.9% 属于论文记载的历史官方榜单，种子与开发接触不同；不可据此说 81.0% 是官方隐藏测试成绩。作者在 ARX 平台演示三项[双臂操作](../tasks/bimanual-manipulation.md)闭环，不是 54 项真机复测。

## 结论

用并行开发和严格复测来换取轻量部署是可行选项，但推理期间省下的调用并没有消除开发、仿真和视觉模型成本。

## 局限与风险

公开 seed-2 并非严格留出，后期个别候选曾按该种子复测后采用。评测公开不等于完整开发系统公开；根目录未见统一许可证。本次只核对论文与源码，没有跑评测或真机。

## 关联页面

- [RESET](./paper-reset-2611-31894.md) 是另一篇论文：用一次示范重建并核查任务世界，跨本体复用场景与评分器。BennuFork 主要检验已有基准中的成对分支筛选，真机仅三项案例；不能套用 RESET 的 280 回合统计。

- [RoboDojo](./robodojo.md) · [机器人智能体策略](../methods/agentic-manipulation-policies.md) · [编码智能体验证循环](../methods/coding-agent-verification-loops.md) · [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [论文正文与评测口径](../../sources/papers/bennufork-2612.07080.md)
- [固定源码、适配器与开放范围](../../sources/repos/embodion-bennufork.md)

## 继续阅读

- [官方项目及真机演示](https://embodion.github.io/BennuFork/)
