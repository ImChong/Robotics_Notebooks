---
type: entity
title: "AOPSI｜用仿真辅助滚动采集改进世界动作模型"
project_id: aopsi-2612-07980
arxiv: "2612.07980"
tags: [paper, world-action-model, imitation-learning, manipulation, simulation]
status: complete
updated: 2026-12-10
original: ../../sources/papers/aopsi-2612.07980.md
sources:
  - ../../sources/papers/aopsi-2612.07980.md
related:
  - ./robocasa.md
  - ../concepts/world-action-models.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
summary: "AOPSI 从预训练 Cosmos Policy 起步，用仿真场景图诊断闭环失败，恢复当前阶段起点并生成辅助动作，然后基于新成功轨迹重复更新；辅助仅用于采集，不用于策略评测。"
---

# AOPSI: Assisted On-Policy Self-Improvement for World Action Models｜用仿真辅助滚动采集改进世界动作模型

## 一句话定义

AOPSI 在策略自己执行失败的仿真场景里，用可访问的场景状态诊断错误并辅助重试，再用成功轨迹更新原策略。

## 英文缩写速查

| 缩写 | 全称 | 用途 |
|---|---|---|
| WAM | World Action Model | 联合建模动作与未来观测 |
| SG | Scene Graph | 用谓词记录对象状态、空间关系与交互 |
| OPSI | On-Policy Self-Improvement | 文中无仿真辅助的迭代采集对照 |
| PSNR | Peak Signal-to-Noise Ratio | 对照预测与仿真执行画面的图像指标 |

## 为什么重要

[模仿学习](../methods/imitation-learning.md)策略一旦走出示范覆盖的状态，就可能连续犯错。AOPSI 不是给 [RoboCasa](./robocasa.md) 重复加入同样的专家轨迹，而是用密集物体布局下的策略实际失败，把数据集中到更可能出问题的状态；对多阶段[机器人操作](../tasks/manipulation.md)尤其有意义。

## 核心机制

每轮用最新模型在组合任务逐阶段执行。若失败，场景图检查对象是否曾抓起、是否抓错、关系是否达标；从保存的阶段起点恢复，按诊断施加辅助，再由原策略继续。训练池保留原始 RoboCasa 数据，并按 Cosmos Policy 原有目标继续联合更新动作、动力学和值学习；新收集的成功轨迹充实动作监督。

```mermaid
flowchart LR
  A["组合场景与阶段起点"] --> B["最新策略无辅助执行"]
  B --> C{"该阶段通过？"}
  C -->|是| D["记录轨迹并进入下一阶段"]
  C -->|否| E["场景图判定失败原因"]
  E --> F["恢复当前阶段起点并辅助"]
  F --> G["策略重试"]
  G --> C
  D --> H["增量更新 Cosmos Policy"]
  H --> B
```

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

把“阶段起点快照”“失败谓词”“辅助前后状态”“无辅助评估”分开记录。文章只证明在能读到精准仿真状态的条件下，该采集机制有效；若迁到真机，应单独验证状态估计和复位，不能把仿真特权状态当成控制器输入。论文报告等预算三次尝试时，724 个初始失败中有辅助恢复 166 个，无辅助重试恢复 91 个；这是采集阶段，不是模型部署成功率。未确认公开实现，因此上图不是源码时序。

## 方法、评测与对比

表 2：相较同预算继续用原数据训练，AOPSI 在 RoboCasa **65.3%→68.5%**、组合第一阶段 **37.1%→52.7%**、全组合 **1.4%→3.1%**。组合后续阶段成功率按已到达阶段汇总，不能与逐任务全程成功率混用；对比同列无辅助迭代后训练，全组合为 **0.9%→3.1%**。

## 结论

让采集跟随当前策略，再给失败重试提供针对性辅助，比继续训练同一批示范更有效；但全任务成功依然罕见。

## 局限与风险

仅仿真；无额外专家指的是**这批新组合任务的采集**，初始模型已经使用 RoboCasa 示范。场景图、阶段成功判断及复位是必要假设，不能直接外推到真实开放环境。

## 关联页面

- [RoboCasa](./robocasa.md) · [世界动作模型](../concepts/world-action-models.md) · [模仿学习](../methods/imitation-learning.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [论文正文、补充材料及核对范围](../../sources/papers/aopsi-2612.07980.md)

## 继续阅读

- [arXiv HTML v1：优先看表 2 和表 4](https://arxiv.org/html/2612.07980v1)
