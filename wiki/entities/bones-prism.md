---
type: entity
project_id: bones-prism
project: https://pl.linkedin.com/company/bonesstudio
organization: BONES Studio
tags: [mocap, synthetic-data, rendering, humanoid, human-object-interaction]
status: complete
updated: 2026-12-22
summary: "BONES PRISM 是 BONES Studio 展示的动作驱动视频渲染工作流：一段 RP02 动捕可复用到不同场景、照明和相机，三维动作记录不随特定画面遮挡消失。"
related:
  - ./bones-seed.md
  - ./paper-supersonic.md
  - ../methods/robot-motion-retargeting-workflow.md
  - ../tasks/loco-manipulation.md
sources:
  - ../../sources/sites/bones-prism.md
original:
  - ../../sources/sites/bones-prism.md
---

# BONES PRISM / 动捕驱动的多配置视频渲染

**相关链接：** [原文](https://pl.linkedin.com/company/bonesstudio) · [官方文档](https://bones.studio/datasets)

## 一句话定义

BONES Studio 的演示从一段 RP02 人体动捕出发，保留动作轨迹，更换场景、灯光和机位，再渲染出不同视频。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| MoCap | Motion Capture | 从一次表演记录动作 |
| RGB | Red, Green, Blue | 渲染后给定机位的彩色视频 |
| HOI | Human-Object Interaction | 人与箱子等物体之间的交互 |

## 为什么重要

同一动作可以配不同画面：例如指尖被箱沿挡住，**该视角的 RGB 失去直接观测，动作源里的对应三维轨迹仍在**。所以适合研究外观变化和遮挡监督；增加渲染变体不等于增加独立表演、接触事件或真实控制样本。

## 核心原理与架构图

```mermaid
flowchart LR
  A["RP02 的一次人体表演"] --> B["记录骨架和手部运动"]
  B --> C["PRISM 复用动作"]
  D["场景、照明、机位"] --> C
  C --> E["不同配置的视频"]
  B --> F["单视角遮挡不删除三维动作源"]
```

## 工程实践

官方帖以约 0:13 的箱沿遮挡解释这一点。三维轨迹来自记录，不是用那一帧被遮挡的图像倒推。若用于训练，建议先按原始表演切分训练集与测试集，再渲染变体，避免同一轨迹同时进入两边。更换几何布局时还应重新检查手物接触和穿插，不能把同一轨迹直接当作动力学可执行示范。

## 局限与开放状态

- 不是 [BONES-SEED](./bones-seed.md)。演示的输入来自 RP02；SEED 是另一路面向人形控制研究的带许可数据集。
- [SuperSONIC](./paper-supersonic.md) 中使用 BONES 动捕的事实，不证明用了 PRISM 视频。
- 未找到 PRISM 的公开代码、渲染配置、原始轨迹、许可和可复现实验。因此不提供源码运行时序图；也不把官方演示当作下游训练增益。

## 关联页面

- [机器人动作重定向工作流](../methods/robot-motion-retargeting-workflow.md)：人体轨迹到机器人轨迹是另一步。
- [人形移动操作](../tasks/loco-manipulation.md)：任务级部署还需要验证接触、平衡和硬件执行。

## 参考来源

- [BONES PRISM 官方演示与 RP02 数据说明归档](../../sources/sites/bones-prism.md)

## 推荐继续阅读

- [具身数据纵深 · Stage 4 扩增与合成](../../roadmap/depth-embodied-data.md#stage-4-扩增与合成用便宜的数据换贵的数据)：对比动作复用、仿真示范和生成式增强。
