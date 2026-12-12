---
type: overview
tags: [agibot, data-pipeline, imitation-learning, category-hub, survey]
status: complete
updated: 2026-12-12
summary: "智元 2026-06 发布 · 01 数据入口 — AGIBOT WORLD 2026 如何用真实多模态采集支撑模仿学习？"
related:
  - ./agibot-june-2026-release-technology-map.md
  - ./agibot-release-category-02-sim-training-eval.md
  - ../entities/agibot-world-2026.md
  - ../entities/ewmbench.md
original:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
sources:
  - ../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md
---

# 智元发布分类 01：数据入口

> **分类页**：对应 [具身智能研究室 · 智元 2026-06 发布解读](https://mp.weixin.qq.com/s/QWj7F2vhhRrRpX41SaNyaA) 的 **01 数据入口**；总地图见 [智元 2026-06 发布技术地图](./agibot-june-2026-release-technology-map.md)。

## 一句话定义

AGIBOT WORLD 2026 是这轮发布中的真实场景示范数据入口，第一期主题为模仿学习。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| IL | Imitation Learning | 从示范轨迹学习策略 |
| RGB-D | RGB-Depth | 彩色图与深度图组合传感 |
| IMU | Inertial Measurement Unit | 惯性测量单元 |
| LiDAR | Light Detection and Ranging | 激光雷达距离传感 |

## 为什么重要

这些记录不仅包含视频，还可包含触觉、惯导和关节状态，便于检验某个策略所需观测是否真的被采集。

## 核心原理：核心问题

**机器人学习用的数据，离真实世界部署有多近？** 须覆盖杂乱场景、遮挡、动态干扰，并记录 **失败与修正** 而不仅是干净成功轨迹。

## 本组项目（1 个）

| # | 项目 | Wiki 实体 |
|---|------|-----------|
| 01 | AGIBOT WORLD 2026 | [agibot-world-2026.md](../entities/agibot-world-2026.md) |

## 与 EWMBench / Agibot-World 生态

| 维度 | 本数据集 | [EWMBench](../entities/ewmbench.md) |
|------|----------|-------------------------------------|
| 角色 | **新一轮真实 IL 数据入口** | 基于 Agibot-World 的 **世界模型生成评测** |
| 采集 | 精灵 G2 + 多模态传感 + 力控/遥操作 | 评测子集与协议 |

## 架构与路线图

```mermaid
flowchart LR
    Cap["精灵 G2 + 多模态传感 (RGB-D / IMU / LiDAR) + 力控/遥操作"] --> Scene["真实采集覆盖: 杂乱场景 / 遮挡 / 动态干扰 / 失败与修正"]
    Scene --> Entry["AGIBOT WORLD 2026 (真实 IL 数据入口)"]
    Entry --> IL["模仿学习策略训练"]
    Entry -. 同生态的独立对照 .-> Eval["EWMBench (世界模型生成评测子集与协议)"]
```

## 工程实践

先核对关心的传感器在目标子集中是否有效、时间戳是否齐全、下载版与作者所述总量的区别。

## 局限与风险

发布解读描述的是采集总体；不保证每条样本均有全部传感器，也不表示 EWMBench 已以此版新数据为评测输入。

## 关联页面

- [智元 2026-06 发布技术地图](./agibot-june-2026-release-technology-map.md)
- [仿真训练与评测](./agibot-release-category-02-sim-training-eval.md)

## 参考来源

- 读仓内 199 行完整作者原刊，数据入口一节区分采集总体与首期开源模仿学习主题；不把同生态的 EWMBench 当成 2026 新版的确定下游。

- [wechat_embodied_ai_lab_agibot_june_2026_release.md](../../sources/blogs/wechat_embodied_ai_lab_agibot_june_2026_release.md)

## 推荐继续阅读

- [AGIBOT WORLD 2026 官网](https://agibot-world.com)
