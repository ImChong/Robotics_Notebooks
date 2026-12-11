---
type: entity
tags: [data-collection, motion-capture, mocap, humanoid, rokoko]
status: complete
updated: 2026-11-18
summary: "Rokoko：原 3D 动画动捕硬件商，转向为人形/机器人提供人体运动数据采集与管线能力。"
related:
  - ../concepts/motion-retargeting.md
  - ../queries/humanoid-robot-data-collection-landscape.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
sources:
  - ../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md
---

# Rokoko

**Rokoko** 长期服务于 **3D 动画与影视动捕** 市场，近年将同一套 **人体运动采集** 能力 pivot 到 **人形机器人 / 物理 AI** 数据赛道——代表「已有垂直硬件公司横向切入机器人数据」的路径。

## 一句话定义

**把动画行业的惯性/光学动捕生意，复用到机器人需要的「人类怎么做」数据上。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| mocap | Motion Capture | 运动捕捉 |
| IL | Imitation Learning | 动捕数据常见下游 |
| Retargeting | Motion Retargeting | 人体运动映射到机器人骨架 |
| SDK | Software Development Kit | Rokoko 提供采集与导出工具链 |
| POV | Point of View | 与纯腕相机 egocentric 路线可互补 |

## 为什么重要

- **供给侧扩容：** 机器人数据饥渴吸引 **非机器人原生** 硬件商入场，降低纯靠遥操作采数的瓶颈。
- **与可穿戴/遥操作三角：** 对照 [Paxini](./paxini.md) 触觉手套、[Figure Index](./figure-ai.md) 众包视频、[Boston Dynamics](./boston-dynamics.md) VR 遥操作。

## 核心信息

| 项 | 内容 |
|----|------|
| **原主业** | 动画/游戏动捕套装与云服务 |
| **新定位** | 人形/机器人训练数据采集（Substack 2026-09 产业观察） |
| **开源** | 商业产品；非开放权重/数据集 |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    S["Rokoko 惯性/光学动捕套装与云服务"] --> E["SDK 采集与人体运动导出"]
    E --> R["Motion Retargeting (处理骨架比例与关节限位)"]
    R --> I["模仿学习 (IL) 人形/机器人示范训练数据"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：硬件产品或商业传感系统，公开资料中未提供开源控制固件、SDK 或可运行算法仓库。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 关联页面

- [Motion Retargeting](../concepts/motion-retargeting.md)
- [人形数据采集地图](../queries/humanoid-robot-data-collection-landscape.md)
- [GMR: 通用动作重定向](../methods/motion-retargeting-gmr.md) — 人体动捕映射到机器人前需处理骨架、比例与关节限位。
- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 动捕是潜在示范来源，商业采集工具本身不是已训练的机器人策略。

## 参考来源

- [LeoInAI Substack 摘录](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)

## 推荐继续阅读

- [leoinai_humanoid_robot_datacollection_2026-09-06.md](../../sources/blogs/leoinai_humanoid_robot_datacollection_2026-09-06.md)
