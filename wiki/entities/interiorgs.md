---
type: entity
tags:
  - dataset
  - navigation
  - gaussian-splatting
  - simulation
status: complete
updated: 2026-12-10
related:
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/interiorgs_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "InteriorGS：INSIGHT-Bench 训练 16.1% 来自 InteriorGS；可导入官方 3D bbox 或 Molmo2 开放词汇标注。"
original: ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
---

# InteriorGS

**InteriorGS**（InteriorGS：室内高斯泼溅场景（LightNav 数据引擎来源））在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**INSIGHT-Bench 训练 16.1% 来自 InteriorGS；可导入官方 3D bbox 或 Molmo2 开放词汇标注。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- LightNav 引擎「有标注 / 无标注」双路径场景源。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | dataset |
| **出处** | LightNav Tech Blog 引用 |
| **开源** | **待核实** |
| **重定向就绪度** | 场景资产而非动作数据，**不涉及动作重定向**；作为策略输入前需按目标形态适配（相机高度/视场、碰撞体与可通行性、导航图分辨率），具体适配口径 **待核实** |

## 机制与架构图

```mermaid
flowchart LR
    Scene["InteriorGS 室内高斯泼溅场景 (占训练 16.1%)"] --> PathA["路径 A: 导入官方 3D bbox 标注"]
    Scene --> PathB["路径 B: 导入 Molmo2 开放词汇标注"]
    PathA --> Adapt["按目标本体适配 (相机高度-视场 / 碰撞体 / 导航图)"]
    PathB --> Adapt
    Adapt --> VLN["INSIGHT-Bench 与 LightNav 导航训练"]
```

## 核心机制

InteriorGS：INSIGHT-Bench 训练 16.1% 来自 InteriorGS；可导入官方 3D bbox 或 Molmo2 开放词汇标注。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**InteriorGS 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

1. 状态：**待核实**
2. 与机构页 [亮源新创（Light Origins）](./light-origins.md) 三段范式对照阅读。
3. 工程复现以官方后续发布为准。

## 工程实践

- **集成与依赖：** 使用或复现时优先对照官方仓库 README / `sources/` 归档中的版本与硬件/仿真前提。
- **适用边界：** 超出原文试验工况或传感器模态时需补充标定与安全保护机制。

## 局限与风险

- 相关定量指标与泛化边界均取决于原始论文、官方文档或公开数据集设定。
- 开源状态、许可协议或实验覆盖范围未标明处需在工程接入前进一步核验。

## 关联页面

- [亮源新创（Light Origins）](./light-origins.md)
- [lightorigins-3blogs-technology-map](../overview/lightorigins-3blogs-technology-map.md)
- [LightNav-0](./paper-lightnav-0.md)
- [Light REACT](./light-react.md)
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：为 LightNav-0 等 Real2Sim2Real 视觉-语言导航引擎提供带标注的室内 3D 高斯泼溅场景。
- [零样本目标导航（Zero-Shot Object Navigation）](../tasks/zero-shot-object-navigation.md)：提供含官方 3D 边界框或 Molmo2 开放词汇标注的室内环境，支撑零样本目标导航数据合成。

## 参考来源

- [interiorgs_lightnav_2026.md](../../sources/papers/interiorgs_lightnav_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
