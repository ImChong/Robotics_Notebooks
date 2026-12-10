---
type: entity
tags:
  - entity
  - vlm
  - open-weights
  - video-grounding
status: complete
updated: 2026-12-10
arxiv: "2601.03225"
related:
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/molmo2_vlm_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "Molmo2：LightNav 数据引擎用 Molmo2 在无标注 Gaussian Splatting 场景做开放词汇目标定位。"
original: ../../sources/papers/molmo2_vlm_2026.md
---

# Molmo2

**Molmo2**（Molmo2: Open Weights and Data for Vision-Language Models with Video Understanding and Grounding）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav 数据引擎用 Molmo2 在无标注 Gaussian Splatting 场景做开放词汇目标定位。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- Real2Sim2Real 目标库构建链路的 VLM 组件。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | model |
| **出处** | 2026 |
| **开源** | **待核实** |
| **arXiv** | [2601.03225](https://arxiv.org/abs/2601.03225) |


## 机制与架构图

```mermaid
flowchart LR
    GS["无标注 Gaussian Splatting 场景"] --> Molmo2["Molmo2 VLM (开放词汇目标定位与视频理解)"]
    Molmo2 --> Engine["LightNav 数据引擎 (Real2Sim2Real 目标库构建)"]
    Engine --> Nav["下游零样本通用导航策略 (LightNav-0)"]
```

## 核心机制

Molmo2：LightNav 数据引擎用 Molmo2 在无标注 Gaussian Splatting 场景做开放词汇目标定位。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**Molmo2 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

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
- [零样本目标导航（Zero-Shot Object Navigation）](../tasks/zero-shot-object-navigation.md)：对照开放词汇视觉定位能力在未见环境中直接支持零样本目标导航的任务场景。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：了解多模态空间理解与目标接地技术如何赋能基于自然语言指令的三维导航任务。

## 参考来源

- [molmo2_vlm_2026.md](../../sources/papers/molmo2_vlm_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
