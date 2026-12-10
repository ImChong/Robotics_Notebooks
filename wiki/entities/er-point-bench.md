---
type: entity
tags:
  - benchmark
  - embodied-reasoning
  - pointing
  - vlm
status: complete
updated: 2026-12-10
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./pointarena.md
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ../overview/spatial-reasoning-benchmarks-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/er_point_bench_lightnav_2026.md
  - ../../sources/papers/pointarena_arxiv_2505_09990.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "Point-Bench：LightNav-ER 八项具身推理评测之一；点定位能力占 ER 中期训练数据 35.14%。"
original: ../../sources/papers/pointarena_arxiv_2505_09990.md
---

# Point-Bench

**Point-Bench**（Point-Bench：图像点定位具身推理基准）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav-ER 八项具身推理评测之一；点定位能力占 ER 中期训练数据 35.14%。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- 读 LightNav「空间先验 → 行动」需对齐 ER 评测定义。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | benchmark |
| **出处** | LightNav-ER 评测套件 |
| **开源** | **待核实** |

## 机制与架构图

```mermaid
flowchart LR
    VLM["VLM 视觉-语言模型"] --> ER["LightNav 第一阶段 ER 中期训练 (Pointing 数据占 35.14%)"]
    ER --> Bench["Point-Bench 图像点定位具身推理基准"]
    Bench -->|"归属评测闭环 ① 认知评测层"| Afford["Pointing 式 Affordance 定位能力"]
    Afford -.->|"指点准不等于抓得起/导航成功"| Nav["下游 VLN / R2S2R 闭环动作验证"]
```

## 核心机制

Point-Bench：LightNav-ER 八项具身推理评测之一；点定位能力占 ER 中期训练数据 35.14%。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**Point-Bench 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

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
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 认知评测层：pointing 式 affordance 定位，指点准 ≠ 抓得起
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对应在统一评测协议下检验具身多模态模型图像点定位基础能力的基准评测方法。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：对应作为 LightNav-0 第一阶段空间先验与点定位能力的评测锚点以支撑下游零样本导航任务。

## 参考来源

- [pointarena_arxiv_2505_09990](../../sources/papers/pointarena_arxiv_2505_09990.md)
- [er_point_bench_lightnav_2026.md](../../sources/papers/er_point_bench_lightnav_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
