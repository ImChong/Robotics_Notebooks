---
type: entity
tags:
  - benchmark
  - embodied-reasoning
  - vqa
status: complete
updated: 2026-12-10
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/erqa_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "ERQA：LightNav-ER 八项评测之一；VQA 式具身推理。"
original: ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
---

# ERQA

**ERQA**（ERQA：具身推理问答基准）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav-ER 八项评测之一；VQA 式具身推理。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- LightNav 第一阶段 ER 与第二阶段 VQA 保留比例（22.4%）的能力锚点。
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
    Stage1["LightNav 第一阶段 ER 中期训练"] --> Bench["ERQA (VQA 式具身推理问答基准)"]
    Stage2["LightNav 第二阶段 VQA 保留 (22.4%)"] --> Bench
    Bench -->|"归属评测闭环 ① 认知评测层"| Eval["评估空间与具身推理能力"]
    Eval -.->|"必要不充分条件"| Downstream["下游 VLN / 闭环策略成功率测试"]
```

## 核心机制

ERQA：LightNav-ER 八项评测之一；VQA 式具身推理。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**ERQA 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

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
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 认知评测层：VQA 式具身推理，认知分是下游成功率的必要不充分条件
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对应以 VQA 问答形式定量评估模型具身推理能力及多阶段微调后能力保留比例的基准评测方法。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：对应在 LightNav-0 具身推理与导航两阶段训练管线中检验多模态空间推理保留度的上游任务锚点。

## 参考来源

- [erqa_lightnav_2026.md](../../sources/papers/erqa_lightnav_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
