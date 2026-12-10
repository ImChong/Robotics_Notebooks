---
type: entity
tags:
  - benchmark
  - embodied-reasoning
  - visual-reasoning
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
  - ../../sources/papers/cv_bench_embodied_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "CV-Bench：LightNav-ER 评测项；占 ER 训练采样 20% 的通用视觉/抽象推理数据对应评测。"
original: ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
---

# CV-Bench

**CV-Bench**（CV-Bench：通用视觉与抽象推理基准（具身 ER 套件））在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav-ER 评测项；占 ER 训练采样 20% 的通用视觉/抽象推理数据对应评测。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- 区分「导航 SFT」与「纯视觉推理」能力边界。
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
  Train["LightNav-0 第一阶段中期训练（ER 具身推理：20% 通用视觉与抽象推理采样）"] --> Eval["CV-Bench 评测（通用视觉与抽象推理基准）"]
  Eval --> Role["在选型闭环中的定位：第 1 层具身大脑 / MLLM 认知评测"]
  Role --> Boundary["能力边界：与导航 SFT 区分，认知分高不蕴含可下发动作"]
```

## 核心机制

CV-Bench：LightNav-ER 评测项；占 ER 训练采样 20% 的通用视觉/抽象推理数据对应评测。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 结论

**CV-Bench 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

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
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 具身大脑/MLLM 认知评测层：通用视觉/抽象推理 VQA，认知分高不蕴含可下发动作
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)：对应作为通用视觉与抽象推理评测项在明确任务协议下评估多模态模型能力边界的基准评测方法。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：对应在 LightNav-0 训练链路中作为第一阶段 ER 能力锚点以支撑下游视觉–语言导航任务。

## 参考来源

- [cv_bench_embodied_lightnav_2026.md](../../sources/papers/cv_bench_embodied_lightnav_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
