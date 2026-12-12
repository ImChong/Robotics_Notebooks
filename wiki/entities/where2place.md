---
type: entity
tags:
  - benchmark
  - embodied-reasoning
  - affordance
status: complete
updated: 2026-12-12
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/health-rank500-425-where2place.md
  - ../../sources/papers/where2place_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "Where2Place：LightNav-ER 八项评测之一；与可通行点 / 落脚点推理相关。"
original: ../../sources/papers/health-rank500-425-where2place.md
---

# Where2Place

**Where2Place**（Where2Place：可放置空间推理基准）在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav-ER 八项评测之一；与可通行点 / 落脚点推理相关。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- 连接 ER 中期训练与 LightNav Point CoT 可通行点监督。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | benchmark |
| **出处** | LightNav-ER 评测套件 |
| **开源** | **待核实** |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Bench["Where2Place 基准 (可放置 / 可通行空间推理)"] --> Suite["LightNav-ER 八项认知评测"]
    Suite --> CoT["连接 ER 中期训练与 LightNav Point CoT 可通行点监督"]
    CoT --> Scope["评测边界: 认知 affordance 推理分不等同最终放置成功率"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：Where2Place 当前仅作为空间落脚点评测基准对照整理，未核查到可运行训练代码入口。

## 结论

**Where2Place 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

1. 状态：**待核实**
2. 与机构页 [亮源新创（Light Origins）](./light-origins.md) 三段范式对照阅读。
3. 工程复现以官方后续发布为准。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 一手资料复核

表2 Where2Place 以落在目标掩码内的预测点比例计分，未见关系子集另外列为 (h)；不是抓放执行分数。

单视图中的自由空间标注不提供碰撞、抓取与接触时序约束。

## 关联页面

- [亮源新创（Light Origins）](./light-origins.md)
- [lightorigins-3blogs-technology-map](../overview/lightorigins-3blogs-technology-map.md)
- [LightNav-0](./paper-lightnav-0.md)
- [Light REACT](./light-react.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 认知评测层：放置/可通行 affordance 推理，affordance 分 ≠ 放置成功率
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：作为 LightNav-ER 认知评测套件的基准之一，提供可放置与可通行空间 affordance 推理的定量评测协议。
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：为视觉–语言导航中的可通行点推理与 Point CoT 监督提供空间位置基准支撑。

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-rank500-425-where2place.md)

- [where2place_lightnav_2026.md](../../sources/papers/where2place_lightnav_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
