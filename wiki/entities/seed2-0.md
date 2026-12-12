---
type: entity
tags:
  - entity
  - vlm
  - video-understanding
status: complete
updated: 2026-12-12
related:
  - ./light-origins.md
  - ../overview/lightorigins-3blogs-technology-map.md
  - ./paper-lightnav-0.md
  - ./light-react.md
  - ./paper-light-loco-parkour.md
sources:
  - ../../sources/papers/health-rank500-411-seed2-0.md
  - ../../sources/papers/seed2_0_bytedance_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "Seed2.0：LightNav 引擎用 Seed2.0 生成并验证导航指令（模板/视频 VLM → 语义筛选 → 终点画面验证）。"
original: ../../sources/papers/health-rank500-411-seed2-0.md
---

# Seed2.0

**Seed2.0**（Seed2.0 Model Card（ByteDance Seed））在 [Light Origins · LightNav-0：以规模化 Real2Sim2Real 实现零样本通用导航](https://www.lightorigins.com/blog/lightnav-0) 中被引用。

## 一句话定义

**LightNav 引擎用 Seed2.0 生成并验证导航指令（模板/视频 VLM → 语义筛选 → 终点画面验证）。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLM | Vision-Language Model | 视觉-语言多模态模型 |
| VLN | Vision-and-Language Navigation | 视觉-语言导航 |
| ER | Embodied Reasoning | 具身推理；LightNav 第一阶段中期训练 |
| RL | Reinforcement Learning | 强化学习 |
| R2S2R | Real-to-Sim-to-Real | 真场景→仿真合成→真机部署 |

## 为什么重要

- Real2Sim2Real 指令标注链的外部 VLM 依赖。
- 博客 ingest 独立节点（非重复 stub）；见 [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)。

## 核心信息

| 项 | 内容 |
|----|------|
| **类型** | model |
| **出处** | ByteDance Seed 2026 |
| **开源** | **闭源/API** |

## 核心原理与机制：机制与架构图

```mermaid
flowchart LR
    Input["模板 / 视频输入"] --> Seed["Seed2.0 VLM (ByteDance Seed 闭源 API)"]
    Seed -->|"生成候选导航指令"| Filter["语义筛选"]
    Filter --> Verify["终点画面验证"]
    Verify -->|"输出已验证 VLN / ER 指令"| Pipeline["LightNav / LightParkour (Real2Sim2Real 管线)"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：ByteDance Seed 2.0 商业多模态模型节点，模型权重与训练/推理源码均闭源未公开。

## 结论

**Seed2.0 是 LightNav / LightParkour 管线中的关键组件——读博客数字前先对齐本页定义与开源边界。**

1. 状态：**闭源/API**
2. 与机构页 [亮源新创（Light Origins）](./light-origins.md) 三段范式对照阅读。
3. 工程复现以官方后续发布为准。

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 一手资料复核

模型卡 §2 对开发用途分布与交互代价分析，§3 才给评测方法；Graphwalks 使用作者分词流程，作者注明与外部实现存在口径差异。

通用语言、多模态评测不代表闭环机器人导航已验证；闭源模型权重不因此公开。

## 关联页面

- [亮源新创（Light Origins）](./light-origins.md)
- [lightorigins-3blogs-technology-map](../overview/lightorigins-3blogs-technology-map.md)
- [LightNav-0](./paper-lightnav-0.md)
- [Light REACT](./light-react.md)
- [视觉–语言导航（Vision-and-Language Navigation, VLN）](../tasks/vision-language-navigation.md)：在 LightNav 引擎中，Seed2.0 负责生成并校验面向三维环境的导航语言指令，服务于视觉–语言导航训练。
- [Auto-labeling Pipelines (自动化标注流水线)](../methods/auto-labeling-pipelines.md)：该闭源 VLM 在 Real2Sim2Real 管线中承担模板与视频指令生成、语义筛选及终点画面验证的自动化标注角色。

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-rank500-411-seed2-0.md)

- [seed2_0_bytedance_2026.md](../../sources/papers/seed2_0_bytedance_2026.md)
- [lightorigins_lightnav_0_2026-09-01.md](../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md)
- [Tech Blog](https://www.lightorigins.com/blog/lightnav-0)

## 推荐继续阅读

- [Light Origins 官网](https://www.lightorigins.com/)
- [3 篇技术地图](../overview/lightorigins-3blogs-technology-map.md)
