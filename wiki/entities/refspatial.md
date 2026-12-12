---
type: entity
tags:
  - benchmark
  - spatial-reasoning
  - referring-expression
  - open-source
status: complete
updated: 2026-12-12
related:
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./paper-roborefer.md
  - ./robospatial.md
  - ./lightnav-er.md
  - ../overview/lightorigins-3blogs-technology-map.md
sources:
  - ../../sources/sites/inbound-next200-060-refspatial.md
  - ../../sources/papers/roborefer_arxiv_2506_04308.md
  - ../../sources/papers/refspatial_lightnav_2026.md
  - ../../sources/blogs/lightorigins_lightnav_0_2026-09-01.md
summary: "RefSpatial-Bench：RoboRefer 空间指代 benchmark；LightNav-ER 八项之一；HF BAAI/RefSpatial-Bench 已发布。"
original: ../../sources/sites/inbound-next200-060-refspatial.md
---

# RefSpatial-Bench

**RefSpatial-Bench** 是 [RoboRefer](./paper-roborefer.md) 发布的 **空间指代** 评测（HF [`BAAI/RefSpatial-Bench`](https://huggingface.co/datasets/BAAI/RefSpatial-Bench)），也被 [LightNav-ER](./lightnav-er.md) 八项具身推理套件引用（[LightNav-0 博客](https://www.lightorigins.com/blog/lightnav-0) 脚注 [3]）。

## 一句话定义

**RefSpatial-Bench 测 VLM 能否在复杂场景里「指对你说的那个 3D 位置」——带推理而不只是单次 pointing。**

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| REF | Referring Expression | 指代表达 |
| VLM | Vision-Language Model | 视觉-语言模型 |
| ER | Embodied Reasoning | 具身推理 mid-training 评测轴 |

## 为什么重要

- **产业横评：** Qwen3-VL、Gemini Robotics 1.5 技术报告采用 RefSpatial-Bench。
- **Expand-Bench：** 扩展室内工厂/商店与 **室外** 街景/停车场（2025-10 发布）。
- **与 RoboRefer 绑定：** 训练数据 RefSpatial + 模型权重见 [RoboRefer 项目页](https://zhoues.github.io/RoboRefer/)。

## 核心信息

| 项 | 内容 |
|----|------|
| **canonical 论文** | [RoboRefer arXiv:2506.04308](./paper-roborefer.md) |
| **开源** | **已发布** Bench + Expand-Bench on HuggingFace |

## 核心原理与机制：机制与架构图

```mermaid
flowchart TD
    R["RoboRefer (arXiv:2506.04308)"] --> D["RefSpatial 训练数据与权重"]
    R --> B["RefSpatial-Bench (3D 空间指代与推理评测)"]
    B --> E["Expand-Bench (扩展室内工厂/商店与室外场景)"]
    B --> M["LightNav-ER 评测套件与 VLM 横评 (Qwen3-VL / Gemini Robotics 1.5)"]
```

## 工程实践

- **部署与复用边界：** 该节点当前无可独立执行的官方源码入口；工程对照应结合原文公开协议、评测条件与关联组件核验。

### 源码运行时序图

**不适用**：本页基于 LightNav 对照摘要整理，未绑定官方独立可执行源码入口。

## 结论

**读 LightNav-ER 的 RefSpatial 子项时，应指向 RoboRefer 官方 RefSpatial-Bench 协议与 Expand 版本。**

- 空间指代 + 推理；非纯 2D Point-Bench
- Expand-Bench 补室外——旧分数不可与新 split 直接比
- 与 [RoboSpatial-Home](./robospatial.md) POI/VQA 互补

## 局限与风险

- **局限与风险：** 本条目基于当前可公开访问的一手资料与策展归档编译，具体参数、接口开放度与长期维护状态仍以官方后续发布为准。

## 一手资料复核

数据卡列 location 100、placement 100、unseen 77，单条有 image、mask、object、prompt、suffix、step 等字段；扩展的 RefSpatial-Expand 是另一数据卡。

图像掩码标注衡量指代选择，不提供机器人控制轨迹、抓取动作或物理任务执行率。

## 关联页面

- [RoboRefer](./paper-roborefer.md)
- [RoboSpatial](./robospatial.md)
- [Point-Bench](./er-point-bench.md)
- [LightNav-ER](./lightnav-er.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页归其 ① 认知评测层：空间指代 benchmark，认知分仍需往 ③ 策略成功率压实
- [Embodied Agent Benchmarking · 具身智能体评测方法](../methods/embodied-agent-benchmarking.md)：RefSpatial-Bench 为 VLM 与具身推理模型提供了标准化的复杂场景空间指代基准评测集与量化对比口径。
- [Robot Visual Perception · 机器人视觉感知流程](../methods/robot-visual-perception.md)：聚焦于评估模型从视觉输入中理解空间指代关系并定位三维位置的能力，是机器人视觉感知与空间推理的重要检验维度。

## 参考来源


- [固定一手资料与原文核对](../../sources/sites/inbound-next200-060-refspatial.md)
- [roborefer_arxiv_2506_04308.md](../../sources/papers/roborefer_arxiv_2506_04308.md)
- [refspatial_lightnav_2026.md](../../sources/papers/refspatial_lightnav_2026.md)

## 推荐继续阅读

- [RefSpatial-Bench（HF）](https://huggingface.co/datasets/BAAI/RefSpatial-Bench)
- [RoboRefer 项目页](https://zhoues.github.io/RoboRefer/)
