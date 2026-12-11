---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2026-10-06
arxiv: "2501.05031"
venue: "CVPR 2025"
summary: "A high-quality benchmark designed to systematically evaluate the embodied cognitive abilities of LVLMs. Features diverse scene video sources, open question formats, and 30 dimensions of embodied cognition"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
original:
  - ../../sources/papers/sun_awesome_ego_2501_05031_ecbench-can-multi-modal-foundation-model.md
sources:
  - ../../sources/papers/sun_awesome_ego_2501_05031_ecbench-can-multi-modal-foundation-model.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
---

# ECBench

**ECBench: Can Multi-modal Foundation Models Understand the Egocentric World? A Holistic Embodied Cognition Benchmark** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 177/249** 篇，分组 **Advanced Reasoning & Cutting-edge Advances**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

A high-quality benchmark designed to systematically evaluate the embodied cognitive abilities of LVLMs. Features diverse scene video sources, open question formats, and 30 dimensions of embodied cognition

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- A high-quality benchmark designed to systematically evaluate the embodied cognitive abilities of LVLMs. Features diverse scene video sources, open question formats, and 30 dimensions of embodied cognition
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    VID["视频采集：HM3D 中由 object navigation agent 与 embodied QA agent 录制的机器人第一人称视频；ScanNet、MultiScan 的真实扫描视频；RealSense 自采的反直觉场景与动态场景视频"] --> TAX["能力分类（Fig.2）：静态场景 / 动态场景 / 幻觉 三个子集，共 30 个具身认知维度"]
    TAX --> ANN["类别独立的人工标注：志愿者按每个认知维度分配固定数量的任务"]
    ANN --> SCREEN["常识问题筛选：GPT-4o 不看视觉输入回答每题 6 次；对总是答对的题人工修改以增强视觉依赖；迭代 3 轮"]
    SCREEN --> XVAL["对所有问题做严格交叉验证"]
    XVAL --> BENCH["ECBench：静态场景 QA、动态场景 QA、幻觉 QA"]
    BENCH --> SPLIT["ECEval：划分为封闭式题与开放式题"]
    SPLIT --> CLOSE["封闭式：GPT-4o 二值评分（0 或 1）"]
    SPLIT --> OPEN["开放式：人工为每题标注 0.5 分参考答案；GPT-4o 以 0.2 为间隔在 0 到 1 间评分"]
    CLOSE --> EVAL["评测对象：Video-LVLM、开源与闭源 Image-LVLM、具身 / 第一人称 LVLM"]
    OPEN --> EVAL
```

图依据：基准构建与评测协议图，依据论文 §3.1（Video Collection、Capability Taxonomy、Construction of Question-Answer Pairs、Evaluation Framework）、Fig.2、§4 开头及 §4.5。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 177/249 |
| 分组 | Advanced Reasoning & Cutting-edge Advances |
| 出处 | CVPR 2025 |
| 论文 | <https://arxiv.org/abs/2501.05031> |

## 核心机制（归纳）

### 策展导读要点

A high-quality benchmark designed to systematically evaluate the embodied cognitive abilities of LVLMs. Features diverse scene video sources, open question formats, and 30 dimensions of embodied cognition

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.05031) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **Advanced Reasoning & Cutting-edge Advances** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「ECBench」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Advanced Reasoning & Cutting-edge Advances**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2501.05031 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2501_05031_ecbench-can-multi-modal-foundation-model.md`](../../sources/papers/sun_awesome_ego_2501_05031_ecbench-can-multi-modal-foundation-model.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2501.05031>
- [arXiv PDF](https://arxiv.org/pdf/2501.05031)：已读摘要、§1、§3.1 基准构建（视频采集、能力分类、QA 构建、评测框架）、§3.2 数据统计、§4 开头的评测对象说明与 §4.5 ECEval；§4.1–4.4 结果与附录略读

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2501.05031)
