---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2605.00080"
venue: "arXiv 2025"
summary: "Comprehensive survey of world models for robot learning, with a focus on policy learning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2605_00080_world-model-for-robot-learning-a-compreh.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2605-00080-world-model-for-robot-learning-a-comprehensive-s_arxiv_2605_00080.md
  - ../../sources/sites/wm-robot-survey-ntumars.md
original:
  - ../../sources/papers/sa-2605-00080-world-model-for-robot-learning-a-comprehensive-s_arxiv_2605_00080.md
authors:
  - "Bohan Hou"
  - "Gen Li"
  - "Jindou Jia"
  - "Tuo An"
  - "Xinying Guo"
  - "Sicong Leng"
  - "Haoran Geng"
  - "Yanjie Ze"
  - "Tatsuya Harada"
  - "Philip Torr"
  - "Oier Mees"
  - "Marc Pollefeys"
  - "Zhuang Liu"
  - "Jiajun Wu"
  - "Pieter Abbeel"
  - "Jitendra Malik"
  - "Yilun Du"
  - "Jianfei Yang"
institutions: [ntu, berkeley, stanford, u-tokyo, oxford, microsoft, eth, princeton, harvard]
---

# World Model for Robot Learning

**World Model for Robot Learning: A Comprehensive Survey** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 543/571** 篇，分组 **Surveys & Overviews**。

> 署名核对（2027-01-02）：[arXiv:2605.00080v1 作者元数据](https://arxiv.org/abs/2605.00080v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2605.00080v1) 中明确匹配的已注册机构：Nanyang Technological University、University of California, Berkeley、Stanford University、The University of Tokyo、University of Oxford、Microsoft、ETH Zurich、Princeton University、Harvard University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Comprehensive survey of world models for robot learning, with a focus on policy learning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Comprehensive survey of world models for robot learning, with a focus on policy learning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  I["§1 Introduction：以机器人学习为中心的世界模型视角<br/>三项能力：foresight、imagination-driven planning、data amplification"] --> B["§2 Background<br/>2.1 World Model and Video Generation Model<br/>2.2 Robot Policy"]
  B --> S3["§3 World Model for Policy<br/>按模型架构分类"]
  B --> S4["§4 World Model as Simulator<br/>按不同应用分类"]
  B --> S5["§5 World Model for Robotic Video Generation<br/>按 world-modeling capability 分类"]
  S3 --> S3a["3.1 Why World Models Help Robot Policy Learning<br/>3.2 Inverse Dynamics Policies with World Models<br/>3.3 Unified Policies with a Single World Model Backbone"]
  S3 --> S3b["3.4 MoE/MoT-Style Policies with World-Model Backbone<br/>3.5 Unified Vision-Language-Action Models<br/>3.6 Policies with Latent-Space World Modeling"]
  S4 --> S4a["4.1 World Model for Reinforcement Learning<br/>4.2 World Model for Evaluation"]
  S5 --> S5a["5.1 Problem Setting and Scope<br/>5.2 Video Generation as Imagination for Policy Learning<br/>5.3 Action-Controllable World Model"]
  S5 --> S5b["5.4 Structure-Aware World Model<br/>5.5 From Video Backbones to Foundation World Models<br/>5.6 Technical Progression and Open Challenges"]
  S3 --> S6["§6 Other Applications：6.1 Navigation、6.2 Autonomous Driving"]
  S4 --> S6
  S5 --> S6
  S6 --> S7["§7 Benchmarks, Datasets, and Results<br/>7.1 Benchmarks、7.2 Datasets、7.3 Representative Results"]
  S7 --> S8["§8 Challenges and Future Directions<br/>8.1 至 8.6"]
```

图依据：综述分类体系图，论文 Fig. 1（survey 组织结构）、§1 末尾的章节安排与各节标题。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 543/571 |
| 分组 | Surveys & Overviews |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2605.00080> |

## 核心机制（归纳）

综述以预测和控制的功能关系组织策略、模拟器和视频世界模型，并对照训练数据与评测口径。

## 评测与指标

第 3 节以观测与动作的联合分布统一边缘与条件查询，并按逆动力学、共享主干、专家融合、统一 VLA 和潜空间五类梳理。第 4 节单列强化学习后训练与策略评估。第 7 节把开环预测、闭环任务效用和物理可执行性诊断列为三套互补评测。

## 与其他工作对比

同分组的项目索引见[技术地图](../overview/sun-awesome-wm-technology-map.md)。对照实验时保留各原文的任务、输入和评分口径。

## 结论

模型的测试协议取决于其下游用途，可以从开环质量、闭环效用和执行诊断三方面验收。

- 按表 1 对照架构与推理时是否显式生成未来。
- 按表 3–4 核查训练数据的动作和接触标注。
- 跨平台复核时保留原研究的任务划分和机型。

## 原文核对

通读第 1–8 节、图 1–6 与表 1–6，覆盖策略、学习型模拟器、视频模型、导航驾驶、数据和评测。

[论文 PDF](https://arxiv.org/pdf/2605.00080v1) · [原文归档](../../sources/papers/sa-2605-00080-world-model-for-robot-learning-a-comprehensive-s_arxiv_2605_00080.md)

## 源码运行时序图

**不适用**。研究产物为综述与分类导航。作者仓由书目 README 构成，关联模型的实现分别归各论文。

> 核对依据（2026-12-09）：<https://ntumars.github.io/wm-robot-survey/>、<https://github.com/NTUMARS/Awesome-World-Model-for-Robotics-Policy>。

## 工程实践

对照表 5–6 时保留 LIBERO 四套任务、RoboTwin 随机化、CALVIN ABCD/ABCDD 与 SIMPLER 机型，空值代表原文未直接报告。长时程、力触觉异频和真实物理验证分别是工程瓶颈。

## 常见误区与局限

表 5–6 汇集已有论文的报告值。训练预算、机器人动作空间和评测协议需要回到各自原文核对。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [原文归档](../../sources/papers/sa-2605-00080-world-model-for-robot-learning-a-comprehensive-s_arxiv_2605_00080.md)
- [官方项目页核对](../../sources/sites/wm-robot-survey-ntumars.md)
- [`sources/papers/sun_awesome_wm_2605_00080_world-model-for-robot-learning-a-compreh.md`](../../sources/papers/sun_awesome_wm_2605_00080_world-model-for-robot-learning-a-compreh.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2605.00080>
- [arXiv PDF](https://arxiv.org/pdf/2605.00080)：已通读摘要、§1（含 Fig. 1–2）、各章节标题；§3–§8 正文以略读为准。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2605.00080)
