---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2603.15257"
venue: "arXiv 2025"
summary: "Safety-Aware Reward-Weighted Flow Matching (SA-RWFM) and Tactile Distillation (TD) framework incorporating distilled tactile token rather than raw sensor feedback."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2603_15257_hapticvla-contact-rich-manipulation-via.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
original: ../../sources/papers/sun_awesome_touch_2603_15257_hapticvla-contact-rich-manipulation-via.md
authors:
  - "Konstantin Gubernatorov"
  - "Mikhail Sannikov"
  - "Ilya Mikhalchuk"
  - "Egor Kuznetsov"
  - "Makar Artemov"
  - "Ogunwoye Faith Oluwatobi"
  - "Marcelino Fernando"
  - "Artem Asanov"
  - "Ziang Guo"
  - "Dzmitry Tsetserukou"
---

# HapticVLA

**HapticVLA: Contact-Rich Manipulation via Vision-Language-Action Model without Inference-Time Tactile Sensing** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 004/065** 篇，分组 **21 Unified Vision-Tactile-Language-Action Frameworks**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.15257v2 作者元数据](https://arxiv.org/abs/2603.15257v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Safety-Aware Reward-Weighted Flow Matching (SA-RWFM) and Tactile Distillation (TD) framework incorporating distilled tactile token rather than raw sensor feedback.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Safety-Aware Reward-Weighted Flow Matching (SA-RWFM) and Tactile Distillation (TD) framework incorporating distilled tactile token rather than raw sensor feedback.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["数据采集：成功与失败（过大抓握力致损坏）演示<br/>语言、视觉、状态 + 触觉图"] --> R["离线触觉奖励<br/>每步 r_t 与 episode 奖励 R_episode（含 risk）"]
    R --> T["SA-RWFM 微调教师 VLA<br/>奖励作为额外条件输入 action expert<br/>样本按奖励加权的 flow matching 损失 + anchor 正则"]
    T --> TA["Stage 1：离线预计算教师动作块 â^T"]
    T --> TI["Stage 2：学生由教师权重初始化<br/>去掉触觉编码器，状态投影只保留本体感觉列"]
    TA --> ST["Stage 3：混合目标训练<br/>ã = (1−α_d)·a_GT + α_d·â^T，α_d = 0.5"]
    TI --> ST
    ST --> S["蒸馏后的学生 VLA<br/>推理时只用视觉 + 状态，预测触觉表征"]
    S --> O["无触觉硬件的 tactile-aware 接触丰富操作"]
```

图依据：论文 §III-A（SA-RWFM）、§III-B（Tactile Distillation）、§III-C / Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 004/065 |
| 分组 | 21 Unified Vision-Tactile-Language-Action Frameworks |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2603.15257> |

## 核心机制（归纳）

### 策展导读要点

Safety-Aware Reward-Weighted Flow Matching (SA-RWFM) and Tactile Distillation (TD) framework incorporating distilled tactile token rather than raw sensor feedback.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.15257) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **21 Unified Vision-Tactile-Language-Action Frameworks** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HapticVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **21 Unified Vision-Tactile-Language-Action Frameworks**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2603.15257](https://arxiv.org/abs/2603.15257) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2603.15257 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2603_15257_hapticvla-contact-rich-manipulation-via.md`](../../sources/papers/sun_awesome_touch_2603_15257_hapticvla-contact-rich-manipulation-via.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2603.15257>
- [arXiv PDF](https://arxiv.org/pdf/2603.15257)：已通读方法部分（实验与附录以略读为准）：§III A/B/C、Fig.2

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2603.15257)
