---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2603.06331"
venue: "arXiv 2026 (ICML 2026)"
summary: "Delivers up to 3.7× end-to-end speedups while maintaining 98% rollout quality. Accepted by ICML 2026."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2603_06331_worldcache-accelerating-world-models-for.md
sources:
  - ../../sources/papers/sun_awesome_wm_2603_06331_worldcache-accelerating-world-models-for.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
authors:
  - "Weilun Feng"
  - "Guoxin Fan"
  - "Haotong Qin"
  - "Mingqiang Wu"
  - "Yuqi Li"
  - "Xiangqi Li"
  - "Zhulin An"
  - "Libo Huang"
  - "Dingrui Wang"
  - "Longlong Liao"
  - "Michele Magno"
  - "Yongjun Xu"
  - "Chuanguang Yang"
---

# WorldCache

**WorldCache: Accelerating World Models for Free via Heterogeneous Token Caching** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 016/571** 篇，分组 **103 Efficient & Real-Time Inference**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2603.06331v2 作者元数据](https://arxiv.org/abs/2603.06331v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Delivers up to 3.7× end-to-end speedups while maintaining 98% rollout quality. Accepted by ICML 2026.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Delivers up to 3.7× end-to-end speedups while maintaining 98% rollout quality. Accepted by ICML 2026.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["去噪循环 t = T ... 0: 扩散世界模型 Voyager / Aether, RGB 与深度 latent 拼接"] --> B{"历史缓冲不足 3 次 FULL, 或累计漂移 Eacc 达到阈值 η?"}
    B -- 是 --> C["FULL: 完整运行 Transformer backbone"]
    C --> D["更新历史缓冲, 计算逐 token 曲率 κ, 按分位数分为 stable / linear / chaotic"]
    D --> E["重置 k 与 Eacc"]
    B -- 否 --> F["CACHE: 异构 token 预测"]
    F --> F1["stable token: 复用上次 FULL 输出"]
    F --> F2["linear token: 一阶线性外推"]
    F --> F3["chaotic token: 阻尼更新, 混合最近两个速度"]
    F1 --> G["计算 chaotic token 的曲率归一化漂移 E(t), 累加进 Eacc"]
    F2 --> G
    F3 --> G
    E --> H["scheduler 更新到 z(t-1)"]
    G --> H
    H --> A
```

图依据：论文 §3、§4.1–4.3（Fig. 3–5, Algorithm 1）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 016/571 |
| 分组 | 103 Efficient & Real-Time Inference |
| 出处 | arXiv 2026 (ICML 2026) |
| 论文 | <https://arxiv.org/abs/2603.06331> |

## 核心机制（归纳）

### 策展导读要点

Delivers up to 3.7× end-to-end speedups while maintaining 98% rollout quality. Accepted by ICML 2026.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2603.06331) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **103 Efficient & Real-Time Inference** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「WorldCache」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **103 Efficient & Real-Time Inference**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2603.06331 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2603_06331_worldcache-accelerating-world-models-for.md`](../../sources/papers/sun_awesome_wm_2603_06331_worldcache-accelerating-world-models-for.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2603.06331>
- [arXiv PDF](https://arxiv.org/pdf/2603.06331)：已通读方法部分（实验与附录以略读为准）：§3、§4（Preliminaries 与 WorldCache 方法）、§5.1 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2603.06331)
