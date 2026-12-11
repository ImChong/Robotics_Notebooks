---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2606.09803"
venue: "arXiv 2026"
summary: "Controlled study of memory mechanisms in action-conditioned world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2606_09803_echo-memory-a-controlled-study-of-memory.md
sources:
  - ../../sources/papers/sun_awesome_wm_2606_09803_echo-memory-a-controlled-study-of-memory.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# Echo-Memory

**Echo-Memory: A Controlled Study of Memory in Action World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 003/571** 篇，分组 **101 Memory Mechanisms**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Controlled study of memory mechanisms in action-conditioned world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Controlled study of memory mechanisms in action-conditioned world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["输入：首帧 + 文本提示 c_text + 相对相机动作 c_act（12 维 RT）"] --> DIT
    HIS["历史观测与位姿"] --> RET["固定 FOV 检索器 R：选出 K-1 帧历史（10% 概率丢弃，仅留锚点帧）"]
    ANC["锚点观测（当前段起始）"] --> CTXSET["上下文集合 C（K 个历史观测）"]
    RET --> CTXSET
    CTXSET --> MEM["记忆模块（四类族，一次只启用一种）：Context / Compression / Spatial / State-Space"]
    MEM --> DIT["共享视频 DiT 骨干（逐帧 VAE 隐变量）：预测速度场，仅对目标帧做 rectified-flow 回归"]
    DIT --> SEG["生成 81 帧视频段，逐段自回归继续"]
    SEG --> HIS
    SEG --> EV["三分支评测"]
    EV --> E1["Replay：沿数据集相机轨迹，PSNR / SSIM / LPIPS"]
    EV --> E2["域内回访：180° 环路，像素 + VLM 一致性"]
    EV --> E3["开放域回访：Qwen Edit 编辑首帧，45° 离开-返回探针，VLM 语义打分"]
```

图依据：论文 §3.1-§3.4 / §4 / §5 / Fig.2、Fig.4（共享记忆接口与评测流程；各记忆族内部结构仅见 Fig.2 概述，未画）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 003/571 |
| 分组 | 101 Memory Mechanisms |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.09803> |

## 核心机制（归纳）

### 策展导读要点

Controlled study of memory mechanisms in action-conditioned world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.09803) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **101 Memory Mechanisms** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Echo-Memory」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **101 Memory Mechanisms**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2606.09803 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2606_09803_echo-memory-a-controlled-study-of-memory.md`](../../sources/papers/sun_awesome_wm_2606_09803_echo-memory-a-controlled-study-of-memory.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2606.09803>
- [arXiv PDF](https://arxiv.org/pdf/2606.09803)：已通读方法部分（实验与附录以略读为准）：§3 Method（Design Space）、§4 Training Protocol、§5 Evaluation 开头

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2606.09803)
