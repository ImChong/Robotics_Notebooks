---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2504.13820"
venue: "arXiv 2025"
code: https://github.com/LeapLabTHU/CheXWorld
summary: "Explores image world modeling for radiograph representation learning."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2504_13820_chexworld-exploring-image-world-modeling.md
sources:
  - ../../sources/papers/sun_awesome_wm_2504_13820_chexworld-exploring-image-world-modeling.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# CheXWorld

**CheXWorld: Exploring Image World Modeling for Radiograph Representation Learning** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 518/571** 篇，分组 **84 Scientific Discovery**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Explores image world modeling for radiograph representation learning.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Explores image world modeling for radiograph representation learning.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IMG["胸部 X 光片"] --> CROP["随机裁出两个 crop：目标 y1、y2"]
    CROP --> CTX["对每个 y_i 施加增强 T_ai(模糊/亮度/对比度/gamma)<br/>再随机遮挡 M_i，得到上下文 x1、x2"]
    CTX --> CE["Context encoder f_θ(仅处理可见 patch)<br/>得 h_x1、h_x2"]
    CROP --> TE["Target encoder f'_θ'<br/>得 h_y1、h_y2"]
    CE --> PRED["Predictor g_φ<br/>以 mask token 为查询，条件为 M_i、a_i、相对位移 Δ"]
    PRED --> L11["同一 crop(x_i→y_i)：局部结构 + 域变化预测"]
    PRED --> L12["跨 crop(x_i→y_j)：全局布局 + 域变化预测"]
    TE --> L11
    TE --> L12
    L11 --> LOSS["L = L1→1 + L2→2 + L1→2 + L2→1<br/>(特征空间 L2 损失)"]
    L12 --> LOSS
```

图依据：论文 §4.1–4.4 / Fig.1(d)（目标编码器的参数更新方式本页未画，以论文为准）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 518/571 |
| 分组 | 84 Scientific Discovery |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.13820> |
| 代码/项目 | <https://github.com/LeapLabTHU/CheXWorld> |

## 核心机制（归纳）

### 策展导读要点

Explores image world modeling for radiograph representation learning.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2504.13820) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **84 Scientific Discovery** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「CheXWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **84 Scientific Discovery**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`LeapLabTHU/CheXWorld@0901027`）：** 仓内含 57 个源码/配置条目，关键入口为 `data_utils/world_model_transform.py`, `train_finetune.py`, `train_finetune_seg.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `LeapLabTHU/CheXWorld@0901027`（57 个源码/配置条目；入口文件：`data_utils/world_model_transform.py`, `train_finetune.py`, `train_finetune_seg.py`, `train_jepa.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "train_finetune.py (validate, train_iter, main)"
    participant Runner as "Model & Rollout Runtime"
    participant Repo as "LeapLabTHU/CheXWorld Core"
    User->>Entry: 启动执行（python train_finetune.py）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Entry->>Repo: 执行核心循环（模型前向 / 状态预测 / 优化）
    Repo-->>User: 输出运行日志、权重检查点或评测结果
```

图依据：仓库 `LeapLabTHU/CheXWorld`（commit `0901027`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2504_13820_chexworld-exploring-image-world-modeling.md`](../../sources/papers/sun_awesome_wm_2504_13820_chexworld-exploring-image-world-modeling.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2504.13820>
- [arXiv PDF](https://arxiv.org/pdf/2504.13820)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3、§4 CheXWorld（4.1–4.4，含 Eq.2–12）、§5 实验设定开头

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2504.13820)
