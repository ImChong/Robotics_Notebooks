---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2412.11673"
venue: "arXiv 2024"
code: https://github.com/Sta8is/DINO-Foresight
summary: "Looks into the future with DINO."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2412_11673_dino-foresight-looking-into-the-future-w.md
sources:
  - ../../sources/papers/sun_awesome_wm_2412_11673_dino-foresight-looking-into-the-future-w.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# DINO-Foresight

**DINO-Foresight: Looking into the Future with DINO** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 109/571** 篇，分组 **44 Latent Space World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Looks into the future with DINO.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Looks into the future with DINO.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["视频帧序列 N = Nc 上下文 + Np 未来"] --> B["冻结 ViT 型 VFM 编码器 (DINOv2-Reg)"]
    B --> C["多层特征按通道拼接 F_concat"]
    C --> D["PCA 降维得到目标特征 F_TRG"]
    D --> E["未来帧 token 替换为可学习 MASK"]
    E --> F["线性嵌入 + 位置编码"]
    F --> G["Masked Feature Transformer: 时间 MSA / 空间 MSA / MLP 层堆叠"]
    G --> H["线性预测层输出未来帧特征"]
    H -. "训练: 仅在未来帧位置做 SmoothL1 损失" .-> D
    H --> I["现成任务头, 无需重训主干"]
    I --> J["语义分割 / 深度 / 表面法向 (DPT)"]
    I --> K["实例分割 (Mask2Former)"]
```

图依据：论文 §3.1-§3.4 / Fig.1-2

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 109/571 |
| 分组 | 44 Latent Space World Models |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2412.11673> |
| 代码/项目 | <https://github.com/Sta8is/DINO-Foresight> |

## 核心机制（归纳）

### 策展导读要点

Looks into the future with DINO.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2412.11673) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **44 Latent Space World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DINO-Foresight」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **44 Latent Space World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`Sta8is/DINO-Foresight@3ccd0f7`）：** 仓内含 13 个源码/配置条目，关键入口为 `Downstream/train_dpt_head.py`, `preprocess_scripts/infer_normals.sh`, `preprocess_scripts/run_depth_cs.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `Sta8is/DINO-Foresight@3ccd0f7`（13 个源码/配置条目；入口文件：`Downstream/train_dpt_head.py`, `preprocess_scripts/infer_normals.sh`, `preprocess_scripts/run_depth_cs.py`, `train.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "Downstream/train_dpt_head.py (parse_list, parse_list_str, parse_"
    participant Runner as "preprocess_scripts/infer_normals.sh"
    participant Repo as "Sta8is/DINO-Foresight Core"
    User->>Entry: 启动执行（bash conda create -n dinof python=3.11）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（preprocess_scripts/infer_normals.sh）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `Sta8is/DINO-Foresight`（commit `3ccd0f7`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2412_11673_dino-foresight-looking-into-the-future-w.md`](../../sources/papers/sun_awesome_wm_2412_11673_dino-foresight-looking-into-the-future-w.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2412.11673>
- [arXiv PDF](https://arxiv.org/pdf/2412.11673)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1-3.4）与 §4.1 实验设定

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2412.11673)
