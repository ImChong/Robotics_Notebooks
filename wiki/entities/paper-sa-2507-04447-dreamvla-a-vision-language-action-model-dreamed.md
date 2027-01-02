---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2507.04447"
venue: "arXiv 2025"
code: https://github.com/Zhangwenyao1/DreamVLA
summary: "VLA dreamed with comprehensive world knowledge."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2507_04447_dreamvla-a-vision-language-action-model.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2507_04447_dreamvla-a-vision-language-action-model.md
authors:
  - "Wenyao Zhang"
  - "Hongsi Liu"
  - "Zekun Qi"
  - "Yunnan Wang"
  - "Xinqiang Yu"
  - "Jiazhao Zhang"
  - "Runpei Dong"
  - "Jiawei He"
  - "Fan Lu"
  - "He Wang"
  - "Zhizheng Zhang"
  - "Li Yi"
  - "Wenjun Zeng"
  - "Xin Jin"
---

# DreamVLA

**DreamVLA: A Vision-Language-Action Model Dreamed with Comprehensive World Knowledge** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 192/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2507.04447v3 作者元数据](https://arxiv.org/abs/2507.04447v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

VLA dreamed with comprehensive world knowledge.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- VLA dreamed with comprehensive world knowledge.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph IN["多模态输入与编码"]
        L["语言指令 l → CLIP 文本编码（冻结）"]
        V["视觉帧 o_t → Masked Autoencoder 编码<br/>得到时空 patch 表示"]
        S["本体状态 s_t → 卷积 + 全连接状态编码器（可训练）"]
    end
    L --> LLM
    V --> LLM
    S --> LLM
    DQ["可学习 dream 查询<br/>（动态区域 / 深度 / 语义 三个子查询）"] --> LLM
    AQ["action 查询"] --> LLM
    LLM["基于 GPT-2 的统一 Transformer<br/>结构化注意力：三个子查询互不可见，均只看过去上下文"] --> WE["世界嵌入 w(t+n)"]
    LLM --> LA["潜在动作嵌入"]
    subgraph TRAIN["仅训练时使用的预测头（推理时跳过）"]
        WE --> D1["动态区域 f̂(t+n)<br/>CoTracker 提取目标，重建损失"]
        WE --> D2["单目深度 d̂(t+n)<br/>Depth-Anything 作教师，尺度归一化 MSE"]
        WE --> D3["高层语义 ĉ(t+n)<br/>DINOv2 / SAM 特征，InfoNCE 对比损失"]
    end
    LA --> DIT["扩散 Transformer（逆动力学）<br/>由高斯噪声去噪"]
    DIT --> ACT["n 步动作序列 â(t:t+n-1)"]
```

图依据：论文 §3.1–3.4 / Fig.2、Fig.4（预测头仅训练时使用依 Fig.2 图注）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 192/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2507.04447> |
| 代码/项目 | <https://github.com/Zhangwenyao1/DreamVLA> |

## 核心机制（归纳）

### 策展导读要点

VLA dreamed with comprehensive world knowledge.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2507.04447) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DreamVLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **多维世界知识预处理与扩散动作解码**：官方仓（`Zhangwenyao1/DreamVLA @ 2318020`）通过 `data_process/`（`cotrack_extractor.py`、`dino_extractor.py`、`sam_extractor.py`）预先抽取动态区域、语义与深度伪标签，再运行 `train.py` 训练 `DreamVLA` 与 `ActionModel`，评测通过 `eval_calvin.py` / `eval_libero.py` 配合 `action_ensemble.py` 执行。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Prep as data_process/* (cotrack / dino / sam)
    participant Train as train.py -> train_one_epoch_calvin
    participant Model as models/dreamvla_model.py (DreamVLA + ActionModel)
    participant Eval as eval_calvin.py / eval_libero.py (action_ensemble)

    Note over Prep,Eval: 依据 Zhangwenyao1/DreamVLA @ 2318020
    Prep->>Train: 抽取区域 CoTracker 光流轨迹与 DINO/SAM 未来特征目标
    Train->>Model: DDP 下联合优化未来世界知识预测头与扩散动作头（gaussian_diffusion）
    Eval->>Model: 输入单/双视角当前观测与语言指令执行世界想象加动作集成
    Model-->>Eval: 输出闭环执行动作并在 CALVIN / LIBERO 套件汇总成功率
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2507_04447_dreamvla-a-vision-language-action-model.md`](../../sources/papers/sun_awesome_wm_2507_04447_dreamvla-a-vision-language-action-model.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2507.04447>
- [arXiv PDF](https://arxiv.org/pdf/2507.04447)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3 方法（3.1 问题形式化、3.2 模型架构、3.3 世界知识预测、3.4 扩散 Transformer 逆动力学）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2507.04447)
