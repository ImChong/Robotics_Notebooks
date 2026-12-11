---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2501.18867"
venue: "arXiv 2025"
code: https://github.com/CladernyJorn/UP-VLA
summary: "Unified understanding and prediction model for embodied agents."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2501_18867_up-vla-a-unified-understanding-and-predi.md
sources:
  - ../../sources/papers/sun_awesome_wm_2501_18867_up-vla-a-unified-understanding-and-predi.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# UP-VLA

**UP-VLA: A Unified Understanding and Prediction Model for Embodied Agent** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 206/571** 篇，分组 **62 Joint WAM & Unified VLA-World Models**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Unified understanding and prediction model for embodied agents.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Unified understanding and prediction model for embodied agents.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph S1["阶段一：预测与理解预训练"]
        D1["Bridge 机器人数据<br/>用于未来图像预测"]
        D2["LLaVA-tuning-665k 图文对<br/>用于多模态理解"]
    end
    D1 --> BB["统一 VLM 主干<br/>以 Show-o 初始化，LLM 为 Phi-1.5<br/>全量微调 LLM，冻结各编码器"]
    D2 --> BB
    OBS["当前观测 O_t"] --> E2["VQ-GAN 离散编码器 E2<br/>当前图像 → 离散 token"]
    OBS --> E1["连续编码器 E1 = MLP(ViT)<br/>图像 → 语言嵌入空间"]
    INS["语言指令 L"] --> BB
    E2 --> BB
    E1 --> BB
    BB --> MMU["理解分支：自回归预测下一个语言 token<br/>损失 L_MMU，生成场景描述"]
    BB --> PRE["预测分支：在图像 token 位置直接预测未来图像 token<br/>损失 L_PRE，离散解码器重建 O_t+Δt"]
    MMU -->|"场景描述并入扩展提示 L'"| ACT
    subgraph S2["阶段二：动作微调（继续混合图文数据）"]
        ACT["联合预测 + 理解<br/>(Ô_t+Δt, Â_t:t+Δt) = π(O_t, L')"]
        ACT --> HEAD["动作头：MAP 注意力模块 + 线性层"]
        HEAD --> AOUT["低级动作<br/>位置 MSE，夹爪状态 BCE，损失 L_ACT"]
    end
    BB --> ACT
    PRE -.- ACT
```

图依据：论文 §4.1–§4.4 与 Fig. 3、Fig. 4。总损失为 λ1·L_MMU + λ2·L_PRE + λ3·L_ACT。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 206/571 |
| 分组 | 62 Joint WAM & Unified VLA-World Models |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.18867> |
| 代码/项目 | <https://github.com/CladernyJorn/UP-VLA> |

## 核心机制（归纳）

### 策展导读要点

Unified understanding and prediction model for embodied agents.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.18867) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **62 Joint WAM & Unified VLA-World Models** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「UP-VLA」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **62 Joint WAM & Unified VLA-World Models**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`CladernyJorn/UP-VLA@0794994`）：** 仓内含 76 个源码/配置条目，关键入口为 `models/clip_encoder.py`, `models/training_utils.py`, `policy_models/module/clip.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `CladernyJorn/UP-VLA@0794994`（76 个源码/配置条目；入口文件：`models/clip_encoder.py`, `models/training_utils.py`, `policy_models/module/clip.py`, `policy_models/module/clip_lang_encoder.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "models/training_utils.py (enable_full_determinism, set_seed, EMA"
    participant Runner as "policy_models/rollout/rollout.py"
    participant Repo as "CladernyJorn/UP-VLA Core"
    User->>Entry: 启动执行（bash git clone https://github.com/CladernyJorn/UP-VLA.git）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（policy_models/rollout/rollout.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `CladernyJorn/UP-VLA`（commit `0794994`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2501_18867_up-vla-a-unified-understanding-and-predi.md`](../../sources/papers/sun_awesome_wm_2501_18867_up-vla-a-unified-understanding-and-predi.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2501.18867>
- [arXiv PDF](https://arxiv.org/pdf/2501.18867)：已通读方法部分（实验与附录以略读为准）：§3 Preliminaries、§4 Methodology（4.1 Backbone、4.2 Bridging Visual Prediction and Multi-modal Understanding、4.3 Enhancing Action Learning、4.4 Training Strategy）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2501.18867)
