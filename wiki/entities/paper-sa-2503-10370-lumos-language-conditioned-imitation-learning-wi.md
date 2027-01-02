---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2503.10370"
venue: "arXiv 2025"
code: https://github.com/nematoli/lumos
summary: "Language-conditioned imitation learning with world models."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_10370_lumos-language-conditioned-imitation-lea.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2503_10370_lumos-language-conditioned-imitation-lea.md
authors:
  - "Iman Nematollahi"
  - "Branton DeMoss"
  - "Akshay L Chandra"
  - "Nick Hawes"
  - "Wolfram Burgard"
  - "Ingmar Posner"
---

# LUMOS

**LUMOS: Language-Conditioned Imitation Learning with World Models** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 305/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2503.10370v1 作者元数据](https://arxiv.org/abs/2503.10370v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Language-conditioned imitation learning with world models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Language-conditioned imitation learning with world models.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
  subgraph ph1["阶段一：从无标注 play 数据学世界模型"]
    A["无标注 play 数据集 D"] --> B["RSSM 世界模型<br/>循环状态 + 后验 / 先验随机状态 + 图像解码器"]
    B --> C["最小化负变分下界<br/>重构损失 + KL"]
  end
  subgraph ph2["阶段二：在世界模型潜空间内训练 actor-critic"]
    D["想象轨迹（用先验状态）"] --> E["内在奖励：潜空间中与专家潜状态轨迹的相似度"]
    F["seq2seq CVAE 潜在 plan 编码<br/>plan 识别器 / plan 提议器，最小化 L_KL"] --> G["目标条件 actor πθ 与 critic vψ<br/>世界模型冻结"]
    H["世界模型潜特征与语言特征对比对齐 L_contrast"] --> G
    E --> G
  end
  C --> D
  subgraph inf["推理"]
    I["语言指令 + 当前观测"] --> J["语言条件策略 πθ(a|s,l)"]
    J --> K["真实环境动作"]
  end
  G --> J
```

图依据：论文 §IV LUMOS（A. 世界模型、B. Behavior Learning，Eq. 1-6）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 305/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.10370> |
| 代码/项目 | <https://github.com/nematoli/lumos> |

## 核心机制（归纳）

### 策展导读要点

Language-conditioned imitation learning with world models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.10370) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LUMOS」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **世界模型与想象空间策略解耦训练**：官方仓（`nematoli/lumos @ 1d23fbe`）先以 `scripts/preprocess_calvin_dataset.py` 与 `scripts/train_wm.py`（`config/train_wm.yaml`）训练 `lumos/world_models` RSSM 世界模型，再通过 `scripts/featurizer.py`、`scripts/train_ag.py`（`config/train_ag.yaml`）在想象 rollout 中优化 `actor_critic` 行为策略，最后由 `scripts/evaluate_policy.py` 执行 CALVIN 评测。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant Prep as scripts/preprocess_calvin_dataset.py
    participant WM as scripts/train_wm.py & lumos/world_models
    participant AG as scripts/train_ag.py & lumos/behavior_models
    participant Eval as scripts/evaluate_policy.py

    Note over Prep,Eval: 依据 nematoli/lumos @ 1d23fbe
    Prep->>WM: 生成 CALVIN 多视角/语言特征分片供 wm_disk_dataset 读取
    WM->>WM: 依据 config/train_wm.yaml 训练潜空间世界模型（RSSM）
    WM-->>AG: featurizer.py 导出世界模型潜特征并冻结编码
    AG->>AG: 依据 config/train_ag.yaml 在想象 rollout 中训练 actor_critic 与 goal_encoders
    AG-->>Eval: 加载评估 checkpoint 在 CALVIN 长程任务上测量成功率
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_10370_lumos-language-conditioned-imitation-lea.md`](../../sources/papers/sun_awesome_wm_2503_10370_lumos-language-conditioned-imitation-lea.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.10370>
- [arXiv PDF](https://arxiv.org/pdf/2503.10370)：已通读方法部分（实验与附录以略读为准）：§III 问题表述、§IV 方法，实验结果与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.10370)
