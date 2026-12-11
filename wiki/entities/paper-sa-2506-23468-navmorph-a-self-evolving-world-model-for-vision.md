---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2026-10-06
arxiv: "2506.23468"
venue: "arXiv 2025"
code: https://github.com/Feliciaxyao/NavMorph
summary: "Self-evolving world model for vision-and-language navigation in continuous environments."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/sun_awesome_wm_2506_23468_navmorph-a-self-evolving-world-model-for.md
sources:
  - ../../sources/papers/sun_awesome_wm_2506_23468_navmorph-a-self-evolving-world-model-for.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
---

# NavMorph

**NavMorph: A Self-Evolving World Model for Vision-and-Language Navigation in Continuous Environments** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 353/571** 篇，分组 **813 Navigation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Self-evolving world model for vision-and-language navigation in continuous environments.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Self-evolving world model for vision-and-language navigation in continuous environments.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph WAN["World-Aware Navigator（推断网络，基于 RSSM）"]
        direction TB
        OBS["观测 o_t（视觉编码器 e_φ → 视觉特征 x_t）<br/>+ 语言指令"] --> POST["后验 q(s_t | o_1:t, a_1:t-1)<br/>MLP 参数化 Gaussian (μ_φ, σ_φ)"]
        ACTE["动作 a_t = Δposition<br/>线性映射为嵌入（训练时用真值动作）"] --> POST
        H["确定性历史 h_t（循环模块）"] --> CEMR
        CEMR["Contextual Evolution Memory (CEM)<br/>余弦相似度检索 top-K 场景特征<br/>h̃_t = (1-α)h_t + αΣμ_k v_k"] --> H2["增强后的确定性状态 h̃_t"]
        H2 --> POST
        H2 -.->|"前向更新 v_k ← (1-β)v_k + β h_t<br/>无需梯度反传，测试时在线进行"| CEMR
    end
    subgraph FAP["Foresight Action Planner（预测网络）"]
        direction TB
        PRI["先验 p(ŝ_t | h_t, ŝ_t-1)<br/>Gaussian (μ_θ, σ_θ)"] --> PA["策略 π_θ(h, ŝ) 预测动作 â"]
        PA --> NXT["f_θ 更新 h，递推 T_p 步<br/>（无需观测）"]
        NXT --> PRI
        NXT --> DEC["视觉解码器 d_θ 重建视觉嵌入 x̂<br/>动作解码器预测 â"]
    end
    H2 --> PRI
    POST --> LOSS
    DEC --> LOSS["训练损失 L = L_W + L_IL<br/>L_W = 重建 ℓ_re + 动作预测 ℓ_ac（含 NDTW 正则、L2）+ γ·KL(后验‖先验)"]
```

图依据：论文 §3.1 World-Aware Navigator、§3.2 Foresight Action Planner、§3.3 训练目标、§3.4 Working Modes / Fig.3（世界模型架构）、Eq.1–6；子图内箭头 H→CEM→h̃ 依 Eq.2–3 文字归纳。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 353/571 |
| 分组 | 813 Navigation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2506.23468> |
| 代码/项目 | <https://github.com/Feliciaxyao/NavMorph> |

## 核心机制（归纳）

### 策展导读要点

Self-evolving world model for vision-and-language navigation in continuous environments.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2506.23468) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **813 Navigation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「NavMorph」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **813 Navigation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **源码核查（`Feliciaxyao/NavMorph@7fb0f4a`）：** 仓内含 38 个源码/配置条目，关键入口为 `run.py`, `vlnce_baselines/models/encoders/clip.py`。

### 源码运行时序图

已浅克隆并核查官方仓库 `Feliciaxyao/NavMorph@7fb0f4a`（38 个源码/配置条目；入口文件：`run.py`, `vlnce_baselines/models/encoders/clip.py`）。

```mermaid
sequenceDiagram
    actor User as "User / CLI"
    participant Entry as "run.py (main, run_exp)"
    participant Runner as "vlnce_baselines/models/encoders/clip.py (LayerNorm, QuickGELU, R"
    participant Repo as "Feliciaxyao/NavMorph Core"
    User->>Entry: 启动执行（bash    # requires running with python 2.7）
    Entry->>Repo: 解析配置与构建数据集 / 模型实例
    Repo-->>Entry: 输出训练权重 / 运行状态或配置环境
    User->>Runner: 调用下游脚本（vlnce_baselines/models/encoders/clip.py）
    Runner->>Repo: 执行前向预测 / 推理采样 / 评测指标计算
    Repo-->>User: 返回评估结果或生成序列输出
```

图依据：仓库 `Feliciaxyao/NavMorph`（commit `7fb0f4a`）目录结构与入口脚本静态核对，未本地执行训练。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2506_23468_navmorph-a-self-evolving-world-model-for.md`](../../sources/papers/sun_awesome_wm_2506_23468_navmorph-a-self-evolving-world-model-for.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2506.23468>
- [arXiv PDF](https://arxiv.org/pdf/2506.23468)：已通读方法部分（实验与附录以略读为准）：§3.1–3.4

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2506.23468)
