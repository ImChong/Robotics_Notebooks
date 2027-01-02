---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm, awesome-world-action-models-rcl]
status: complete
updated: 2027-01-02
arxiv: "2503.18938"
venue: "arXiv 2025"
code: https://github.com/Little-Podi/AdaWorld
summary: "Learns adaptable world models with latent actions."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/vla.md
sources:
  - ../../sources/papers/sun_awesome_wm_2503_18938_adaworld-learning-adaptable-world-models.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/rcl_awesome_wam_ref_ca883d875395dd7ff120_adaworld-learning-adaptable-world-models.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/sun_awesome_wm_2503_18938_adaworld-learning-adaptable-world-models.md
authors:
  - "Shenyuan Gao"
  - "Siyuan Zhou"
  - "Yilun Du"
  - "Jun Zhang"
  - "Chuang Gan"
institutions: [hkust, mit]
---

# AdaWorld

**AdaWorld: Learning Adaptable World Models with Latent Actions** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 277/571** 篇，分组 **812 Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2503.18938v4 作者元数据](https://arxiv.org/abs/2503.18938v4)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2503.18938v4) 中明确匹配的已注册机构：HKUST、MIT。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Learns adaptable world models with latent actions.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learns adaptable world models with latent actions.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  V["无动作标注的多环境视频"] --> LAE["潜动作自编码器：编码器由 f_t、f_t+1 提取潜动作 ã，解码器由 ã 与 f_t 预测 f_t+1（β-VAE 信息瓶颈）"]
  LAE --> LA["连续潜动作 ã"]
  LA --> WM["动作感知预训练：以 ã 与 K 帧历史（短时记忆）为条件的自回归扩散世界模型，SVD 初始化，逐帧预测"]
  V --> WM
  WM --> AT["动作迁移：从示范视频提取潜动作序列，在新场景首帧上复用"]
  WM --> AD["世界模型适应：同一标签的潜动作取平均并初始化 N 个离散动作后微调；连续动作用轻量 MLP 映射到潜动作"]
  WM --> AC["动作组合与创建：潜动作插值，或收集潜动作并聚类"]
  AD --> VP["视觉规划（Procgen 实验）：CEM 采样动作序列，世界模型预测轨迹，以与目标图像的 RGB 余弦相似度为奖励"]
```

图依据：论文 §2.1–§2.3 / Fig.2、Fig.3、附录 B.4（视觉规划）。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 277/571 |
| 分组 | 812 Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2503.18938> |
| 代码/项目 | <https://github.com/Little-Podi/AdaWorld> |

## 核心机制（归纳）

### 策展导读要点

Learns adaptable world models with latent actions.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2503.18938) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **812 Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AdaWorld」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **812 Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **潜动作预训练 + 少样本连续/离散动作适配**：官方仓（`Little-Podi/AdaWorld @ fe3701e`）将工程流拆为 `lam/` 与 `worldmodel/` 两层：先经 `lam/train.sh`（`lam/main.py`）训练无监督潜动作模型（LAM），再经 `worldmodel/run_train.sh`（`worldmodel/train.py`）构建上下文自适应世界模型，并支持 `run_adaptation_continuous.sh` / `run_adaptation_discrete.sh`（`train_adapt.py`）快速适配真机/仿真控制空间。

## 源码运行时序图

```mermaid
sequenceDiagram
    participant LAM as lam/train.sh (lam/main.py)
    participant WM as worldmodel/run_train.sh (train.py + vwm)
    participant Adapt as worldmodel/train_adapt.py
    participant Eval as worldmodel/eval.py & sample.py

    Note over LAM,Eval: 依据 Little-Podi/AdaWorld @ fe3701e
    LAM->>WM: 训练自监督潜动作词表并导出 LAM 权重至 worldmodel/external/lam
    WM->>WM: 结合上下文条件微调自适应视频世界模型（configs/training/adaworld.yaml）
    WM-->>Adapt: 以少量目标环境交互轨迹通过 fast_init_mlp 对齐连续/离散动作空间
    Adapt-->>Eval: 执行少样本新环境 rollout 采样与 FVD/规划评估
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2503_18938_adaworld-learning-adaptable-world-models.md`](../../sources/papers/sun_awesome_wm_2503_18938_adaworld-learning-adaptable-world-models.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2503.18938>
- [`sources/papers/rcl_awesome_wam_ref_ca883d875395dd7ff120_adaworld-learning-adaptable-world-models.md`](../../sources/papers/rcl_awesome_wam_ref_ca883d875395dd7ff120_adaworld-learning-adaptable-world-models.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- [arXiv PDF](https://arxiv.org/pdf/2503.18938)：已通读方法部分（实验与附录以略读为准）：§2（2.1–2.3）、附录 B（实现细节与 B.4 视觉规划）

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2503.18938)
