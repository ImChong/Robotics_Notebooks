---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2606.17046"
venue: "ECCV 2026 Workshop: 3D in the Era of World Models (non-archival)"
code: https://github.com/cvlab-kaist/Geometric-Action-Model
summary: "We propose the Geometric Action Model (GAM), a language-conditioned manipulation policy that directly repurposes a pretrained geometric foundation model (GFM) as a shared substrate for perception, temporal prediction, an"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2606_17046_geometric-action-model-for-robot-policy.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2606_17046_geometric-action-model-for-robot-policy.md
authors:
  - "Jisang Han"
  - "Seonghu Jeon"
  - "Jaewoo Jung"
  - "René Zurbrügg"
  - "Honggyu An"
  - "Tifanny Portela"
  - "Marco Hutter"
  - "Marc Pollefeys"
  - "Seungryong Kim"
  - "Sunghwan Hong"
institutions: [kaist, eth]
---

# Geometric Action Model for Robot Policy Learning

**Geometric Action Model for Robot Policy Learning** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 373/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.17046v2 作者元数据](https://arxiv.org/abs/2606.17046v2)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2606.17046v2) 中明确匹配的已注册机构：KAIST、ETH Zurich。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

We propose the Geometric Action Model (GAM), a language-conditioned manipulation policy that directly repurposes a pretrained geometric foundation model (GFM) as a shared substrate for perception, temporal prediction, and action decoding.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose the Geometric Action Model (GAM), a language-conditioned manipulation policy that directly repurposes a pretrained geometric foundation model (GFM) as a shared substrate for perception, temporal prediction, and action decoding.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["多视角 RGB 观测 o(t-H+1..t)"] --> B["观测编码器：GFM 浅层 E≤Ls<br/>（原 patch embedding）"]
    B --> C["split layer Ls 的几何 latent Z(Ls)"]
    L["语言指令 ℓ → 文本编码器"] --> P
    S["本体状态 s、上一步动作 a(t-1)<br/>ψs / ψa 投影为 token"] --> P
    C --> P["因果未来预测器 gφ<br/>block-causal self-attention"]
    P --> F["预测未来 latent Z~(Ls)(t+1)"]
    P --> T["预测动作 token ã"]
    T --> R["复制 V 份，按视角拼到几何 token 后"]
    F --> D["GFM 深层 D>Ls<br/>（global attention 同样加因果 mask）"]
    R --> D
    D --> H1["动作头 h_act → 动作块 â"]
    D --> H2["深度头 h_depth → 未来深度图"]
```

图依据：论文 §4（§4.1–4.4）/ Fig.3(a)

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 373/564 |
| 分组 | WAMs |
| 出处 | ECCV 2026 Workshop: 3D in the Era of World Models (non-archival) |
| 论文 | <https://arxiv.org/abs/2606.17046> |
| 代码/项目 | <https://github.com/cvlab-kaist/Geometric-Action-Model> |
| 子类 / 象限 | 三维多视角建模 · 视觉规划与IDM · Q2 · One Model × IDM |

## 核心机制（归纳）

### 策展导读要点

We propose the Geometric Action Model (GAM), a language-conditioned manipulation policy that directly repurposes a pretrained geometric foundation model (GFM) as a shared substrate for perception, temporal prediction, and action decoding.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.17046) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Geometric Action Model for Robot Policy Learning」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **配置与评估入口（`cvlab-kaist/Geometric-Action-Model @ 58bb91e`）**：官方仓库提供 `src/train_robot.py`（支持 DeepSpeed ZeRO-2 多卡训练）与独立 LIBERO-Plus 评测入口 `scripts/run_hf_gam_libero_plus_eval.sh`；运行前须先运行 `scripts/setup_sources.sh` 与 `scripts/setup_libero_plus.sh --download-assets` 备齐预训练初始化权重。

## 源码运行时序图

以下对齐 `cvlab-kaist/Geometric-Action-Model @ 58bb91e` 中训练（`src/train_robot.py`）与 LIBERO-Plus 评测（`scripts/run_hf_gam_libero_plus_eval.sh`）的实际启动链：

```mermaid
sequenceDiagram
    autonumber
    participant CLI as 开发者 shell / DeepSpeed
    participant Setup as scripts/setup_sources.sh & setup_libero_plus.sh
    participant Train as src/train_robot.py
    participant Eval as scripts/run_hf_gam_libero_plus_eval.sh
    participant Sim as LIBERO-Plus + CuRobo 规划/环境

    CLI->>Setup: 下载预训练初始化权重 pretrained-gam.pt 与基准资产
    CLI->>Train: 传入 configs/training/libero_unified/*.yaml 启动策略训练
    Train-->>CLI: 输出联合几何与动作预测权重检查点
    CLI->>Eval: 设置 GAM_EVAL_GPUS 与任务子集运行独立闭环评测
    Eval->>Sim: 执行视角与环境扰动下的策略 rollout 并输出成功率汇总
```

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2606_17046_geometric-action-model-for-robot-policy.md`](../../sources/papers/rcl_awesome_wam_2606_17046_geometric-action-model-for-robot-policy.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2606.17046>
- [arXiv PDF](https://arxiv.org/pdf/2606.17046)：已通读方法部分（实验与附录以略读为准）：§3 Preliminaries、§4 方法（4.1–4.4）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2606.17046)
