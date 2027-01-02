---
type: entity
project_id: driving-drivewam
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2605.28544"
code: https://github.com/chenshi3/DriveWAM
summary: "We present DriveWAM, a driving world-action model that adapts a pretrained video diffusion transformer into an autoregressive video-action policy. To incorporate high-level scene understanding, we introduce scene-evolvin"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
original:
  - ../../sources/papers/ad_top10_2026_drivewam.md
sources:
  - ../../sources/papers/ad_top10_2026_drivewam.md
  - ../../sources/repos/ad_top10_2026_drivewam.md
  - ../../sources/blogs/wechat_shenlan_ai_autonomous_driving_top10_2026.md
  - ../../sources/papers/rcl_awesome_wam_2605_28544_drivewam-video-generative-priors-enable.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
authors:
  - "Chen Shi"
  - "Jinrui Xu"
  - "Shaoshuai Shi"
  - "Kehua Sheng"
  - "Bo Zhang"
  - "Li Jiang"
---

# DriveWAM：视频先验驱动的驾驶世界动作模型（Video-Prior Driving World–Action Model）

**DriveWAM: Video Generative Priors Enable Scalable World-Action Modeling for Autonomous Driving** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 325/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.28544v1 作者元数据](https://arxiv.org/abs/2605.28544v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

We present DriveWAM, a driving world-action model that adapts a pretrained video diffusion transformer into an autoregressive video-action policy. To incorporate high-level scene understanding, we introduce scene-evolving driving guidance, where a frozen VLM produces chunk-specific semantic intent to guide video-act...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We present DriveWAM, a driving world-action model that adapts a pretrained video diffusion transformer into an autoregressive video-action policy. To incorporate high-level scene understanding, we introduce scene-evolving driving guidance, where a frozen VLM produces chunk-specific semantic intent to guide video-act...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph CTX["因果可得条件（决策步 k）"]
        X["最新观测 x_k、近期自车轨迹 a_k、下一段路线指令 c_k"] --> VLM["冻结 VLM（Qwen3-VL-8B）：生成块级语义引导文本 g_k"]
        H["历史 H_k：视频 VAE 潜变量 z_i + 动作 MLP 编码 u_i"]
        E["自车状态 e_k（速度 / 加速度 / 曲率）→ 独立交叉注意力分支"]
    end
    VLM --> DiT
    H --> DiT
    E --> DiT
    DiT["预训练视频 Diffusion Transformer（rectified flow）：块级因果注意力 + 分块对角文本掩码"] --> FW["未来世界建模：生成下一视频块潜变量 ẑ_(k+1)"]
    FW --> ID["逆动力学动作流：以 ẑ_(k+1) 为条件，MLP 动作解码器输出动作块 â_(k+1)"]
    ID --> NEXT["获得下一真实观测后编码并追加，形成 H_(k+1)"]
    NEXT --> MEM
    subgraph MEM["选择性 KV 记忆（仅推理期、免训练）"]
        M1["视频池与动作池分别设预算"] --> M2["保留得分 = λ·相关性 − (1−λ)·冗余度，低分 token 逐出"]
    end
    MEM --> H
```

图依据：论文 §3.1 自回归视频-动作生成（式 1–4）、§3.2 场景演化驾驶引导（式 5）、§3.3 选择性 KV 记忆（式 6–7）/ Fig.1–3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 325/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2605.28544> |
| 代码/项目 | <https://github.com/chenshi3/DriveWAM> |
| 子类 / 象限 | 自动驾驶 · 视觉规划与IDM · 记忆与长时序 · Q2 · One Model × IDM |

## 核心机制（归纳）

### 策展导读要点

We present DriveWAM, a driving world-action model that adapts a pretrained video diffusion transformer into an autoregressive video-action policy. To incorporate high-level scene understanding, we introduce scene-evolving driving guidance, where a frozen VLM produces chunk-specific semantic intent to guide video-act...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.28544) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「DriveWAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方代码、发布资产与固定版本核对](../../sources/repos/autonomous-driving-official-repo-refresh-2026-11-28.md)

- [`sources/papers/rcl_awesome_wam_2605_28544_drivewam-video-generative-priors-enable.md`](../../sources/papers/rcl_awesome_wam_2605_28544_drivewam-video-generative-priors-enable.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.28544>
- [arXiv PDF](https://arxiv.org/pdf/2605.28544)：已通读方法部分（实验与附录以略读为准）：§1 引言、§3.1–3.3 方法；§4 实验仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.28544)


## 2026-11-18 官方原文复核与复现边界

**视频生成先验的世界动作联合建模。** 把历史视频与动作组织为时序潜变量，在预训练视频DiT中联合生成未来视频与动作；冻结VLM提供块级场景引导，选择性KV记忆管理长时上下文。

- **原始指标：** 官方代码提供NAVSIM及PhysicalAI-Autonomous-Vehicles训练与评测入口。
- **开源边界：** 生成画面不是物理精确的交通仿真；KV记忆预算与自回归累积误差会限制长期性能。
- **官方运行入口：** ```python -m src.navsim.process_data --output-path ./data/navsim/trainval```、```bash scripts/drivewam_navsim_train.sh```、```python -m src.navsim.eval```。

### 复核流程图

```mermaid
flowchart LR
  Video[历史视频] --> DiT[视频DiT]
  Actions[历史动作] --> DiT
  VLM[冻结VLM导航引导] --> DiT
  KV[选择性KV记忆] <--> DiT
  DiT --> Future[未来视频块]
  Future --> Action[动作轨迹]
```

## 源码运行时序图（源码入口核对）

```mermaid
sequenceDiagram
  autonumber
  actor Dev as 开发者
  participant Prep as python -m src.navsim.process_data
  participant Train as scripts/drivewam_navsim_train.sh
  participant Model as DriveWAM Video DiT
  participant Eval as python -m src.navsim.eval
  Dev->>Prep: 准备NAVSIM训练数据
  Prep-->>Train: 数据集和视频/动作序列
  Dev->>Train: 启动视频动作联合训练
  Train->>Model: 视频序列和导航提示
  Model-->>Train: 世界动作预测损失
  Dev->>Eval: 设置权重与Navsim数据
  Eval->>Model: 自回归推断
  Model-->>Eval: 轨迹与未来视频
  Eval-->>Dev: NAVSIM指标
```

本次核验是静态分析，不声称在GPU上执行。详见[论文核对](../../sources/papers/ad_top10_2026_drivewam.md)和[代码入口](../../sources/repos/ad_top10_2026_drivewam.md)。

## 工程实践

**官方发布复核（2026-11-28）：** 公开训练与评测分 NAVSIM 和 PhysicalAI-AV 两条链路，模型仓分目录发布相应权重。前者用 navtest metric cache 算 PDM Score，后者有独立评测入口和导航提示。场景演化引导、联合视频–动作生成及选择性 KV 记忆不同于仅在训练期加视觉监督。 对照 [DriveVLA-W0](./paper-sa-2510-12796-drivevla-w0-world-models-amplify-data-scaling-la.md)，不能把这两种机制都简写成“推理先预测一段视频再规划”。

官方运行入口及数据限制见上一节；需按实际硬件与数据版本配置。

## 局限与风险

生成画面不是物理精确的交通仿真；KV记忆预算与自回归累积误差会限制长期性能。
