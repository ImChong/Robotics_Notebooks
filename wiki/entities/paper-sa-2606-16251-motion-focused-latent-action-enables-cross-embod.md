---
type: entity
tags: [paper, curated-index, awesome-egocentric-vision, sun254667-ego]
status: complete
updated: 2027-01-02
arxiv: "2606.18955"
venue: "arXiv 2026"
summary: "Addresses the absence of action labels in egocentric human manipulation videos for VLA training"
related:
  - ../entities/awesome-egocentric-vision.md
  - ../overview/sun-awesome-ego-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/teleoperation.md
sources:
  - ../../sources/papers/sun_awesome_ego_2606_16251_motion-focused-latent-action-enables-cro.md
  - ../../sources/papers/sun_awesome_ego_catalog.md
  - ../../sources/repos/awesome-egocentric-vision.md
original: ../../sources/papers/sun_awesome_ego_2606_16251_motion-focused-latent-action-enables-cro.md
authors:
  - "Runze Xu"
  - "Yiluo Zhang"
  - "Jian Wang"
  - "Yu Wang"
  - "Jincheng Yu"
---

# Motion-Focused Latent Action Enables Cross-Embodiment VLA Training from Human...

**Motion-Focused Latent Action Enables Cross-Embodiment VLA Training from Human EgoVideos** 收录于 [Awesome Egocentric Vision](https://github.com/sun254667/awesome-egocentric-vision) **第 096/249** 篇，分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.18955v2 作者元数据](https://arxiv.org/abs/2606.18955v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Addresses the absence of action labels in egocentric human manipulation videos for VLA training

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Ego | Egocentric Vision | 第一人称可穿戴视角感知 |
| HOI | Hand–Object Interaction | 手–物交互理解 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| VLM | Vision-Language Model | 视觉–语言模型 |

## 为什么重要

- Addresses the absence of action labels in egocentric human manipulation videos for VLA training
- 想横向对照同一分组的其他工作，可以从 [Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart LR
  subgraph S1["阶段一：Hybrid Disentangled VQ-VAE（无动作标签的人类视频）"]
    V["相隔 1 秒的相邻帧对"] --> ENC["冻结 DINOv2 + 时空 Transformer 编码，查询 Q_act 与 Q_bg"]
    ENC --> VQA["动作码本（16）→ 4 个潜动作 token"]
    ENC --> VQB["背景码本（16）"]
    VQA --> DEC["共享 mask 引导解码器：全量 / 动作消融 / 背景消融三路重建"]
    VQB --> DEC
    SAM["SAM2 分割人手得前景 mask"] --> DEC
  end
  VQA -. "冻结编码器给出目标潜动作序列" .-> PT
  subgraph S2["阶段二：VLM 预训练"]
    PT["Prismatic-7B：图像对 + 语言指令 → 自回归预测潜动作 token（负对数似然）"]
  end
  PT --> AD
  subgraph S3["阶段三：下游适配（约 50 条机器人轨迹）"]
    AD["VLM（LoRA）输出动作 token 隐状态 f_act"] --> CAT["拼接 f_act + DINOv2 特征 f_obs + 本体感觉 f_proprio"]
    CAT --> AE["flow matching Transformer 动作专家（从零训练）"]
    AE --> ACT["机器人动作序列"]
    AD -. "L_intent 交叉熵监督潜动作 token" .-> AD
  end
```

图依据：论文 §III-A–D / Fig.1、Fig.2。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 096/249 |
| 分组 | 27 Embodied AI & Vision-Language-Action Ego-VLA |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.18955> |

## 核心机制（归纳）

### 策展导读要点

Addresses the absence of action labels in egocentric human manipulation videos for VLA training

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.18955) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-ego-technology-map.md) 的 **27 Embodied AI & Vision-Language-Action Ego-VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Motion-Focused Latent Action Enables Cross-Embodiment VLA Training from Human...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **27 Embodied AI & Vision-Language-Action Ego-VLA**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 官方仓将训练拆为三阶段：先通过 `latent_action_model/main.py`（`train.sh`）训练混合解耦 VQ-VAE，再用 Prismatic/OpenVLA 预训练 VLM，最后通过 `experiments/robot/libero/run_libero_eval.py` 在 LIBERO 上评估。

## 源码运行时序图

以下时序基于 `shuiyigong/Motion-Focused-Latent-Action @ fd614f7` 中的 `latent_action_model/main.py` 与 `experiments/robot/libero/run_libero_eval.py` 整理：

```mermaid
sequenceDiagram
    autonumber
    actor Dev as 开发者
    participant LAM as latent_action_model/main.py (LightningCLI)
    participant Mod as genie/model.py (MFLAM)
    participant VLA as prismatic/ (VLM-Action 骨干)
    participant Eval as experiments/robot/libero/run_libero_eval.py

    Dev->>LAM: bash latent_action_model/train.sh 启动潜动作训练
    LAM->>Mod: MFLAM 在 LightningOpenX 数据上训练混合解耦 VQ-VAE
    Dev->>VLA: 加载 Prismatic 7B 骨干与潜动作编码微调策略
    Dev->>Eval: 运行 LIBERO 基准评测脚本
    loop 仿真任务回合
        Eval->>VLA: 传入图像观测与任务指令
        VLA-->>Eval: 返回解码后的机械臂动作并执行 env.step
    end
```

## 关联页面

- 列表实体：[Awesome Egocentric Vision](../entities/awesome-egocentric-vision.md)
- 技术地图：[Awesome Egocentric Vision 技术地图](../overview/sun-awesome-ego-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_ego_2606_16251_motion-focused-latent-action-enables-cro.md`](../../sources/papers/sun_awesome_ego_2606_16251_motion-focused-latent-action-enables-cro.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_ego_catalog.md`](../../sources/papers/sun_awesome_ego_catalog.md) — 列表总表
- [`sources/repos/awesome-egocentric-vision.md`](../../sources/repos/awesome-egocentric-vision.md)
- 论文：<https://arxiv.org/abs/2606.18955>
- 编号核对（2026-11-02）：上游清单登记的 2606.16251 经 arXiv 官方记录核对为《Topological spectral gap, multiscale Weyl's law, and homogenization in high-contrast PDEs》，与本页论文不符；已更正为 2606.18955《Motion-Focused Latent Action Enables Cross-Embodiment VLA Training from Human EgoVideos》。
- [arXiv PDF](https://arxiv.org/pdf/2606.18955)：已通读方法部分（实验与附录以略读为准）：摘要、§I 引言、§II 相关工作、§III 方法（A–D）、§IV 实验设定

## 推荐继续阅读

- [Awesome Egocentric Vision 仓库](https://github.com/sun254667/awesome-egocentric-vision)
- [原文](https://arxiv.org/abs/2606.18955)
