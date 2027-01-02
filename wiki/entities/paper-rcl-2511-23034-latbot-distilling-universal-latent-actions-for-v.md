---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2511.23034"
venue: "2025"
summary: "LatBot learns scene and motion latents from language-conditioned robot and human manipulation videos, supervises them through future-image and physical-action decoding, then distills them into a VLA student. An action ex"
original: ../../sources/papers/rcl_awesome_wam_2511_23034_latbot-distilling-universal-latent-actio.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2511_23034_latbot-distilling-universal-latent-actio.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
authors:
  - "Zuolei Li"
  - "Xingyu Gao"
  - "Xiaofan Wang"
  - "Jianlong Fu"
institutions: [ucas, microsoft]
---

# LatBot

**LatBot: Distilling Universal Latent Actions for Vision-Language-Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 243/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2511.23034v1 作者元数据](https://arxiv.org/abs/2511.23034v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2511.23034v1 同版本原文署名区](https://arxiv.org/html/2511.23034v1)，核对论文标题；明确匹配的已注册机构：University of Chinese Academy of Sciences、Microsoft Research。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

LatBot learns scene and motion latents from language-conditioned robot and human manipulation videos, supervises them through future-image and physical-action decoding, then distills them into a VLA student. An action expert converts the student's features into executable commands. The strongest evidence concerns do...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- LatBot learns scene and motion latents from language-conditioned robot and human manipulation videos, supervises them through future-image and physical-action decoding, then distills them into a VLA student. An action expert converts the student's features into executable commands. The strongest evidence concerns do...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph LAM["阶段 1：预训练 Latent Action Model（教师）"]
        IN1["多帧观测 V_t:t+k + 任务指令 ℓ<br/>(机器人与人手视频)"] --> F1["VLM f_vlm + 可学习 token<br/>[CP_SCE] / [CP_MOT]"]
        F1 --> ZS["Z_sce：被动场景变化"]
        F1 --> ZM["Z_mot：机器人主动运动"]
        ZS --> DEC["Unified Decoder（SANA 初始化）<br/>逐层双向融合 scene / motion"]
        ZM --> DEC
        DEC --> REC["解码未来帧 V_t+k"]
        DEC --> ACT["解码帧间动作 A_t:t+k"]
    end
    subgraph DIST["阶段 2：知识蒸馏到 VLA 的 VLM（学生）"]
        IN2["首帧 V_1 + 指令 ℓ"] --> STU["学生 VLM：Ẑ_a = f_vlm(ℓ, V_1)"]
        LAMZ["教师 Z_a = f_lam(ℓ, {V_t})<br/>(梯度截断)"] --> LA["Latent Action Alignment Loss L_a<br/>MSE + KL"]
        STU --> LA
        STU --> LR["Reasoning Preservation Loss L_r<br/>下一 token 预测，生成子任务描述"]
        LA --> TOT["L = L_a + λ_r·L_r (λ_r=0.5)"]
        LR --> TOT
    end
    subgraph FT["阶段 3：Action Expert 微调"]
        FEAT["蒸馏后 VLM 特征"] --> AE["Action Expert<br/>(输入噪声 → 动作块)"]
        AE --> OUT["Action chunks<br/>L_ee(MSE) + L_gripper(BCE)"]
    end
    ACT -.->|"预训练得到 LAM"| LAMZ
    TOT --> FEAT
```

图依据：论文 §3.1–3.3 / Fig. 2；阶段间连线为按 §3.3「预训练 LAM 后蒸馏、再微调 Action Expert」的叙述归纳，Action Expert 内部结构论文正文未展开。

## 核心机制（归纳）

### 策展导读要点

LatBot learns scene and motion latents from language-conditioned robot and human manipulation videos, supervises them through future-image and physical-action decoding, then distills them into a VLA student. An action expert converts the student's features into executable commands. The strongest evidence concerns do...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 243/564 |
| 分组 | VLA |
| 出处 | 2025 |
| 论文 | <https://arxiv.org/abs/2511.23034> |
| 子类 / 象限 | 潜动作预训练 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2511.23034) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「LatBot」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **VLA**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2511_23034_latbot-distilling-universal-latent-actio.md`](../../sources/papers/rcl_awesome_wam_2511_23034_latbot-distilling-universal-latent-actio.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2511.23034>
- [arXiv PDF](https://arxiv.org/pdf/2511.23034)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 相关工作、§3.1–3.3 方法、§4.1 实现细节

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2511.23034)
