---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.11605"
summary: "To bridge this gap, we propose ForeWAM, a dynamics-conditioned direct-policy WAM that provides predictive context for action generation without decoding future videos. Without embodied robot data pretraining, the standar"
original: ../../sources/papers/rcl_awesome_wam_2608_11605_foresight-without-seeing-latent-futures.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_11605_foresight-without-seeing-latent-futures.md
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
  - "Jiakai Huang"
  - "Zhongbo Wu"
  - "Siyu Xu"
  - "Zheng Zhang"
  - "Zihan Wang"
  - "Shan You"
  - "Chang Xu"
  - "Tao Huang"
---

# Foresight Without Seeing

**Foresight Without Seeing: Latent Futures for World Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 359/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.11605v2 作者元数据](https://arxiv.org/abs/2608.11605v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To bridge this gap, we propose ForeWAM, a dynamics-conditioned direct-policy WAM that provides predictive context for action generation without decoding future videos. Without embodied robot data pretraining, the standard and accelerated variants of ForeWAM achieve average success rates of 96.7% and 96.9% on LIBERO,...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To bridge this gap, we propose ForeWAM, a dynamics-conditioned direct-policy WAM that provides predictive context for action generation without decoding future videos. Without embodied robot data pretraining, the standard and accelerated variants of ForeWAM achieve average success rates of 96.7% and 96.9% on LIBERO,...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["多相机观测 o + 语言指令 l + 本体状态 p"] --> VAE["视频 VAE 编码<br/>当前帧 latent z_cur（干净）"]
    VAE --> INIT["z_init = [z_cur ; 高斯噪声未来槽 ε_F]"]
    subgraph INF["推理 / 动作条件通路"]
        INIT --> PRE["Video DiT 单次 prefill（σ=1.0）<br/>含可学习 dynamics registers"]
        PRE --> KV["缓存 Future-KV<br/>当前帧、未来槽、registers 的末层 K/V"]
        KV --> ADIT["单层 Action DiT<br/>动作去噪全程重复读取同一缓存"]
        ADIT --> ACT["动作块 a_1:H<br/>不生成未来视频"]
    end
    subgraph TRAIN["仅训练：监督通路（共享参数的第二次 Video DiT 前向）"]
        DEMO["示教未来视频 latent（加噪）<br/>不进入动作条件前向"] --> SUP["Video DiT 监督前向"]
        SUP --> LV["视频 flow matching 损失 L_video"]
        SUP --> DREG["dynamics registers 池化表示 → 投影 g_ψ"]
        TEACH["冻结 LaWAM 教师<br/>从示教前后外部相机观测提取 latent action z_LA"] --> LLA["latent-action 对齐损失"]
        DREG --> LLA
    end
    ADIT -.-> LACT["动作 flow matching 损失 L_action"]
```

图依据：论文 §4 ForeWAM（4.1 Future-KV、4.2 latent-action 塑形、4.3 轻量动作解码、4.4 训练与推理）/ Fig.3。

## 核心机制（归纳）

### 策展导读要点

To bridge this gap, we propose ForeWAM, a dynamics-conditioned direct-policy WAM that provides predictive context for action generation without decoding future videos. Without embodied robot data pretraining, the standard and accelerated variants of ForeWAM achieve average success rates of 96.7% and 96.9% on LIBERO,...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 359/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.11605> |
| 子类 / 象限 | 潜空间预测与JEPA · 视觉规划与IDM · 高效推理与实时控制 · Q4 · Dual-system × IDM |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.11605) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Foresight Without Seeing」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2608_11605_foresight-without-seeing-latent-futures.md`](../../sources/papers/rcl_awesome_wam_2608_11605_foresight-without-seeing-latent-futures.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.11605>
- [arXiv PDF](https://arxiv.org/pdf/2608.11605)：已通读方法部分（实验与附录以略读为准）：§3（预测上下文设计研究）、§4 ForeWAM（4.1-4.4）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.11605)
