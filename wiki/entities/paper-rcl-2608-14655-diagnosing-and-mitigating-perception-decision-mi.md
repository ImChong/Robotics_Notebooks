---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.14655"
summary: "To rectify this, we propose Modality Subspace Activation (MSA), a training-free inference-time framework that uses Singular Value Decomposition (SVD) to estimate modal activation strengths."
original: ../../sources/papers/rcl_awesome_wam_2608_14655_diagnosing-and-mitigating-perception-dec.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_14655_diagnosing-and-mitigating-perception-dec.md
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
  - "Hongbo Jiang"
  - "Jie Li"
  - "Yunhang Shen"
  - "Tianyu Xie"
  - "Pingyang Dai"
---

# Diagnosing and Mitigating Perception-Decision Misalignment in Omni-LLMs via M...

**Diagnosing and Mitigating Perception-Decision Misalignment in Omni-LLMs via Modality Subspace Activation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 191/564** 篇，分组 **Major category not recorded**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.14655v1 作者元数据](https://arxiv.org/abs/2608.14655v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

To rectify this, we propose Modality Subspace Activation (MSA), a training-free inference-time framework that uses Singular Value Decomposition (SVD) to estimate modal activation strengths.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To rectify this, we propose Modality Subspace Activation (MSA), a training-free inference-time framework that uses Singular Value Decomposition (SVD) to estimate modal activation strengths.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    BENCH["CausalMSBench（617 条）<br/>压低语言先验、强制多模态依赖"] --> FULL["Omni-LLM 全模态输入 X<br/>视觉 V + 音频 A + 文本 T"]
    BENCH --> PERT["模态扰动 X\\{Mi}<br/>去掉视觉或音频"]
    FULL --> LOG1["选项空间 logits z(X)"]
    PERT --> LOG2["选项空间 logits z(X\\Mi)"]
    LOG1 --> ARR["ARR：top-1 答案是否保持不变<br/>（宏观）"]
    LOG2 --> ARR
    LOG1 --> LAD["LAD：零均值化选项 logits 的<br/>1 - 余弦相似度（微观）"]
    LOG2 --> LAD
    ARR --> CMS["CMS = ((1 - ARR) + LAD) / 2<br/>越低表示感知-决策越错位"]
    LAD --> CMS
    subgraph MSA["Modality Subspace Activation（免训练，推理时）"]
        ANCHOR["与评测集不相交的锚样本<br/>单模态输入取最后隐状态"] --> SVD["按模态做均值中心化 + SVD<br/>取前 k 个奇异向量作模态子空间"]
        SVD --> PROJ["推理时将隐状态 h 投影到各模态子空间<br/>投影 L2 范数 = 激活强度"]
        PROJ --> SORT["按激活强度排序<br/>找出最强与最弱模态"]
        SORT --> REG["h* = h + λ·proj_weak - (1-λ)·proj_strong"]
        REG --> HEAD["送入语言模型头，解码最终选项"]
    end
    CMS -.->|"诊断出低 CMS 后"| MSA
    HEAD -.->|"重新用 ARR/LAD 评估"| ARR
```

图依据：论文 §Method（CMS 诊断：LAD、ARR、CMS；Modality Subspace Activation）/ Fig.2。

## 核心机制（归纳）

### 策展导读要点

To rectify this, we propose Modality Subspace Activation (MSA), a training-free inference-time framework that uses Singular Value Decomposition (SVD) to estimate modal activation strengths.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 191/564 |
| 分组 | Major category not recorded |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.14655> |
| 子类 / 象限 | 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.14655) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Major category not recorded** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Diagnosing and Mitigating Perception-Decision Misalignment in Omni-LLMs via M...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Major category not recorded**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2608_14655_diagnosing-and-mitigating-perception-dec.md`](../../sources/papers/rcl_awesome_wam_2608_14655_diagnosing-and-mitigating-perception-dec.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.14655>
- [arXiv PDF](https://arxiv.org/pdf/2608.14655)：已通读方法部分（实验与附录以略读为准）：Method（LAD / ARR / CMS 定义、Modality Subspace Activation）与 Experimental Settings 开头

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.14655)
