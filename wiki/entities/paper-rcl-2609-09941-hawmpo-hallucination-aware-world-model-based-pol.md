---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2609.09941"
venue: "2026"
summary: "HaWMPO post-trains OpenVLA-OFT inside a frozen video world model. A separate hallucination detector discounts rewards assigned to unreliable imagined action chunks before GRPO updates the policy. Table 1 reports 63.7% av"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2609_09941_hawmpo-hallucination-aware-world-model-b.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2609_09941_hawmpo-hallucination-aware-world-model-b.md
authors:
  - "Zengjue Chen"
  - "Peidong Liu"
  - "Jiawei Li"
  - "Qi Wang"
institutions: [jilin-university]
---

# HaWMPO

**HaWMPO: Hallucination-Aware World Model-based Policy Optimization for Generalist Robot Policy** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 380/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2609.09941v1 作者元数据](https://arxiv.org/abs/2609.09941v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.09941v1) 中明确匹配的已注册机构：Jilin University。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

HaWMPO post-trains OpenVLA-OFT inside a frozen video world model. A separate hallucination detector discounts rewards assigned to unreliable imagined action chunks before GRPO updates the policy. Table 1 reports 63.7% average LIBERO success, but gains vary by suite and the penalty-selection description is inconsiste...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- HaWMPO post-trains OpenVLA-OFT inside a frozen video world model. A separate hallucination detector discounts rewards assigned to unreliable imagined action chunks before GRPO updates the policy. Table 1 reports 63.7% average LIBERO success, but gains vary by suite and the penalty-selection description is inconsiste...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["预训练 VLA 策略 π_θ<br/>输出动作块 action chunk"] --> B["动作条件世界模型 M_φ<br/>输入当前帧 + 初始参考帧 + 动作块<br/>生成后续 8 帧"]
    B --> C["8 个并行想象环境 rollout<br/>VLA 基于生成帧继续输出下一动作块"]
    C --> D["Reward model R：由生成图像预测每块原始奖励 R"]
    C --> E["Hallucination-Aware Model（HAM）<br/>输入预测块、动作、当前帧、锚点图像 I0<br/>输出块级幻觉分数 H"]
    D --> F["Reward-Soft 调制<br/>R̂ = (1 − α·H)·R"]
    E --> F
    F --> G["GRPO：组内归一化优势 + KL 正则<br/>更新 π_θ"]
    G -.->|"进入下一轮迭代"| A
    subgraph HAMTRAIN["HAM 训练（离线）"]
        H1["已记录动作生成视频块<br/>对比真实观测序列"] --> H2["四项指标：DINOv3 相似度、深度一致性、<br/>光流轨迹一致性、MUSIQ 画质"]
        H2 --> H3["min-max 归一化后得幻觉目标 h*"]
        H3 --> H4["冻结 DINOv3 + 4 层 Fusion Transformer<br/>+ 可学习 query + MLP + Sigmoid<br/>MSE 训练"]
    end
    H4 -.-> E
```

图依据：论文 §3.1–3.3 / Fig.1、Fig.2、Algorithm 1（式 1–7）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 380/564 |
| 分组 | WAMs |
| 出处 | 2026 |
| 论文 | <https://arxiv.org/abs/2609.09941> |
| 子类 / 象限 | 策略后训练与WM-RL · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

HaWMPO post-trains OpenVLA-OFT inside a frozen video world model. A separate hallucination detector discounts rewards assigned to unreliable imagined action chunks before GRPO updates the policy. Table 1 reports 63.7% average LIBERO success, but gains vary by suite and the penalty-selection description is inconsiste...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2609.09941) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「HaWMPO」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **清单/论文落地检查**：按 `arXiv:2609.09941` 在冻结视频世界模型内使用 GRPO 后训练 OpenVLA-OFT 时，须对齐幻觉检测器的不确定性阈值与奖励折扣系数（注意原文惩罚项超参描述存在不一致之处），并在实机/高保真仿真回验安全边界；目前未提供官方代码。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2609.09941` 的论文实体节点，清单元数据未提供可运行官方源码仓库，无代码调用入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2609_09941_hawmpo-hallucination-aware-world-model-b.md`](../../sources/papers/rcl_awesome_wam_2609_09941_hawmpo-hallucination-aware-world-model-b.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2609.09941>
- [arXiv PDF](https://arxiv.org/pdf/2609.09941)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3.1–3.3（含 Algorithm 1）；§4 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2609.09941)
