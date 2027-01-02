---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2609.02159"
summary: "We propose World-Coherent-Decoding (WCD), a self-verifying test-time planning framework that treats WAM rollouts as falsifiable future--action hypotheses."
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2609_02159_world-coherent-decoding-self-verifying-t.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/papers/rcl_awesome_wam_2609_02159_world-coherent-decoding-self-verifying-t.md
authors:
  - "Chuhan Zhang"
  - "Seiji Ito"
  - "Kenta Hoshino"
  - "Satoshi Ikehata"
  - "Ikuro Sato"
institutions: [nii-japan]
---

# World-Coherent Decoding

**World-Coherent Decoding: Self-Verifying Test-Time Planning for World Action Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 549/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2609.02159v1 作者元数据](https://arxiv.org/abs/2609.02159v1)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2609.02159v1) 中明确匹配的已注册机构：National Institute of Informatics。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

We propose World-Coherent-Decoding (WCD), a self-verifying test-time planning framework that treats WAM rollouts as falsifiable future--action hypotheses.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose World-Coherent-Decoding (WCD), a self-verifying test-time planning framework that treats WAM rollouts as falsifiable future--action hypotheses.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["已执行历史缓存 C_m"] --> B["冻结 WAM 采样 N 个候选：想象未来潜变量 + 动作块"]
    B --> C["视频侧流惊异度 s_surp（预热前）或在线预测器得分 s_pred（预热后）"]
    B --> D["动作侧路径力度 s_a（去噪更新量）"]
    C --> E["各自在 N 个候选间标准化后按 λ_m 融合 c_m,n"]
    D --> E
    E --> F["选 c 最小的候选，执行其动作块"]
    F --> G["真实观测 z_real 到来，与被选想象比较：后向误差 b_m"]
    G --> H["自适应调整融合权重 λ_m+1"]
    G --> I["规划期特征 φ 与误差向量存入回放缓冲区 B"]
    I --> J["在线训练轻量预测器 f_ψ，预测未来想象-现实偏差"]
    J -- "|B| 达到阈值后切换" --> C
    H --> E
```

图依据：论文 §3.1–3.4 / Fig. 3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 549/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2609.02159> |
| 子类 / 象限 | 策略后训练与WM-RL · 高效推理与实时控制 · 四象限外 |

## 核心机制（归纳）

### 策展导读要点

We propose World-Coherent-Decoding (WCD), a self-verifying test-time planning framework that treats WAM rollouts as falsifiable future--action hypotheses.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2609.02159) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「World-Coherent Decoding」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **清单/论文落地检查**：测试时自验证规划（WCD）将 WAM 推演作为可证伪的未来—动作假设分支，落地时需在分支采样数、验证器算力预算与闭环控制频率间设定严格超时上限；目前本条未提供独立源码仓库。

## 源码运行时序图

> 不适用：本条目为基于 `arXiv:2609.02159` 的论文实体节点，清单元数据未附带可运行官方源码仓库，无源码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/rcl_awesome_wam_2609_02159_world-coherent-decoding-self-verifying-t.md`](../../sources/papers/rcl_awesome_wam_2609_02159_world-coherent-decoding-self-verifying-t.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2609.02159>
- [arXiv PDF](https://arxiv.org/pdf/2609.02159)：已通读方法部分（实验与附录以略读为准）：§3 方法（3.1–3.4）；§4 实验与附录仅略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2609.02159)
