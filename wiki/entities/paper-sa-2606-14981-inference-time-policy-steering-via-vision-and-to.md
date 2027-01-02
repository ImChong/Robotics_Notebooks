---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2027-01-02
arxiv: "2606.14981"
venue: "arXiv 2026"
summary: "Visuo-tactile inference-time steering framework formulating multimodal guidance as bi-level optimization; improves overall success by 51% over base policy."
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/papers/sun_awesome_touch_2606_14981_inference-time-policy-steering-via-visio.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
original: ../../sources/papers/sun_awesome_touch_2606_14981_inference-time-policy-steering-via-visio.md
authors:
  - "Yilin Wu"
  - "Zilin Si"
  - "Zeynep Temel"
  - "Oliver Kroemer"
  - "Andrea Bajcsy"
---

# Inference-time Policy Steering via Vision and Touch (ViTaL)

**Inference-time Policy Steering via Vision and Touch (ViTaL)** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 025/065** 篇，分组 **51 Imitation Learning with Tactile Feedback**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2606.14981v1 作者元数据](https://arxiv.org/abs/2606.14981v1)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Visuo-tactile inference-time steering framework formulating multimodal guidance as bi-level optimization; improves overall success by 51% over base policy.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Visuo-tactile inference-time steering framework formulating multimodal guidance as bi-level optimization; improves overall success by 51% over base policy.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    OBS["当前观测 o_t<br/>RGB + GelSight 触觉图像 + 本体状态"]
    ENC["冻结编码器<br/>视觉 DINOv3、触觉 AnyTouch2 → 潜变量 z^v, z^τ"]
    L["任务文本 L<br/>VLM 离线分解为分阶段目标 ℓ^v_p, ℓ^τ_p"]
    POL["预训练扩散策略 π_θ<br/>采样候选动作"]
    WM["视觉-触觉潜在世界模型 p_φ<br/>动作条件下递归预测未来潜变量"]
    OBS --> ENC
    OBS --> POL
    subgraph HI["高层：视觉采样与验证（长视野 H）"]
        ROLL["N 条长视野候选在世界模型中滚动<br/>视觉潜变量解码为 RGB"]
        RV["ROBOMETER 视觉奖励 R_v 打分<br/>选出最优动作模式 ā"]
        ROLL --> RV
    end
    subgraph LO["低层：触觉引导扩散编辑（短视野 h）"]
        PRIOR["取 ā 前 h 步，部分加噪到扩散层级 K"]
        RT["触觉奖励 R_τ<br/>预测触觉潜变量与文本目标的余弦相似度"]
        EDIT["触觉引导反向去噪<br/>在策略先验上叠加 β·R_τ"]
        PRIOR --> EDIT
        RT --> EDIT
    end
    POL --> ROLL
    ENC --> WM
    WM --> ROLL
    L --> RV
    L --> RT
    WM --> RT
    RV --> PRIOR
    EDIT --> ACT["执行精炼后的动作块 a*"]
```

图依据：论文 §4 / Eq.1 与 Fig.1（§4.1 双层优化、§4.2 潜在世界模型、§4.3 验证器、§4.4 推理时优化）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 025/065 |
| 分组 | 51 Imitation Learning with Tactile Feedback |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2606.14981> |

## 核心机制（归纳）

### 策展导读要点

Visuo-tactile inference-time steering framework formulating multimodal guidance as bi-level optimization; improves overall success by 51% over base policy.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2606.14981) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **51 Imitation Learning with Tactile Feedback** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Inference-time Policy Steering via Vision and Touch (ViTaL)」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **51 Imitation Learning with Tactile Feedback**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 工程实践

- 依据 [arXiv:2606.14981](https://arxiv.org/abs/2606.14981) 核对的方法与实验设置进行设计对比；复现前需重点核实输入观测分辨率、控制频率、训练数据配比与真机硬件接口约束。

## 源码运行时序图

**不适用**（经核对 arXiv:2606.14981 PDF 全文与相关归档，截至目前论文未发布可运行的官方开源代码/训练推理脚本或仓库仅含占位 README；工程复现需依据论文方法节自建或等待官方发布）。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2606_14981_inference-time-policy-steering-via-visio.md`](../../sources/papers/sun_awesome_touch_2606_14981_inference-time-policy-steering-via-visio.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2606.14981>
- [arXiv PDF](https://arxiv.org/pdf/2606.14981)：已通读方法部分（实验与附录以略读为准）：§3 问题设定、§4 方法（双层视觉-触觉转向、潜在世界模型、视觉/触觉验证器、推理时优化）；§5 实验与附录略读

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2606.14981)
