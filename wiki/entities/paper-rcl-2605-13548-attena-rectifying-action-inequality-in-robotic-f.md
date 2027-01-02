---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2605.13548"
code: "https://github.com/DaojiePENG/AttenA-Plus"
summary: "To rectify this, we introduce AttenA+, an architecture-agnostic framework that prioritizes kinematically critical segments via velocity-driven action attention. Extensive experiments demonstrate that AttenA+ significantl"
original: ../../sources/papers/rcl_awesome_wam_2605_13548_attena-rectifying-action-inequality-in-r.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2605_13548_attena-rectifying-action-inequality-in-r.md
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
  - "Daojie Peng"
  - "Fulong Ma"
  - "Jiahang Cao"
  - "Qiang Zhang"
  - "Xupeng Xie"
  - "Jian Guo"
  - "Ping Luo"
  - "Andrew F. Luo"
  - "Boyu Zhou"
  - "Jun Ma"
institutions: [hkust-gz, hku, ustc, x-humanoid, sustech]
---

# AttenA+

**AttenA+: Rectifying Action Inequality in Robotic Foundation Models** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 226/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.13548v3 作者元数据](https://arxiv.org/abs/2605.13548v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2605.13548v3 同版本原文署名区](https://arxiv.org/html/2605.13548v3)，核对论文标题；明确匹配的已注册机构：HKUST(GZ)、HKU、USTC、X-Humaniod、SUSTech。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

To rectify this, we introduce AttenA+, an architecture-agnostic framework that prioritizes kinematically critical segments via velocity-driven action attention. Extensive experiments demonstrate that AttenA+ significantly elevates the ceilings of current state-of-the-art models.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- To rectify this, we introduce AttenA+, an architecture-agnostic framework that prioritizes kinematically critical segments via velocity-driven action attention. Extensive experiments demonstrate that AttenA+ significantly elevates the ceilings of current state-of-the-art models.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  D["专家轨迹数据集 D\n视觉 + 语言观测 + 动作 a_t"] --> V["速度场\nv_t = ‖a_t^gt‖\n（LIBERO 取前 6 维，不含 gripper）"]
  V --> F["注意力权重函数 F_A\nw_t = F_A(v_t)\n低速 → 高权重，高速 → 低权重\n（inverse / inverse squared / exp decay / log）"]
  F --> CL["权重裁剪\n范围 [1/clip_max, clip_max]"]
  CL --> NM["可选损失归一化\n(1/T) Σ w_t ≈ 1"]
  NM --> LD["判别式 VLA\n速度加权 L1 损失"]
  NM --> LF["流匹配模型（π0 / π0.5）\n速度加权 flow-matching 损失"]
  LD --> TR["照常训练原骨干\n无结构改动、无额外参数"]
  LF --> TR
```

图依据：论文 §3.2–3.3 / Fig.1、Fig.3、Eq.2–5

## 核心机制（归纳）

### 策展导读要点

To rectify this, we introduce AttenA+, an architecture-agnostic framework that prioritizes kinematically critical segments via velocity-driven action attention. Extensive experiments demonstrate that AttenA+ significantly elevates the ceilings of current state-of-the-art models.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

官方仓库 `DaojiePENG/AttenA-Plus` 提供模型推理/评测/部署入口 `attena/velocity_attention.py`（代码检出 `VelocityAttention`）。

```mermaid
sequenceDiagram
    autonumber
    participant CLI as attena/velocity_attention.py
    participant SRV as VelocityAttention
    participant MOD as VelocityAttention
    participant ROB as torch
    CLI->>SRV: Start policy runner via main
    ROB->>SRV: Send multi-view image, state, and task instruction
    SRV->>MOD: Forward world/action model VelocityAttention
    MOD-->>ROB: Return denoised / decoded action chunk for closed-loop step
```

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 226/564 |
| 分组 | VLA |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2605.13548> |
| 代码/项目 | <https://github.com/DaojiePENG/AttenA-Plus> |
| 子类 / 象限 | 训练优化与蒸馏 · 动作策略基础 · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.13548) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「AttenA+」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2605_13548_attena-rectifying-action-inequality-in-r.md`](../../sources/papers/rcl_awesome_wam_2605_13548_attena-rectifying-action-inequality-in-r.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.13548>
- [arXiv PDF](https://arxiv.org/pdf/2605.13548)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3.1–3.3、§4 实验设定

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.13548)
