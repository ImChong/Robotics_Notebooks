---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2608.06008"
summary: "Based on this observation, we introduce Adaptive-WAM, a quality-aware multi-exit planner built on a Wan2.2-5B backbone. On NAVSIM, the adaptive single-trajectory planner achieves 90.8 PDMS; a separate fixed-exit variant"
original: ../../sources/papers/rcl_awesome_wam_2608_06008_adaptive-wam-quality-guided-early-exit-p.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2608_06008_adaptive-wam-quality-guided-early-exit-p.md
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
  - "Sining Ang"
  - "Yuguang Yang"
  - "Yan Wang"
---

# Adaptive-WAM

**Adaptive-WAM: Quality-Guided Early-Exit Planning from Intermediate Video-Diffusion Features** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 282/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2608.06008v2 作者元数据](https://arxiv.org/abs/2608.06008v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Based on this observation, we introduce Adaptive-WAM, a quality-aware multi-exit planner built on a Wan2.2-5B backbone. On NAVSIM, the adaptive single-trajectory planner achieves 90.8 PDMS; a separate fixed-exit variant reaches 92.6 PDMS with 64 proposals.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- Based on this observation, we introduce Adaptive-WAM, a quality-aware multi-exit planner built on a Wan2.2-5B backbone. On NAVSIM, the adaptive single-trajectory planner achieves 90.8 PDMS; a separate fixed-exit variant reaches 92.6 PDMS with 64 proposals.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["前视相机当前帧 I + 文本描述 d(o) + 自车状态 + 导航指令"] --> WAN["Wan2.2-TI2V-5B 条件分支<br/>固定视频噪声索引 s*=17，只做一次视频特征前向"]
    WAN --> EXIT["在选定 DiT 块 ℓ∈{5, 9, 15, 18, 22, 30} 取隐状态 h_ℓ"]
    EXIT --> PROJ["投影 P_ℓ 转为轨迹条件 token"]
    PROJ --> HEAD["独立扩散轨迹头 G_ℓ（5 步 DDIM）生成一条轨迹 τ_ℓ"]
    HEAD --> SC["轨迹质量打分器 S_ϕ（DINOv2-Small + 6 个 MLP 头）<br/>预测 NC/DAC/DDC/TTC/EP/Comf 并合成 Q"]
    SC --> POOL["累计已解码轨迹，缓存分数，取当前最高分 q̂ 对应的 τ̂"]
    POOL --> CHK{"q̂ ≥ 阈值 η 或已到最后一个出口（块 30）？"}
    CHK -->|"是：提前退出"| OUT["返回 τ̂"]
    CHK -->|"否：复用缓存隐状态，只算尚未执行的块"| EXIT
    VID["训练期：未来视频损失 L_vid（LoRA 适配 Wan，仅作表征监督）"] -.-> WAN
    HEAD -.->|"训练损失 L_traj，各出口独立"| TR["训练：L_actor = λ_vid·L_vid + Σ λ_ℓ·L_traj"]
    VID --> TR
```

图依据：论文 Method（Problem and Backbone、Multi-Exit Trajectory Decoding、Training）/ Fig.4 与 Algorithm 1。

## 核心机制（归纳）

### 策展导读要点

Based on this observation, we introduce Adaptive-WAM, a quality-aware multi-exit planner built on a Wan2.2-5B backbone. On NAVSIM, the adaptive single-trajectory planner achieves 90.8 PDMS; a separate fixed-exit variant reaches 92.6 PDMS with 64 proposals.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 282/564 |
| 分组 | WAMs |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2608.06008> |
| 子类 / 象限 | 自动驾驶 · 高效推理与实时控制 · Q3 · Dual-system × 联合预测 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2608.06008) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Adaptive-WAM」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2608_06008_adaptive-wam-quality-guided-early-exit-p.md`](../../sources/papers/rcl_awesome_wam_2608_06008_adaptive-wam-quality-guided-early-exit-p.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2608.06008>
- [arXiv PDF](https://arxiv.org/pdf/2608.06008)：已通读方法部分（实验与附录以略读为准）：Abstract、Introduction、Method（Problem and Backbone、Multi-Exit Trajectory Decoding、Training）

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2608.06008)
