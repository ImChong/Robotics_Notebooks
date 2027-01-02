---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2302.00111"
venue: "NeurIPS 2023"
summary: "UniPi turns a language instruction and current image into a video plan, refines its timing, then uses a separately trained inverse model to produce robot controls. Simulated manipulation results support compositional and"
related:
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/vla.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2302_00111_learning-universal-policies-via-text-gui.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
  - ../../sources/papers/rcl-2302-00111-learning-universal-policies-via-text-guided-vide_arxiv_2302_00111.md
  - ../../sources/sites/rcl-2302-00111-learning-universal-policies-via-text-guided-vide-project.md
original:
  - ../../sources/papers/rcl-2302-00111-learning-universal-policies-via-text-guided-vide_arxiv_2302_00111.md
authors:
  - "Yilun Du"
  - "Mengjiao Yang"
  - "Bo Dai"
  - "Hanjun Dai"
  - "Ofir Nachum"
  - "Joshua B. Tenenbaum"
  - "Dale Schuurmans"
  - "Pieter Abbeel"
institutions: [mit]
---

# Learning Universal Policies via Text-Guided Video Generation

**Learning Universal Policies via Text-Guided Video Generation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 413/564** 篇，分组 **WAMs**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2302.00111v3 作者元数据](https://arxiv.org/abs/2302.00111v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2302.00111v3) 中明确匹配的已注册机构：MIT。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

UniPi turns a language instruction and current image into a video plan, refines its timing, then uses a separately trained inverse model to produce robot controls. Simulated manipulation results support compositional and multitask transfer. Internet pretraining improves generated real-scene plans, but its reported s...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- UniPi turns a language instruction and current image into a video plan, refines its timing, then uses a separately trained inverse model to produce robot controls. Simulated manipulation results support compositional and multitask transfer. Internet pretraining improves generated real-scene plans, but its reported s...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
  IN["输入：初始观测帧 x0 + 文本指令 c"] --> VP
  subgraph VP["通用视频规划器 ρ(τ | x0, c)"]
    T5["T5 语言特征编码文本"] --> VD
    VD["视频扩散（粗时间分辨率）\n以首帧为显式条件训练\nclassifier-free guidance"] --> SR["时间超分辨率扩散\n将观测帧沿时间平铺 (tiling) 并与含噪帧拼接\n保持环境状态一致"]
  end
  VP --> VID["合成的 H 帧视频计划"]
  VID --> ID["逆动力学模型（小型、任务特定）\n由相邻图像估计动作"]
  ID --> ACT["H 个动作"]
  ACT --> EXE["动作执行\n文中实验用开环控制；\n也可每步重规划（MPC，闭环）"]
```

图依据：论文 §3.1–3.2 / Fig.2（UniPi）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 413/564 |
| 分组 | WAMs |
| 出处 | NeurIPS 2023 |
| 论文 | <https://arxiv.org/abs/2302.00111> |
| 子类 / 象限 | 视觉规划与IDM · Q4 · Dual-system × IDM |

## 核心机制（归纳）

### 策展导读要点

UniPi turns a language instruction and current image into a video plan, refines its timing, then uses a separately trained inverse model to produce robot controls. Simulated manipulation results support compositional and multitask transfer. Internet pretraining improves generated real-scene plans, but its reported s...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2302.00111) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **WAMs** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Learning Universal Policies via Text-Guided Video Generation」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **WAMs**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

论文的执行实验采用开环。Bridge 真实场景视频的 72.6% 到 77.1% 由末帧成功分类器评估。组合规划的逆动力学使用 2 万个有动作标注的视频，和 20 万段视频规划训练数据分开。

[2302.00111v3 PDF](https://arxiv.org/pdf/2302.00111v3) 的§§2–6，表 1–4。UniPi 以语言和当前图像条件生成未来视频，再用任务相关逆动力学从帧间变化恢复动作。不同实验单独报告组合泛化、环境迁移和真实视频生成质量。详见[原文归档](../../sources/papers/rcl-2302-00111-learning-universal-policies-via-text-guided-vide_arxiv_2302_00111.md)。

## 源码运行时序图

**待核对**。AVDC README 指向后续论文 2310.08576。未核实它包含 UniPi 2302.00111 的原始训练和逆动力学执行链。

> 核对依据（2026-12-08）：<https://universal-policy.github.io/unipi/>、<https://github.com/flow-diffusion/AVDC>。

## 工程实践

视频预测质量与成功执行分列。固定评估语言划分和逆动力学训练的数据覆盖范围。

## 常见误区与局限

1. 不要把 Awesome 条目的 Contribution 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/rcl-2302-00111-learning-universal-policies-via-text-guided-vide-project.md)
- [原文归档](../../sources/papers/rcl-2302-00111-learning-universal-policies-via-text-guided-vide_arxiv_2302_00111.md)
- [`sources/papers/rcl_awesome_wam_2302_00111_learning-universal-policies-via-text-gui.md`](../../sources/papers/rcl_awesome_wam_2302_00111_learning-universal-policies-via-text-gui.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2302.00111>
- [arXiv PDF](https://arxiv.org/pdf/2302.00111)：已通读方法部分（实验与附录以略读为准）：§2 背景（扩散模型与条件去噪）、§3 UniPi 方法（3.1 视频规划器、3.2 动作适配）、§4 实验设定开头

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2302.00111)
