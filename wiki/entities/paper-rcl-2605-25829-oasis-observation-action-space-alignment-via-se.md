---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2605.25829"
summary: "We propose OASIS, a visuomotor policy that aligns the intermediate representation with the action space via SE(3)SE(3) end-effector trajectory prediction. Across simulation and real-world experiments, OASIS outperforms V"
original: ../../sources/papers/rcl_awesome_wam_2605_25829_oasis-observation-action-space-alignment.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2605_25829_oasis-observation-action-space-alignment.md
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
  - "Xinzhe Chen"
  - "Sihua Ren"
  - "Liqi Huang"
  - "Haowen Sun"
  - "Mingyang Li"
  - "Zeyang Liu"
  - "Xingyu Chen"
  - "Xuguang Lan"
institutions: [xjtu]
---

# OASIS

**OASIS: Observation-Action Space Alignment via SE(3) Trajectory Prediction for Robotic Manipulation** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 245/564** 篇，分组 **VLA**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2605.25829v2 作者元数据](https://arxiv.org/abs/2605.25829v2)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2605.25829v2 同版本原文署名区](https://arxiv.org/html/2605.25829v2)，核对论文标题；明确匹配的已注册机构：Xi’an Jiaotong University。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

We propose OASIS, a visuomotor policy that aligns the intermediate representation with the action space via SE(3)SE(3) end-effector trajectory prediction. Across simulation and real-world experiments, OASIS outperforms VLA and WAM baselines in success rate and out-of-distribution generalization.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- We propose OASIS, a visuomotor policy that aligns the intermediate representation with the action space via SE(3)SE(3) end-effector trajectory prediction. Across simulation and real-world experiments, OASIS outperforms VLA and WAM baselines in success rate and out-of-distribution generalization.
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    IN["图像观测 o_t + 语言指令 l"] --> ENC
    subgraph ENC["3D-aware Feature Encoder"]
        VL["VLM (Qwen2.5-0.5B 骨干)<br/>视觉隐状态 h_v + 语言隐状态 h_l"]
        DEP["冻结 Depth Anything 3 (DA3 Metric-Large)<br/>度量深度特征 h_d"]
    end
    VL --> CAT["拼接得 3D-aware 表示<br/>h_3D = [h_l, h_v, h_d]"]
    DEP --> CAT
    CAT --> TP["SE(3) Trajectory Predictor<br/>H 个可学习轨迹 query: 自注意力(RoPE) + 对 h_3D 交叉注意力"]
    TP --> HT["位姿监督的隐状态 h_traj"]
    HT --> LIN["线性头: 相机系 SE(3) 轨迹<br/>位置 p + 轴角 theta, Rodrigues 得旋转"]
    HT --> AD["Action Decoder<br/>H 个可学习动作 query 交叉注意力 [h_traj, h_state]"]
    ST["当前末端状态 e_t"] --> SE["线性投影得 h_state"]
    SE --> AD
    AD --> OUT["动作块 A_t: 6-DoF 相对动作 + 夹爪指令"]
    LIN -. "L_traj (L1)" .-> LOSS["总损失 L = 0.1 * L_traj + L_act"]
    OUT -. "L_act (L1)" .-> LOSS
```

图依据：论文 §3.2、§4.1–§4.4 / Fig.2、式(5)–(13)

## 核心机制（归纳）

### 策展导读要点

We propose OASIS, a visuomotor policy that aligns the intermediate representation with the action space via SE(3)SE(3) end-effector trajectory prediction. Across simulation and real-world experiments, OASIS outperforms VLA and WAM baselines in success rate and out-of-distribution generalization.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 245/564 |
| 分组 | VLA |
| 出处 | 见清单 / 原文 |
| 论文 | <https://arxiv.org/abs/2605.25829> |
| 项目页 | <https://npuhandsome.github.io/OASIS_web/> |
| 子类 / 象限 | 未来表征辅助VLA · 扩散与流匹配VLA · 不适用 |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2605.25829) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **VLA** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「OASIS」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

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

- [`sources/papers/rcl_awesome_wam_2605_25829_oasis-observation-action-space-alignment.md`](../../sources/papers/rcl_awesome_wam_2605_25829_oasis-observation-action-space-alignment.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2605.25829>
- [arXiv PDF](https://arxiv.org/pdf/2605.25829)：已通读方法部分（实验与附录以略读为准）：Abstract/Introduction、§3 Problem Formulation、§4 Methodology（4.1–4.4）；§5 实验略读

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2605.25829)
