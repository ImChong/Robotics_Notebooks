---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2504.16680"
code: https://github.com/leggedrobotics/robotic_world_model
venue: "arXiv 2025"
summary: "RWM-U 在静态数据上学习带认知不确定性的机器人世界模型，通过 MOPO-PPO 在不确定性惩罚的潜在环境内更新策略，并验证四足与人形部署。"
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
  - ./robotic-world-model-eth-rsl.md
  - ./paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
sources:
  - ../../sources/papers/sun_awesome_wm_2504_16680_rwm-o-offline-robotic-world-model-learni.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot_arxiv_2504_16680.md
  - ../../sources/sites/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot-project.md
  - ../../sources/papers/rcl_awesome_wam_ref_024007cef3657e49b45b_uncertainty-aware-robotic-world-model-ma.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original:
  - ../../sources/papers/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot_arxiv_2504_16680.md
authors:
  - "Chenhao Li"
  - "Andreas Krause"
  - "Marco Hutter"
institutions: [eth]
---

# RWM-U（RWM-O）

**RWM-O: Offline Robotic World Model – Learning Robotic Policies without a Physics Simulator** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 371/571** 篇，分组 **814 Locomotion & Loco-Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2504.16680v3 作者元数据](https://arxiv.org/abs/2504.16680v3)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2504.16680v3) 中明确匹配的已注册机构：ETH Zurich。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Learning robotic policies without a physics simulator.（arXiv 当前版本题为《Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots》；本页沿用清单所列题名）

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Learning robotic policies without a physics simulator.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    D["离线数据集 D<br/>(o_t, a_t, o_t+1)"] --> WM["自回归训练 RWM-U 世界模型<br/>共享 GRU 特征提取 + 集成预测头 (Eq.1)"]
    WM --> ENS["每个集成成员预测下一观测的高斯分布<br/>方差=aleatoric；成员均值方差=epistemic 不确定性 u"]
    D --> INIT["从 D 采样观测初始化 imagination agents"]
    INIT --> ROLL["用策略 π 与 RWM-U 展开 T 步想象轨迹<br/>预测反馈回模型，不确定性沿时域传播"]
    ENS --> ROLL
    ROLL --> PEN["MOPO-PPO 惩罚奖励<br/>r̃ = r − λu (Eq.5)"]
    PEN --> PPO["PPO 更新策略 π"]
    PPO -->|"下一轮学习迭代"| INIT
    PPO --> DEP["纯离线训练的策略<br/>部署到真实 quadruped / humanoid"]
```

图依据：论文 §4.1–4.2 / Fig.1–2 / Algorithm 1（注：页面标题 RWM-O 对应该 arXiv 号的论文，当前版本标题为 Uncertainty-Aware Robotic World Model Makes Offline Model-Based Reinforcement Learning Work on Real Robots，方法名为 RWM-U + MOPO-PPO；页面题名与方法名 RWM-O 对应 v1，图按现行 v3 作图）

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 371/571 |
| 分组 | 814 Locomotion & Loco-Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2504.16680> |

## 核心机制（归纳）

### 策展导读要点

Learning robotic policies without a physics simulator.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2504.16680) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **814 Locomotion & Loco-Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「RWM-O」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **814 Locomotion & Loco-Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 1 的 ANYmal D 真机得分以 80 万仿真、20 万真机转移达到 0.91±0.03。将真机占比增至 60% 后降至 0.59±0.04。附录表 S10–S11 的模型训练预测长度是 8 步，PPO 想象展开每轮 100 步。

[2504.16680v3 PDF](https://arxiv.org/pdf/2504.16680v3) 的§§3–5，表 1，附录 A 的训练设置。RWM-U 将认知不确定性传播到自回归想象轨迹，MOPO-PPO 再以惩罚后的回报做离线策略更新。论文比较无不确定性模型和混合实采数据。详见[原文归档](../../sources/papers/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot_arxiv_2504_16680.md)。

## 源码运行时序图

**待核对**（针对独立论文页入口）。论文称代码将通过项目页发布；项目页暂未直链专属 RWM-U 仓库，而 ETH RSL 后续在 [`leggedrobotics/robotic_world_model`](https://github.com/leggedrobotics/robotic_world_model)（v2.0）与 Lite 仓提供了统一的 RWM / RWM-U 离线训练入口，完整源码时序见 [ETH RSL Robotic World Model 实体页](./robotic-world-model-eth-rsl.md)。

> 核对依据（2026-12-08）：<https://sites.google.com/view/uncertainty-aware-rwm>、<https://arxiv.org/abs/2504.16680v3>。

## 工程实践

报告静态数据来源与比例，并明确想象 rollout 和实采的范围。区分 RWM-U 与作者早期的在线 RWM。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- [ETH RSL Robotic World Model（RWM / RWM-U 源码与工程页）](./robotic-world-model-eth-rsl.md)
- [Awesome World Models](../entities/awesome-world-models.md)
- [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- [Awesome World-Action Models（RCL）](./paper-rcl-wam-robot-learning-control-survey.md)
- [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot-project.md)
- [原文归档](../../sources/papers/sa-2504-16680-rwm-o-offline-robotic-world-model-learning-robot_arxiv_2504_16680.md)
- [`sources/papers/sun_awesome_wm_2504_16680_rwm-o-offline-robotic-world-model-learni.md`](../../sources/papers/sun_awesome_wm_2504_16680_rwm-o-offline-robotic-world-model-learni.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- [`sources/papers/rcl_awesome_wam_ref_024007cef3657e49b45b_uncertainty-aware-robotic-world-model-ma.md`](../../sources/papers/rcl_awesome_wam_ref_024007cef3657e49b45b_uncertainty-aware-robotic-world-model-ma.md) — RCL 策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — RCL 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- 论文：<https://arxiv.org/abs/2504.16680>
- [arXiv PDF](https://arxiv.org/pdf/2504.16680)：已通读方法部分（实验与附录以略读为准）：摘要、§1、§3 Preliminaries、§4 Approach（4.1–4.2）、Algorithm 1、§5.4 开头
- 编号说明：arXiv 2504.16680 当前版本题为 Uncertainty-Aware Robotic World Model Makes Offline Model-Based RL Work on Real Robots（RWM-U / MOPO-PPO），与页面标题 RWM-O 不一致，图按该编号 PDF 绘制。
- 核对（2026-11-02）：查 arXiv 摘要页版本史：v1（2025-04-23）题 Offline Robotic World Model: Learning Robotic Policies without a Physics Simulator，摘要中方法名 RWM-O；v3（2026-01-08，现行）改题并改称 RWM-U + MOPO-PPO。本页题名对应 v1，流程总览图按 v3 正文绘制，未逐项核对 v1 正文；已补题名变化说明；本次只核对版本史与题名，流程图及方法细节未重读，沿用此前核对。

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2504.16680)
