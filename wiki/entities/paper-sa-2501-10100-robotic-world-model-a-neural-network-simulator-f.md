---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2501.10100"
venue: "arXiv 2025"
summary: "Neural network simulator for robust policy optimization in robotics."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2501_10100_robotic-world-model-a-neural-network-sim.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
  - ../../sources/papers/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f_arxiv_2501_10100.md
  - ../../sources/sites/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f-project.md
original:
  - ../../sources/papers/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f_arxiv_2501_10100.md
authors:
  - "Chenhao Li"
  - "Andreas Krause"
  - "Marco Hutter"
institutions: [eth]
---

# Robotic World Model

**Robotic World Model: A Neural Network Simulator for Robust Policy Optimization in Robotics** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 372/571** 篇，分组 **814 Locomotion & Loco-Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2501.10100v5 作者元数据](https://arxiv.org/abs/2501.10100v5)，论文标题与本节点或对应原文归档一致；[同版本原文署名区](https://arxiv.org/html/2501.10100v5) 中明确匹配的已注册机构：ETH Zurich。仅计可从明确署名字段归一的机构，未核实全部单位或逐作者关系，不根据邮箱、资助、产品名推断。

## 一句话定义

Neural network simulator for robust policy optimization in robotics.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Neural network simulator for robust policy optimization in robotics.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["策略 πθ 与环境交互<br/>采集观测-动作对"] --> B["回放缓冲区 D"]
    B --> C["自回归训练 RWM pϕ<br/>历史 M 步 + 预测 N 步<br/>多步预测损失 Eq.2"]
    C --> D1["GRU 世界模型<br/>内层自回归更新隐状态<br/>外层回灌预测观测"]
    B --> E["从 D 采样初始化<br/>想象智能体"]
    D1 --> F["想象 rollout T 步<br/>πθ 条件于预测观测 o′"]
    E --> F
    F --> G["由想象观测与特权信息<br/>计算奖励"]
    G --> H["MBPO-PPO 更新 πθ"]
    H --> A
    H -.-> I["零样本迁移到<br/>ANYmal D / Unitree G1 实机"]
```

图依据：论文 §3.2-3.3、Algorithm 1、Fig. 2 / Fig. S7；实机迁移见 §4.4。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 372/571 |
| 分组 | 814 Locomotion & Loco-Manipulation |
| 出处 | arXiv 2025 |
| 论文 | <https://arxiv.org/abs/2501.10100> |

## 核心机制（归纳）

### 策展导读要点

Neural network simulator for robust policy optimization in robotics.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2501.10100) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **814 Locomotion & Loco-Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Robotic World Model」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **814 Locomotion & Loco-Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 原文核对

表 1 的真机跟踪奖励为 MBPO-PPO 0.90±0.04，高保真模拟器 PPO 为 0.90±0.03。附录 A.4 说明世界模型在线微调在单个仿真环境中完成，真机用于零样本部署，在线训练平均发生超过 20 次失败。

[2501.10100v5 PDF](https://arxiv.org/pdf/2501.10100v5) 的§§3–6，算法 1、表 1、噪声与真机迁移。双自回归学习同时处理跨时间滚动和单步状态的随机性，使用模拟轨迹优化策略。噪声与部分可观测性是单独评测因素。详见[原文归档](../../sources/papers/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f_arxiv_2501_10100.md)。

## 源码运行时序图

**待核对**。作者页可读取模型和真机演示，未核实双自回归世界模型训练与策略优化的对应仓库。

> 核对依据（2026-12-08）：<https://sites.google.com/view/roboticworldmodel>、<https://arxiv.org/abs/2501.10100v5>。

## 工程实践

核对状态转移、训练耗时及单步推理各自的单位。硬件跟踪奖励只代表对应机器人和速度分布。

## 常见误区与局限

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [官方项目页与开放状态](../../sources/sites/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f-project.md)
- [原文归档](../../sources/papers/sa-2501-10100-robotic-world-model-a-neural-network-simulator-f_arxiv_2501_10100.md)
- [`sources/papers/sun_awesome_wm_2501_10100_robotic-world-model-a-neural-network-sim.md`](../../sources/papers/sun_awesome_wm_2501_10100_robotic-world-model-a-neural-network-sim.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2501.10100>
- [arXiv PDF](https://arxiv.org/pdf/2501.10100)：已通读方法部分（实验与附录以略读为准）：§3（3.1-3.3）、§4.4、§5 与 Algorithm 1；§4.1-4.3 略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2501.10100)
