---
type: entity
tags: [paper, curated-index, awesome-world-action-models-rcl, rcl-wam-catalog]
status: complete
updated: 2027-01-02
arxiv: "2410.00564"
venue: "2024"
summary: "JOWA learns an Atari world model and distributional Q-function through one shared transformer, then searches short imagined futures to choose actions. Its strongest evidence is improved aggregate game return and data-eff"
original: ../../sources/papers/rcl_awesome_wam_2410_00564_scaling-offline-model-based-rl-via-joint.md
sources:
  - ../../sources/papers/rcl_awesome_wam_2410_00564_scaling-offline-model-based-rl-via-joint.md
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
  - "Jie Cheng"
  - "Ruixi Qiao"
  - "Yingwei Ma"
  - "Binhua Li"
  - "Gang Xiong"
  - "Qinghai Miao"
  - "Yongbin Li"
  - "Yisheng Lv"
institutions: [casia, ucas, alibaba]
---

# Scaling Offline Model-Based RL via Jointly-Optimized World-Action Model Pretr...

**Scaling Offline Model-Based RL via Jointly-Optimized World-Action Model Pretraining** 收录于 [Awesome World-Action Models (RCL)](https://github.com/rcl-robotics/Awesome-World-Action-Models) **第 180/564** 篇，分组 **Foundational work**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2410.00564v4 作者元数据](https://arxiv.org/abs/2410.00564v4)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

> 机构署名复核（2027-01-02）：[arXiv:2410.00564v4 同版本原文署名区](https://arxiv.org/html/2410.00564v4)，核对论文标题；明确匹配的已注册机构：Institute of Automation, Chinese Academy of Sciences、University of Chinese Academy of Sciences、Alibaba Group。仅归一正式署名，不从邮箱、经费、产品名推断；未核定其他机构与逐作者关系。

## 一句话定义

JOWA learns an Atari world model and distributional Q-function through one shared transformer, then searches short imagined futures to choose actions. Its strongest evidence is improved aggregate game return and data-efficient offline adaptation; neither universal game-wise scaling nor unconditional planning optimal...

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WAM | World Action Model | 世界预测与动作生成耦合 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- JOWA learns an Atari world model and distributional Q-function through one shared transformer, then searches short imagined futures to choose actions. Its strongest evidence is improved aggregate game return and data-efficient offline adaptation; neither universal game-wise scaling nor unconditional planning optimal...
- 想横向对照同一分组的其他工作，可以从 [RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World-Action Models](paper-rcl-wam-robot-learning-control-survey.md) 与站内 WAM / VLA 方法页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    subgraph PRE["预训练（§4.3 两阶段）"]
        A["Atari 离线数据：轨迹片段"] --> B["阶段 1：用图像观测训练 VQ-VAE Tokenizer"]
        B --> C["阶段 1：训练 world-part（Transformer + 观测/奖励/终止预测头），损失 L_world，M1 步"]
        C --> D["阶段 2：冻结 VQ-VAE，联合优化 world-action 模型，M2 步"]
        D --> E["总损失 L = β·L_world + L_action<br/>（Q 头：CQL + 分布式 TD）"]
    end
    subgraph ARCH["JOWA 架构（§4.1）"]
        F["图像观测 → K 个离散 token，与动作 token 交错，加任务嵌入"] --> G["共享 Transformer 骨干"]
        G --> H["po / pr / pd：下一观测 token、奖励、终止"]
        G --> I["Q 值头 hQ"]
    end
    subgraph INF["推理时规划（§4.2）"]
        J["当前状态"] --> K["Q 值取 top-K 动作"]
        K --> L["用世界模型想象 H 步，Beam Search 保留 top-K 状态"]
        L --> M["累计回报 + 叶节点 max Q 估计 → 选最优路径首个动作"]
    end
    E --> G
    H --> L
    I --> K
```

图依据：论文 §4.1–4.3 / Fig.1（JOWA 架构）

## 核心机制（归纳）

### 策展导读要点

JOWA learns an Atari world model and distributional Q-function through one shared transformer, then searches short imagined futures to choose actions. Its strongest evidence is improved aggregate game return and data-efficient offline adaptation; neither universal game-wise scaling nor unconditional planning optimal...

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内 [World Action Models（WAM）](../concepts/world-action-models.md) 等概念页。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 180/564 |
| 分组 | Foundational work |
| 出处 | 2024 |
| 论文 | <https://arxiv.org/abs/2410.00564> |
| 子类 / 象限 | 经典WM与模型式RL |

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2410.00564) 为准。
- 横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/rcl-awesome-wam-technology-map.md) 的 **Foundational work** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：清单 Contribution 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Scaling Offline Model-Based RL via Jointly-Optimized World-Action Model Pretr...」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **Foundational work**，以及 Contribution 点出的问题设定；本页不自行推导新结论。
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

- [`sources/papers/rcl_awesome_wam_2410_00564_scaling-offline-model-based-rl-via-joint.md`](../../sources/papers/rcl_awesome_wam_2410_00564_scaling-offline-model-based-rl-via-joint.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2410.00564>
- [arXiv PDF](https://arxiv.org/pdf/2410.00564)：已通读方法部分（实验与附录以略读为准）：§4.1 世界-动作模型、§4.2 可并行规划、§4.3 训练流程

## 推荐继续阅读

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2410.00564)
