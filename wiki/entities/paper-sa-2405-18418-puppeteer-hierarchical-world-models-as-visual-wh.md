---
type: entity
tags: [paper, curated-index, awesome-world-models, sun254667-wm]
status: complete
updated: 2027-01-02
arxiv: "2405.18418"
venue: "arXiv 2024"
code: https://nicklashansen.com/rlpuppeteer
summary: "Hierarchical world models as visual whole-body humanoid controllers."
related:
  - ../entities/awesome-world-models.md
  - ../overview/sun-awesome-wm-technology-map.md
  - ../methods/generative-world-models.md
  - ../methods/model-based-rl.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/papers/sun_awesome_wm_2405_18418_puppeteer-hierarchical-world-models-as-v.md
  - ../../sources/papers/sun_awesome_wm_catalog.md
  - ../../sources/repos/awesome-world-models.md
original: ../../sources/papers/sun_awesome_wm_2405_18418_puppeteer-hierarchical-world-models-as-v.md
authors:
  - "Nicklas Hansen"
  - "Jyothir S"
  - "Vlad Sobal"
  - "Yann LeCun"
  - "Xiaolong Wang"
  - "Hao Su"
---

# Puppeteer

**Puppeteer: Hierarchical World Models as Visual Whole-Body Humanoid Controllers** 收录于 [Awesome World Models](https://github.com/sun254667/awesome-world-models) **第 370/571** 篇，分组 **814 Locomotion & Loco-Manipulation**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

> 署名核对（2027-01-02）：[arXiv:2405.18418v3 作者元数据](https://arxiv.org/abs/2405.18418v3)；论文标题与本节点或对应原文归档核对一致。本次补具名作者名单；机构署名尚待进一步核实，不推断机构。

## 一句话定义

Hierarchical world models as visual whole-body humanoid controllers.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| WM | World Model | 环境前向预测模型 |
| WAM | World Action Model | 世界预测与动作联合建模 |
| VLA | Vision-Language-Action | 视觉–语言–动作策略 |
| MBRL | Model-Based RL | 基于模型的强化学习 |

## 为什么重要

- Hierarchical world models as visual whole-body humanoid controllers.
- 想横向对照同一分组的其他工作，可以从 [Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome World Models](../entities/awesome-world-models.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TD
    A["CMU MoCap 数据（经 MoCapAct 的 836 段，重定向到 56-DoF 人形）"] --> B["预训练低层 Tracking World Model（TD-MPC2，离线 + 在线 50%/50%）"]
    B --> C["冻结的 Tracking Agent：输入本体状态 q_t + 命令 c_t，规划出低层动作"]
    D["本体状态 q_t + 视觉观测 v_t"] --> E["High-level Puppeteering World Model（TD-MPC2，下游任务奖励在线训练）"]
    E -->|"规划输出高层命令 c（参考末端位置）"| C
    C -->|"低层关节动作"| F["人形环境"]
    F --> D
    G["终止预测头 D + 软截断规划 rollout"] -.-> B
    G -.-> E
```

图依据：论文 §3（Fig. 2）、§3.1、§3.2、§3.3。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 370/571 |
| 分组 | 814 Locomotion & Loco-Manipulation |
| 出处 | arXiv 2024 |
| 论文 | <https://arxiv.org/abs/2405.18418> |
| 代码/项目 | <https://nicklashansen.com/rlpuppeteer> |

## 核心机制（归纳）

### 策展导读要点

Hierarchical world models as visual whole-body humanoid controllers.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2405.18418) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-wm-technology-map.md) 的 **814 Locomotion & Loco-Manipulation** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Puppeteer」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **814 Locomotion & Loco-Manipulation**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **分层世界模型训练解耦**：依据 `arXiv:2405.18418`，Puppeteer 先训练低层本体感知跟踪世界模型，再在其固定技能空间上训练高层视觉决策世界模型；清单中 `code` 仅指向项目主页 `https://nicklashansen.com/rlpuppeteer`，部署与环境版本需核对项目页发布的独立仓库。

## 源码运行时序图

> 不适用：本条目 `code` 字段为项目主页 `https://nicklashansen.com/rlpuppeteer`，清单元数据未直接挂载 Git 源码仓库，无本地核实的代码入口可供绘制运行时序图。

## 局限与风险：常见误区

1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome World Models](../entities/awesome-world-models.md)
- 技术地图：[Awesome World Models 技术地图](../overview/sun-awesome-wm-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_wm_2405_18418_puppeteer-hierarchical-world-models-as-v.md`](../../sources/papers/sun_awesome_wm_2405_18418_puppeteer-hierarchical-world-models-as-v.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_wm_catalog.md`](../../sources/papers/sun_awesome_wm_catalog.md) — 列表总表
- [`sources/repos/awesome-world-models.md`](../../sources/repos/awesome-world-models.md)
- 论文：<https://arxiv.org/abs/2405.18418>
- [arXiv PDF](https://arxiv.org/pdf/2405.18418)：已通读方法部分（实验与附录以略读为准）：§1 引言、§2 预备、§3 方法全部；§4 实验与附录略读

## 推荐继续阅读

- [Awesome World Models 仓库](https://github.com/sun254667/awesome-world-models)
- [原文](https://arxiv.org/abs/2405.18418)
