---
type: entity
tags: [paper, curated-index, awesome-touch, sun254667-touch]
status: complete
updated: 2026-10-06
arxiv: "2604.27224"
venue: "arXiv 2026"
summary: "Hierarchical policy with real-world human demonstrations for tactile-conditioned visuotactile high-level policy; large-scale RL in simulation for tactile-aware whole-body control; zero-shot transfer improves performance"
related:
  - ../entities/awesome-touch.md
  - ../overview/sun-awesome-touch-technology-map.md
  - ../methods/vla.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
  - ../tasks/bimanual-manipulation.md
original:
  - ../../sources/papers/sun_awesome_touch_2604_27224_learning-tactile-aware-quadrupedal-loco.md
sources:
  - ../../sources/papers/sun_awesome_touch_2604_27224_learning-tactile-aware-quadrupedal-loco.md
  - ../../sources/papers/sun_awesome_touch_catalog.md
  - ../../sources/repos/awesome-touch.md
---

# Learning Tactile-Aware Quadrupedal Loco-Manipulation Policies

**Learning Tactile-Aware Quadrupedal Loco-Manipulation Policies** 收录于 [Awesome Touch](https://github.com/sun254667/awesome-touch) **第 031/065** 篇，分组 **52 Reinforcement Learning with Tactile Sensing**。本页是 **清单索引**：给出它在清单中的位置与原文入口，方法细节和量化结果请看原文。

## 一句话定义

Hierarchical policy with real-world human demonstrations for tactile-conditioned visuotactile high-level policy; large-scale RL in simulation for tactile-aware whole-body control; zero-shot transfer improves performance by 28.54%.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VTLA | Vision-Tactile-Language-Action | 视–触–语言–动作策略 |
| WM | World Model | 视触觉前向预测 |
| WAM | World Action Model | 世界–动作联合建模 |
| Sim2Real | Simulation to Real | 仿真到真机迁移 |

## 为什么重要

- Hierarchical policy with real-world human demonstrations for tactile-conditioned visuotactile high-level policy; large-scale RL in simulation for tactile-aware whole-body control; zero-shot transfer improves performance by 28.54%.
- 想横向对照同一分组的其他工作，可以从 [Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md) 逐条展开。
- 顺着列表实体 [Awesome Touch](../entities/awesome-touch.md) 与下方关联的方法 / 任务页，可以接回对应的学习主线。

## 流程总览

```mermaid
flowchart TB
    DEMO["人手持 UMI 夹爪示教（带触觉阵列）"] --> HL["高层触觉感知扩散策略 Diffusion Policy：输入 RGB（CLIP ViT）、夹爪位姿与宽度、触觉描述 s=(接触面积, 接触方向, 接触中心)"]
    HL --> CMD["输出短时域序列：末端位姿目标 + 夹爪宽度 + 触觉目标"]
    subgraph SIM["仿真 RL（Isaac Gym）两阶段课程"]
        S1["阶段一：稳定行走与位姿跟踪（随机基座速度 + 末端目标，IK 转关节目标）"] --> S2["阶段二：触觉感知 loco-manipulation 低层策略（笛卡尔轨迹，可达性函数生成基座速度）"]
    end
    CMD --> LL["低层策略：输入机器人状态历史、触觉反馈、动作历史，跟踪位置与触觉指令"]
    S2 --> LL
    LL --> ACT["四足腿部与机械臂动作（零样本迁移实机）"]
```

图依据：论文 §III-A、§III-B / Fig. 2、Fig. 3

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 031/065 |
| 分组 | 52 Reinforcement Learning with Tactile Sensing |
| 出处 | arXiv 2026 |
| 论文 | <https://arxiv.org/abs/2604.27224> |

## 核心机制（归纳）

### 策展导读要点

Hierarchical policy with real-world human demonstrations for tactile-conditioned visuotactile high-level policy; large-scale RL in simulation for tactile-aware whole-body control; zero-shot transfer improves performance by 28.54%.

本页不复述论文公式与完整实验表；若需工程落地，请回到原文并对照站内相关方法页（见关联页面）。

## 评测与指标

- 本页 **没有搬运** 原文的量化 benchmark 与实机指标。
- 评测口径与具体数值以 [原文 / 项目页](https://arxiv.org/abs/2604.27224) 为准。
- 横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 同分组条目。

## 与其他工作对比

- 本页 **不做** 与具体基线的逐项数值对比；同分组的横向对照请回到 [技术地图](../overview/sun-awesome-touch-technology-map.md) 的 **52 Reinforcement Learning with Tactile Sensing** 分组逐条展开。
- 如果站内已经有这篇的深读页（含机构、实验表与源码运行时序图），请以那一页为准；本页只保留清单要点。
- 与清单内相邻条目孰优孰劣，本页不下结论：Awesome Highlights 可能滞后于论文最新版本，差异应以各自原文的问题设定与评测口径为准。

## 结论

**这一页能给你的是「Learning Tactile-Aware Quadrupedal Loco-Manipulation Policies」在策展清单里的坐标与要点：够你判断要不要去读原文，但不能替代原文。**

- 可确证的只有清单坐标：分组 **52 Reinforcement Learning with Tactile Sensing**，以及 Highlights 点出的问题设定；本页不自行推导新结论。
- 适用边界：本页不能替代原文 PDF；开源状态以项目页实际链接为准（清单可能滞后）。
- 要深读这篇，建议直接从原文入手，再回到下方关联的方法 / 任务页对照。

## 工程实践

- **复现边界：** 本页作为策展清单索引节点，未独立公开可运行官方源码入口（见下方核查说明）；若官方后续发布可运行代码仓再补充入口分析。

### 源码运行时序图

**不适用**：已核对 arXiv:2604.27224 全文与清单记录，原文未提供可运行官方开源代码仓库与执行入口。

## 常见误区与局限
1. 不要把 Awesome 条目的 Highlights 当成完整方法证明——它只是策展导读。
2. 若站内已有这篇的深读页，以那一页为准——本页只是清单入口，不含实验数据。

## 关联页面

- 列表实体：[Awesome Touch](../entities/awesome-touch.md)
- 技术地图：[Awesome Touch 技术地图](../overview/sun-awesome-touch-technology-map.md)
- 方法/任务：[vla.md](../methods/vla.md)、[manipulation.md](../tasks/manipulation.md)

## 参考来源

- [`sources/papers/sun_awesome_touch_2604_27224_learning-tactile-aware-quadrupedal-loco.md`](../../sources/papers/sun_awesome_touch_2604_27224_learning-tactile-aware-quadrupedal-loco.md) — 本条目策展摘录
- [`sources/papers/sun_awesome_touch_catalog.md`](../../sources/papers/sun_awesome_touch_catalog.md) — 列表总表
- [`sources/repos/awesome-touch.md`](../../sources/repos/awesome-touch.md)
- 论文：<https://arxiv.org/abs/2604.27224>
- [arXiv PDF](https://arxiv.org/pdf/2604.27224)：已通读方法部分（实验与附录以略读为准）：§I 引言、§II 相关工作、§III 方法（A、B）、§IV-A 实验设置

## 推荐继续阅读

- [Awesome Touch 仓库](https://github.com/sun254667/awesome-touch)
- [原文](https://arxiv.org/abs/2604.27224)
