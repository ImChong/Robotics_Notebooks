---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, book, awesome-world-action-models-rcl]
status: complete
updated: 2026-10-06
summary: "Thrun, Burgard, Fox. Essential text on probabilistic methods for robotics."
related:
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
  - paper-rcl-wam-robot-learning-control-survey.md
  - ../overview/rcl-awesome-wam-technology-map.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
  - ../tasks/locomotion.md
sources:
  - ../../sources/repos/pai_awesome_book_029_probabilistic-robotics.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
  - ../../sources/papers/rcl_awesome_wam_ref_47f59ffa32a9f466d486_probabilistic-robotics.md
  - ../../sources/papers/rcl_awesome_wam_catalog.md
  - ../../sources/repos/awesome-world-action-models-rcl.md
original: ../../sources/repos/pai_awesome_book_029_probabilistic-robotics.md
---

# Probabilistic Robotics

**Probabilistic Robotics** 收录于 awesome-physical-ai（natnew）**第 029/384** 条，分组 **Books**。本页是 **清单索引**：给出它在清单中的位置与官方入口，细节以官方文档 / 原文为准。

## 一句话定义

Thrun, Burgard, Fox. Essential text on probabilistic methods for robotics.

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| PAI | Physical AI | 具身/物理智能策展主题 |
| SLAM | Simultaneous Localization and Mapping | 经典感知定位教材主题 |
| MPC | Model Predictive Control | 规划/控制教材主题 |

## 为什么重要

- Thrun, Burgard, Fox. Essential text on probabilistic methods for robotics.
- 想横向对照同一分组的其他工作，可以从 [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) 逐条展开。
- 两份清单合并去重：同一条目只有这一页，出处见下方「参考来源」。

## 核心信息

| 字段 | 内容 |
|------|------|
| 编号 | 029/384 |
| 分组 | Books |
| 来源清单 | natnew |
| 主链接 | <https://mitpress.mit.edu/9780262201629/> |

## 核心原理

Thrun, Burgard, Fox. Essential text on probabilistic methods for robotics.

该条目在 Physical AI 清单中的角色是 **book**，分组 **Books**。本页只给出清单里的问题设定与入口链接，不转载外部营销页或课程大纲。

这一页的用处是从清单跳到可核对的官方入口；机制细节、API 与版本以官方文档为准。

## 工程实践

| 字段 | 内容 |
|------|------|
| 官方入口 | <https://mitpress.mit.edu/9780262201629/> |
| 开源核查 | 归档源自策展清单 `natnew/awesome-physical-ai @ 57063b6`；经典教材专著非开源训练代码库 |

使用前先确认链接指向的是官方仓 / 文档，而不是镜像或过期 fork。

## 源码运行时序图

不适用：《Probabilistic Robotics》为概率机器人学经典教材与理论参考著作，非对应可运行开源软件代码仓。

## 机制与架构图

```mermaid
flowchart LR
    CAT1["awesome-physical-ai (natnew 029/384)"] --> INDEX["Probabilistic Robotics 清单索引页"]
    CAT2["Awesome-World-Action-Models (RCL)"] --> INDEX
    INDEX --> SITE["MIT Press 官方页面 (9780262201629)"]
    SITE --> TOPIC["概率机器人方法基石 (Thrun / Burgard / Fox)"]
    INDEX --> WAM["关联技术线 (世界动作模型 / 操作 / 移动)"]
```

## 局限与风险

- 不要把 Awesome 摘要当成完整方法证明或合规结论。
- 同名 GitHub 仓（natnew vs aichr）条目链接可能不同；以本页主链接与技术地图为准。
- 清单中的实验室 / 硬件 / 人物条目偶发链到错误 org，复现或引用前先打开官方页核对。

## 关联页面

- [awesome-physical-ai（natnew）](../entities/awesome-physical-ai-natnew.md)
- [awesome-physical-ai（aichr）](../entities/awesome-physical-ai-aichr.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Physical AI 策展清单对比](../comparisons/awesome-physical-ai-curated-lists.md)
- [Robot State Estimation Workflow · 机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：聚焦贝叶斯滤波、粒子滤波与概率定位估计，直接对应《概率机器人》的核心理论体系。
- [里程计与激光雷达融合定位](../methods/lidar-odometry-fusion.md)：结合运动模型预测与激光观测校正位姿漂移，是该教材概率建图与定位方法在工程系统中的典型实现。

## 参考来源

- [`sources/repos/pai_awesome_book_029_probabilistic-robotics.md`](../../sources/repos/pai_awesome_book_029_probabilistic-robotics.md) — 本条目策展摘录
- [`sources/repos/awesome-physical-ai-union-catalog.md`](../../sources/repos/awesome-physical-ai-union-catalog.md) — 双清单并集目录
- [sources/repos/awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [sources/repos/awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)
- 主链接：<https://mitpress.mit.edu/9780262201629/>
- [`sources/papers/rcl_awesome_wam_ref_47f59ffa32a9f466d486_probabilistic-robotics.md`](../../sources/papers/rcl_awesome_wam_ref_47f59ffa32a9f466d486_probabilistic-robotics.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录

## 推荐继续阅读

- [natnew/awesome-physical-ai](https://github.com/natnew/awesome-physical-ai)
- [aichr/awesome-physical-ai](https://github.com/aichr/awesome-physical-ai)
- [原文 / 官方入口](https://mitpress.mit.edu/9780262201629/)
