---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-stub]
status: complete
updated: 2026-12-10
venue: "SIGGRAPH MIG 2025"
summary: "隐式贝塞尔运动模型（Implicit Bézier Motion Model, IBMM）提供对生成运动的细粒度空间与时间控制。它针对此前贝塞尔运动模型（BMM）的关键局限——BMM 只能在均匀时间间隔预测一组固定控制点，使艺术家无法做细粒度时间控制（如在时间上移动控制点、或在需要更多细节的区域增加控制点）。IBMM 在训练时隐式学习贝塞尔拟合，支持任意时间控制点，无需对数据预先拟合，并彻底取消「步幅（stride）」概念，使艺术家可在任意帧约束任意末端关节。此外，IBMM 还为用户引入一项新的全局控制：对运动全局缓入/缓出（ease-in/out）的直接手柄——这是首个在生成自然运动时无需人工标注即可全局控制时间的方法。"
original: ../../sources/papers/humanoid_pnb_implicit-bezier-motion-model-for-precise-spatial.md
sources:
  - ../../sources/papers/humanoid_pnb_implicit-bezier-motion-model-for-precise-spatial.md
related:
  - ../overview/paper-notebook-category-14-human-motion.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# Implicit Bézier Motion Model for Precise Spatial and Temporal Control

**Implicit Bézier Motion Model for Precise Spatial and Temporal Control** 收录于 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html)（分类：14_Human_Motion），深读笔记已完成。本页是 **笔记摘要**：要点编译自深读笔记，细节以笔记原文与论文 PDF 为准。

## 一句话定义

隐式贝塞尔运动模型（Implicit Bézier Motion Model, IBMM）提供对生成运动的细粒度空间与时间控制。它针对此前贝塞尔运动模型（BMM）的关键局限——BMM 只能在均匀时间间隔预测一组固定控制点，使艺术家无法做细粒度时间控制（如在时间上移动控制点、或在需要更多细节的区域增加控制点）。IBMM 在训练时隐式学习贝塞尔拟合，支持任意时间控制点，无需对数据预先拟合，并彻底取消「步幅（stride）」概念，使艺术家可在任意帧约束任意末端关节。此外，IBMM 还为用户引入一项新的全局控制：对运动全局缓入/缓出（ease-in/out）的直接手柄——这是首个在生成自然运动时无需人工标注即可全局控制时间的方法。

## 英文缩写速查

| 缩写 | 含义 |
|---|---|
| IBMM | Implicit Bézier Motion Model |
| BMM | （前作）Bézier Motion Model |
| Control Point | 贝塞尔控制点 |
| Stride | 步幅（固定时间间隔，本文取消） |
| Ease-in/out | 缓入/缓出（全局时间控制） |
| End-effector | 末端关节 |

## 为什么重要

- **"任意帧约束任意末端 + 全局控时"是强可控运动表示**，对人形动作编辑/关键帧规划有借鉴；
- **隐式拟合取消步幅**比固定时间网格更灵活，可迁移到机器人轨迹参数化；
- **全局缓入/缓出**对应运动的加减速塑形，与人形动作自然性相关；
- 贝塞尔等紧凑参数化适合作机器人参考轨迹的可控表示。

## 核心机制

1. **隐式贝塞尔拟合**：任意时间控制点、无需预拟合、取消步幅；
2. **任意帧约束任意末端**：细粒度空间控制；
3. **全局缓入/缓出控制**：首个无需人工标注的全局控时；
4. **面向艺术家工作流**：精确时空控制的自然运动生成。

方法拆解（深读笔记小节）：隐式贝塞尔拟合（取消步幅）；任意帧约束任意末端；全局缓入/缓出控制；🧭 整体流程（mermaid）。

```mermaid
flowchart LR
  CTRL["任意时间控制点 + 任意帧末端关节约束"] --> IBMM["隐式贝塞尔拟合<br/>(取消固定 stride，无需数据预拟合)"]
  EASE["全局缓入/缓出控制手柄<br/>(无需人工标注)"] --> IBMM
  IBMM --> MOT["细粒度时空可控的自然运动生成"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 解决什么问题

前作 **BMM** 的时间控制太僵： - 只在**均匀间隔**预测**固定控制点**； - 艺术家**无法**在时间上移动/增加控制点； - 缺**全局时间（缓入/缓出）**控制。

IBMM 要：**任意时间控制点**、**任意帧约束任意末端**、且可**全局控时**，无需人工标注。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 14_Human_Motion |
| 深读笔记 | <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control.html> |
| 作者 | Disney Research Studios（详见项目页） |
| 发表 | 2025 年 12 月（SIGGRAPH MIG 2025） |
| 笔记阅读日期 | 2026-06-21 |

## 实验与评测

- 本页是深读笔记的摘要，没有搬运原文的量化结果；量化 benchmark、消融与实机指标以 **深读笔记与论文 PDF** 为准（链接见 [参考来源](#参考来源)）。

## 结论

**IBMM 真正松开的是时间维度：把贝塞尔拟合改成训练时隐式学习，控制点不再绑死在均匀时间网格上，「步幅」这个概念被整个取消。**

- 关键机制是隐式拟合——无需对数据预先拟合曲线，因而支持任意时间位置的控制点，也支持在需要细节处加密控制点。
- 由此得到的空间控制力是「任意帧约束任意末端关节」，这正是前作 BMM 固定控制点做不到的。
- 另一项新能力是全局缓入/缓出手柄，本页称其为首个在生成自然运动时无需人工标注即可全局控制时间的方法。
- 定位边界要认清：目标是动画艺术家的编辑工作流，不是机器人控制器；对机器人的迁移价值在于「紧凑可控的轨迹参数化」这一思路，而非直接可用的策略。
- 本页为深读笔记编译的笔记摘要（Disney Research Studios，SIGGRAPH MIG 2025），量化对比与消融以深读笔记和论文 PDF 为准。

## 与其他工作对比

- 与 [paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类父节点：[paper-notebook-category-14-human-motion](../overview/paper-notebook-category-14-human-motion.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)
- [Trajectory Optimization（轨迹优化）](../methods/trajectory-optimization.md)：IBMM 通过隐式贝塞尔拟合摆脱均匀时间网格限制，为连续运动轨迹的任意时刻约束与参数化优化提供表达思路。
- [Whole-Body Motion Tracking · 人形全身动作跟踪](../methods/whole-body-motion-tracking.md)：IBMM 支持任意帧末端关节约束与全局时间缓入缓出编辑，可用于生成可控的参考人体运动序列以供下游动作跟踪。

## 参考来源

- [humanoid_pnb_implicit-bezier-motion-model-for-precise-spatial.md](../../sources/papers/humanoid_pnb_implicit-bezier-motion-model-for-precise-spatial.md)
- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control.html>

## 推荐继续阅读

- [机器人论文阅读笔记：Implicit Bézier Motion Model for Precise Spatial and Temporal Control](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control/Implicit_Bezier_Motion_Model_for_Precise_Spatial_and_Temporal_Control.html)
