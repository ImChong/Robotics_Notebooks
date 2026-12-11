---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned]
status: complete
updated: 2026-12-10
venue: "curated"
summary: "GTSAM：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_gtsam-factor-graphs-for-sensor-fusion-in-robotic.md
sources:
  - ../../sources/papers/humanoid_pnb_gtsam-factor-graphs-for-sensor-fusion-in-robotic.md
related:
  - ../overview/paper-notebook-category-09-state-estimation.md
  - ../overview/humanoid-paper-notebooks-index.md
---

# GTSAM

**GTSAM: Factor graphs for Sensor Fusion in Robotics** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：09_State_Estimation）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

## 一句话定义

GTSAM 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论。

## 核心机制

GTSAM：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。

```mermaid
flowchart LR
    A["输入观测/条件信号"] --> B["核心建模与策略/估计模块"]
    B --> C["输出控制动作/状态估计"]
```

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 09_State_Estimation |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/09_State_Estimation/gtsam-factor-graphs-for-sensor-fusion-in-robotic` |

```mermaid
flowchart LR
  IDX["Paper Notebooks PROGRESS.md<br/>(待深读队列)"] --> CAT["09_State_Estimation<br/>分类目录"]
  CAT --> ENTRY["GTSAM 因子图传感融合<br/>(待补充实现与实验)"]
  ENTRY --> REL["关联延伸阅读<br/>机器人状态估计与定位 · 传感器接口与集成"]
```

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页把「因子图做机器人传感器融合」的 GTSAM 收成状态估计方向的待读条目，但它目前不承载任何方法性判断。**

- 深读状态为待撰写：页面没有核心机制、流程与实验区块，量化指标与消融全部缺席。
- 本条目在本库归入 **09_State_Estimation**，且来源标注为 `curated` 而非 arXiv 条目，检索时应从分类页进入。
- 现阶段唯一可靠的用途是待读条目与交叉检索；因子图的具体实现细节需回到 PROGRESS.md 与上游资料。

## 与其他工作对比

- 与 [paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-09-state-estimation](../overview/paper-notebook-category-09-state-estimation.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [机器人状态估计与定位](../methods/robot-state-estimation-workflow.md)：了解传感融合、定位与漂移。
- [机器人传感器接口与集成](../methods/robot-sensor-integration.md)：对照相关方法与适用场景。

## 参考来源

- [humanoid_pnb_gtsam-factor-graphs-for-sensor-fusion-in-robotic.md](../../sources/papers/humanoid_pnb_gtsam-factor-graphs-for-sensor-fusion-in-robotic.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
