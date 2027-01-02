---
type: entity
tags: [paper, humanoid-paper-notebooks, paper-notebook-planned, mit]
status: complete
updated: 2027-01-02
arxiv: "2104.09025"
summary: "The MIT Humanoid Robot：列入 Paper Notebooks PROGRESS.md 待深读清单；深读笔记完成后补成完整摘要。"
original: ../../sources/papers/humanoid_pnb_the-mit-humanoid-robot-design-motion-planning-an.md
sources:
  - ../../sources/papers/humanoid_pnb_the-mit-humanoid-robot-design-motion-planning-an.md
related:
  - ../overview/paper-notebook-category-12-hardware-design.md
  - ../overview/humanoid-paper-notebooks-index.md
authors:
  - "Matthew Chignoli"
  - "Donghyun Kim"
  - "Elijah Stanger-Jones"
  - "Sangbae Kim"
---

# The MIT Humanoid Robot

**The MIT Humanoid Robot: Design, Motion Planning, and Control For Acrobatic Behaviors** 已列入 [Robot Learning Paper Notebooks](https://imchong.github.io/Robot_Learning_Paper_Notebooks/index.html) 的 **PROGRESS.md 待深读** 清单（分类：12_Hardware_Design）。本页 **还没有深读笔记**：只给出这篇论文的分类位置与原文入口，方法细节与数据请直接看原文。

> 署名核对（2027-01-02）：[arXiv:2104.09025v1 作者元数据](https://arxiv.org/abs/2104.09025v1)；论文标题与本节点或对应原文归档核对一致。机构沿用既有归属，未据作者元数据重新核定。

## 一句话定义

The MIT Humanoid Robot 的人形机器人学习论文条目，当前处于 Paper Notebooks 阅读进度（待深读）阶段。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略 |
| WBC | Whole-Body Control | 协调全身关节满足多任务/约束的控制基础设施 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |

## 为什么重要

- 这篇已排进 Paper Notebooks 的待读清单，可以从 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页找到同一批工作。
- 在笔记写出来之前，这里只保留分类位置与原文入口，不给方法结论；论文规划与控制流程见下方「流程总览」。

## 流程总览

```mermaid
flowchart TD
    IN["地形评估 + 任务指定<br/>（跳上平台 / 后空翻 等）"] --> MS["动作选择器 motion selector<br/>给定终止状态，插值生成参考动作"]
    MS --> AAKD["AAKD 规划：质心动力学轨迹优化<br/>以接触反力近似关节力矩，纳入执行器力矩/速度/功率限制"]
    AAKD --> TO["起跳 takeoff<br/>WBIC 跟踪规划轨迹"]
    TO --> FL["腾空 flight<br/>关节 PD 控制到 AAKD 给出的构型"]
    FL --> DET{"检测到完全接触地面"}
    DET --> MPC["落地 MPC（QP，约 10 Hz）<br/>集中质量模型，规划反力曲线与姿态参考"]
    MPC --> WBIC["WBIC（500 Hz）<br/>任务优先级：躯干姿态 > 质心动量 CM > 关节姿态"]
    WBIC --> SIM["自研动力学仿真<br/>含执行器动力学与电池电压跌落"]
    TO -. 同一 WBIC .-> WBIC
```

图依据：论文 §III（Fig.5 规划与控制框架、§III-A AAKD、§III-B 落地 MPC、§III-C WBIC 任务设置）与 §IV。

## 工程实践

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 核心信息

| 字段 | 内容 |
|------|------|
| 分类 | 12_Hardware_Design |
| 深读状态 | 待撰写（[PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)） |
| 计划文件夹 | `papers/12_Hardware_Design/the-mit-humanoid-robot-design-motion-planning-an` |
| arXiv | <https://arxiv.org/abs/2104.09025> |

## 实验与评测

- 深读笔记尚未完成；量化 benchmark、消融与实机指标待笔记撰写后补充。

## 结论

**本页当前的价值是待读条目与检索锚点，而不是对 MIT Humanoid 的技术判断——真正的结论要等深读笔记落地后重写。**

- 页面能确定的只有元信息：分类 12_Hardware_Design、PROGRESS.md 标记为待深读、计划文件夹路径与 arXiv 入口；本体设计、运动规划与特技控制的具体做法与实机指标均尚未编译。
- 因此不应把本页当作引用该工作的技术依据；需要结论时请回到 arXiv 原文，或等待笔记站的深读页。
- 适用边界很窄：本页只服务于 [机器人学习论文笔记总索引](../overview/humanoid-paper-notebooks-index.md) 与分类页之间的交叉检索，方便你按分类找到它。
- 深读笔记完成后，本页会补上笔记链接与实质要点。

## 与其他工作对比

- 与 [paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)、[humanoid-paper-notebooks-index](../overview/humanoid-paper-notebooks-index.md) 等相关工作形成互补，适用于对比算法假设、输入模态与工程落地条件。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- 分类页：[paper-notebook-category-12-hardware-design](../overview/paper-notebook-category-12-hardware-design.md)
- 总索引：[humanoid-paper-notebooks-index.md](../overview/humanoid-paper-notebooks-index.md)

## 关联页面

- [模型预测控制](../methods/model-predictive-control.md)：了解滚动时域决策。
- [轨迹优化](../methods/trajectory-optimization.md)：对照运动约束与轨迹求解。

## 参考来源

- [humanoid_pnb_the-mit-humanoid-robot-design-motion-planning-an.md](../../sources/papers/humanoid_pnb_the-mit-humanoid-robot-design-motion-planning-an.md)
- [Robot Learning Paper Notebooks · PROGRESS.md](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
- 论文：<https://arxiv.org/abs/2104.09025>
- [arXiv PDF](https://arxiv.org/pdf/2104.09025)：已通读方法部分（实验与附录以略读为准）：§II 系统概述、§III 规划与控制（AAKD、落地 MPC、WBIC）；§IV 结果略读

## 推荐继续阅读

- [Paper Notebooks 阅读进度（PROGRESS.md）](https://github.com/ImChong/Robot_Learning_Paper_Notebooks/blob/main/papers/PROGRESS.md)
