---
type: entity
project_id: ddqn-faster-rcnn-driving
doi: "10.3390/s21041468"
venue: "Sensors 21(4):1468"
tags: [autonomous-driving, reinforcement-learning, object-detection]
status: complete
updated: 2026-12-05
summary: "Sensors 2021 把 Faster R-CNN 的障碍检测与 DDQN 的离散驾驶决策结合，在 GTA V 测试导航策略；94.06% 是图像分类准确率，不是驾驶成功率。"
related:
  - ../methods/object-detection.md
  - ../methods/value-based-reinforcement-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../queries/robot-perception-stack-selection-loop.md
sources:
  - ../../sources/papers/ddqn_faster_rcnn_driving_sensors_2021.md
original: ../../sources/papers/ddqn_faster_rcnn_driving_sensors_2021.md
---

# DDQN 与 Faster R-CNN 的动态环境驾驶避障｜Double Deep Q-Learning and Faster R-CNN-Based Autonomous Vehicle Navigation and Obstacle Avoidance in Dynamic Environment

## 一句话定义

这篇论文分别用监督学习检测道路障碍、用强化学习选择离散动作，再把检测线索并入 GTA V 中的驾驶决策。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DDQN | Double Deep Q-Network | 在线网络选动作、目标网络评估动作 |
| R-CNN | Region-based Convolutional Neural Network | 先提出候选区域，再分类和精修边框 |
| MDP | Markov Decision Process | 描述观测、动作、转移与奖励的决策过程 |
| RPN | Region Proposal Network | Faster R-CNN 中产生候选目标区域的模块 |

## 为什么重要

这是一个可拆开诊断的视觉驾驶例子：检测器看错、动作策略选错和奖励定义不当是三种不同的问题。分类数据集的分数不能替代闭环避障指标。

| 核心信息 | 内容 |
| --- | --- |
| 机构 | 孟加拉国 BRAC 大学（BRAC University）、挪威东福尔大学学院（Østfold University College） |
| 发表 | Issa 等，Sensors 21(4), 1468，2021-02-20 |
| 动作环境 | GTA V；不是真车，也不是 HighwayEnv |
| 复现状态 | 可读期刊全文；未核实官方可运行代码、权重或论文用数据子集 |

## 核心原理

- **检测。** Faster R-CNN Inception V2 从图像提取特征、提出候选区域、预测类别并回归边框。数据来自 Open Images V5 的七类子集，不是用 GTA V 的驾驶奖励训练该检测器。
- **学习与融合。** 三个视觉视角的图像进入感知和策略流程。按式 (3)，在线 Q 网络选出下一状态的动作，再由目标 Q 网络给该动作估值；常规 DQN 的目标项则在目标网络自己的各动作估值中取最大值。论文图 7 将检测线索接入联合决策，并说明检测会影响奖励。
- **动作。** §4.2 的五个离散动作是前进、左、右、停止、减速；§5.3 因把左右归到换道，描述为加速、换道、减速、停止四类决策。它不是从神经网络直接回归的连续动作接口。

## 流程总览

```mermaid
flowchart LR
  sim["GTA V 游戏环境"] --> images["三路视觉观测"]
  images --> det["Faster R-CNN：类别与位置"]
  images --> qnet["DDQN：动作价值估计"]
  det --> fusion["联合驾驶决策"]
  qnet --> fusion
  fusion -->|"离散动作"| sim
  sim --> sample["转移与奖励"]
  det -.->|"检测线索影响奖励"| sample
  sample -->|"经验回放更新"| qnet
```

## 评测与对比

| 口径 | 作者报告 | 如何解读 |
| --- | --- | --- |
| 物体分类（§6，表 3） | Open Images V5 子集，训练 8,335 张、测试 2,360 张，覆盖自行车、大巴、行人、摩托车、卡车、厢式车和轿车；分类准确率 94.06% | 只代表分类结果，不是碰撞率或导航成功率 |
| 视觉驾驶（§7，图 22–24） | 在 GTA V 对比多输入 DDQN、多输入 DQN 和图像 DQN；作者图中多输入 DDQN 在训练后期换道较少，平均 Q 值更高且更稳定 | 换道少可能与策略保守程度有关；平均 Q 值是模型内部量，不是外部安全度量 |

## 结论

适合用它学习检测与离散决策怎样分工，不宜把游戏中的曲线当作实车避障证据。

- 初步仿真实验应分别记录检测误漏、碰撞、任务完成和换道动作，不用单个分类指标给系统背书。
- 以相同场景、动作空间、奖励与随机种子对比是否加入检测线索，以及 DQN 与 DDQN 的区别。
- 单独检查并行车辆、遮挡和突然切入场景，不从平均 Q 值推断场景安全性。

## 源码运行时序图

**不适用**：截至本次核查，未确认该论文公开发布了可独立运行且已检出审计的官方源码仓库（仅论文 PDF/项目页，或所列代码库为空/待发布/尚未检索审计）。

## 工程实践

阅读次序：先核对式 (2)–(3) 和图 4，再用图 7 对照检测线索怎样进入联合决策；最后将图 22–24 和表 3 分开解读。论文未提供当年代码、权重或游戏交互训练入口，本页不编写假想的源码运行时序，也未复跑论文实验。

## 局限与风险

作者指出系统只用视觉，面对并行车辆存在决策困难，实车验证留作后续。GTA V 的交通行为、画面和制动演示不能代替真实车辆的独立安全约束、闭环碰撞统计及恶劣条件验证。

## 关联页面

- [目标检测](../methods/object-detection.md)：理解分类与边框的评价口径。
- [基于价值的强化学习](../methods/value-based-reinforcement-learning.md)：对照 DQN、Double DQN 的目标计算。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：区分组件指标和任务指标。
- [机器人视觉感知栈选型闭环知识链](../queries/robot-perception-stack-selection-loop.md)：对照 2D 目标检测与下游策略消费接口。

## 参考来源

- [Sensors 正式版全文及证据核对](../../sources/papers/ddqn_faster_rcnn_driving_sensors_2021.md)

## 继续阅读

- [Deep Reinforcement Learning with Double Q-Learning](https://arxiv.org/abs/1509.06461)：Double DQN 方法原文。
- [Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks](https://arxiv.org/abs/1506.01497)：检测器架构原文。
