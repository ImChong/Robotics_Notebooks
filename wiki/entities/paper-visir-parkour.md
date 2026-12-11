---
type: entity
project_id: visir-parkour
tags: [paper, quadruped, perceptive-locomotion, sim2real, parkour]
status: complete
updated: 2026-12-06
arxiv: "2611.39105"
project: https://visir-parkour.github.io/
summary: "ViSiR-Parkour 用进度感知地形课程训练特权教师，用模仿加强化学习训练视觉学生，再用双目度量深度部署到 Unitree A2。"
original:
  - ../../sources/papers/visir_parkour_2611_39105.md
sources:
  - ../../sources/papers/visir_parkour_2611_39105.md
  - ../../sources/sites/visir-parkour.md
related:
  - ../tasks/stair-obstacle-perceptive-locomotion.md
  - ../tasks/locomotion.md
  - ../methods/pie-perceptive-locomotion.md
---

# ViSiR-Parkour：面向野外四足跑酷的视觉仿真到真机迁移

**英文：** ViSiR-Parkour: Visual Sim-to-Real Locomotion for Scalable and Generalizable Legged Robot In-the-Wild Parkour

## 一句话定义

先在多样地形上训练能看仿真真值的教师，再把技能迁移给从深度和本体感知出发的学生，让同一个 Unitree A2 策略在不做真机微调的情况下尝试陌生地形。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PATR | Progress-Aware Terrain Reallocation | 按近期通过率为地形调整训练资源 |
| PPO | Proximal Policy Optimization | 教师训练和学生任务奖励优化 |
| DAgger | Dataset Aggregation | 用教师为学生遇到的状态提供动作监督 |
| GRU | Gated Recurrent Unit | 聚合连续深度与本体信息 |

## 核心信息

| 项 | 内容 |
|---|---|
| 机构 | 多伦多大学（University of Toronto）ASBLab |
| 论文 | Haitong Wang、Souren Pashangpour、Matthew Lisondra、Yaseen Rehman、Goldie Nejat，arXiv:2611.39105v1 |
| 平台 | Unitree A2、两台 Intel RealSense D435i、LAS2-L 双目匹配 |

## 为什么重要

直接往仿真深度图里加很重的噪声，有时会让策略退化为过于保守的落脚。本文另一种做法是先在真实感知端减少深度误差，再把训练预算给更难的地形组合。策略不需要逐地形切换专家，但跑酷策略仍依赖上游双目估计和速度指令。

## 核心原理

1. **训练单一特权教师。** 训练地形库包含 37 种原子地形；在不同原子类型之间有至多 1,332 种有向过渡组合。PATR 同时考虑单个地形实例的难度升降和同类地形表现：在保留覆盖的前提下，将一部分并行机器人重新分给当前更难通过的类型。
2. **训练视觉学生。** CNN 编码前向与下向深度，GRU 融合时间信息，本体观测与视觉特征共同驱动控制。DAgger 提供教师监督，PPO 用任务反馈继续学习；不是仅复刻教师输出。
3. **真机不读取特权真值。** 两台 D435i 的双目输入通过 LAS2-L 得到度量深度，将观测对齐到训练所用深度口径。学生不使用仿真真值地形，也未用真机数据微调策略。训练仍有动力学随机化与延时建模。

```mermaid
flowchart LR
  Terrain["原子与组合地形"] --> Teacher["特权教师 PPO"]
  Teacher --> Rate["近期地形通过率"]
  Rate --> PATR["PATR 重新分配训练机器人"]
  PATR --> Teacher
  Teacher --> Student["视觉学生：DAgger 与 PPO"]
  Cameras["真机双目与本体观测"] --> Depth["LAS2-L 度量深度"]
  Depth --> Student
  Student --> Robot["A2 关节控制"]
```

## 工程实践

论文报告 50 Hz 策略、约 16.7 Hz 双路深度观测；两者不是一个频率。实际移植可先核对相机朝向、标定、深度截断、延迟与丢帧，再对前后支撑面边缘和缺测区做单独测试。官方浏览器 demo 可了解控制与深度反馈，但未核实可运行的完整训练代码或真机部署权重。源码运行时序图：**不适用**（未核实官方训练与部署源码入口）。

### 源码运行时序图

**不适用**：已核对 arXiv:2611.39105 全文及参考来源，原文及公开主页均未提供可独立运行与核验的官方源码仓库入口。

## 评测与对比

- **仿真 Table V：** 训练分布内 87.3%，分布外 52.6%，后者由未见原子地形 66.9% 和未见组合 38.3% 构成；PitW 的分布外平均为 25.6%。同一个模型跨组合仍更难，不宜只看总体。
- **真机 Table VII：** 9 项原子与 3 项组合各 5 回合，作者报告 88.3%，PitW* 55.0%；平台间隙一项为 60%。PitW* 是使用同教师、训练地形及学生结构、但以深度噪声增强和不同深度前端做迁移的对照，不是把原 PitW 整套系统直接搬来运行。
- **野外演示：** 岩堆、长椅等是另外的定性案例，不应把 88.3% 当作开放环境的统计成功率。

## 结论

**训练地形的覆盖、困难样本的重分配和真实深度质量是三个不同的杠杆。**

1. 分别报告未见地形与未见过渡；后者往往更能暴露组合难点。
2. 验证困难地形课程时保留对照，不能只比较一个训练末点。
3. “零样本真机迁移”指不再微调策略，不是没有感知模型、没有随机化或可无条件换机器人。

## 局限与风险

作者指出光照骤变仍会影响双目匹配。真机试验每地形仅五次，不能覆盖湿滑、透明反光、运动障碍及任意光照，也没有证明能直接迁移到人形。本文入库没有执行策略或硬件测试。

## 关联页面

- [楼梯与越障感知运动](../tasks/stair-obstacle-perceptive-locomotion.md)
- [移动任务](../tasks/locomotion.md)
- [PIE 感知运动控制](../methods/pie-perceptive-locomotion.md)

## 参考来源

- [arXiv v1 原文记录](../../sources/papers/visir_parkour_2611_39105.md)
- [官方项目与演示](../../sources/sites/visir-parkour.md)

## 推荐继续阅读

- [全文 PDF](https://arxiv.org/pdf/2611.39105v1)与[浏览器交互演示](https://visir-parkour.github.io/playground/)。
