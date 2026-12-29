---
type: entity
project_id: cold
arxiv: "2612.41132"
project: https://prevalenter.github.io/COLD/
tags: [paper, dexterous-manipulation, sim2real, reinforcement-learning, agentic-robotics]
status: complete
updated: 2026-12-28
summary: "用人类短语和同步真机日志让编程智能体修改仿真 RL 产生的开环轨迹，并在下一轮执行前检查关节及几何约束。"
original: ../../sources/papers/cold-arxiv-2612-41132.md
sources:
  - ../../sources/papers/cold-arxiv-2612-41132.md
  - ../../sources/sites/cold.md
related:
  - ../methods/sim2real-transfer-workflow.md
  - ../methods/agentic-manipulation-policies.md
---

# COLD：语言反馈修正开环灵巧操作轨迹 | COLD: Correcting Open-Loop Dexterous Trajectories from Reinforcement Learning with LLMs and Human Feedback

## 一句话定义

冻结仿真学习策略，使用大语言模型诊断录制的真机失败并改写有限轨迹操作，避免把每次机械接触偏差都变成重训练任务。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| COLD | Correcting Open-Loop Dexterous Trajectories | 修正开环灵巧运动 |
| PPO | Proximal Policy Optimization | 源策略的强化学习算法 |
| ICP | Iterative Closest Point | 点云几何对齐 |
| IK | Inverse Kinematics | 末端位姿到关节目标 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Xing Liu、Jun Wan、Haochen Liu、Zhenyu Zou、Yunlong Dong |
| 机构 | 华中科技大学、Principia AI |
| 原文 | [arXiv v1](https://arxiv.org/abs/2612.41132v1)，2026-12-24，7 页 |
| 开放 | [项目页](https://prevalenter.github.io/COLD/)；PDF、视频、编辑记录；未见可运行官方源码或权重 |

## 为什么重要

仿真策略可能已掌握动作技能，实际偏差却来自接触、标定、初始抓握不一致。COLD 将跨回合的诊断与低层执行分离，修改轨迹而非全部网络参数；它与残差策略的在线闭环不同。

## 核心原理

- Isaac Lab 三阶段 PPO，4096 环境，Newton/MuJoCo Warp 120 Hz，策略 30 Hz。Actor 输入 81 维（第三阶段 82），LSTM 256 + MLP 512/512/256；输出 7 臂 + 16 手指关节目标；critic 209–210 维特权状态。16 步/update、5 epoch、4 minibatch。
- 取 31.9 s 的一次成功仿真 rollout；真机起初只回放 11.2 s。每轮通常用 3–5 次真实执行排除偶发误差，输入当前轨迹、操作员一两句评语、同一时钟下的 RGB-D、命令与测量关节角和电流。
- Claude Opus 5.6 编写分析脚本，拟合腿位姿、点云 ICP 对齐手模型、估计间隙；输出编辑与原因，不直接更新 PPO 网络。有限词汇包括 Offset、Timing、Extend、Carry、Release、Twist；可重定时或追加片段，不只是向量增量。
- 在下一轮执行前检查关节硬件范围、手指速度 1.5 rad/s、规划臂速 15°/s、桌板净距 4 mm、单编辑指关节偏置上限 5°；不通过则重新修订，操作员可停止。几何检查不是形式化碰撞安全证明。
- 沿用已成功片段。v7 的前 8.7 s 仍然采用原 RL 轨迹。真机终段时长增加并不代表策略自身学得新的闭环能力。

## 流程总览

```mermaid
flowchart LR
  A["仿真中训练三段 PPO"] --> B["成功 rollout 轨迹"]
  B --> C["人工启动真机开环回放"]
  C --> D["同步 RGB-D、角度、电流日志"]
  E["操作员简短反馈"] --> F["LLM 分析与结构化编辑"]
  D --> F
  F --> G{"速度、范围、净距检查"}
  G -->|通过| C
  G -->|拒绝| F
```

## 评测与结果

| 条件 | 作者报告 |
|---|---|
| 仿真三段串接 | 208/256，81.2%；不是最终真机策略 |
| v2、v3、v4 插入 | 0/5、2/4、3/3；v3 螺纹端进入孔 4/4 不等于完整插入 |
| 旋拧 | 仿真 11.1 s 约 1030°，v5 真机仅 88–171°，v6 最大 260°；最终 v7 458° |
| 真机迭代 | 40 次试验、7 次编辑，首次完整任务在开始后 2h24min；最终回放 51.9 s，距竖直约 3.6° |
| v7 证据 | 仅一个完整回合，另一个被排除，不能报告最终成功率 |

v6 在退手阶段拖动物体，点云估计接触距离落在约 5 mm 标定误差范围内；v7 改变先开指、后退、再抬手次序。作者逐版本试验而非随机对照，未验证新物体和新布局。

## 与其他调试方法对比

仿真强化学习为 COLD 提供初始轨迹。COLD 在两次真机回放之间使用操作者描述及同步日志来修订轨迹。现有试验可以追踪同一插入任务随版本的变化，要量化相对人工调试或学习型残差补偿的收益，仍需使用留出初态做受控试验。

## 结论

这是一种低样本的人工判断与自动轨迹分析相结合的真机调试途径，不是已验证的通用在线策略。

- 保留源策略和已通过的轨迹版本，记录编辑前后对照。
- 区分几何预测的接触、真实力觉与实际任务完成。
- 预先定义允许改动的动作范围、速度及人工停止条件。
- 最终验收使用未参与修订的多起点重复试验，与手调及残差学习比较。

## 源码运行时序图

**不适用**：项目页未提供可运行的官方分析脚本、编辑器及硬件部署源码；上图描述论文方法，不冒充实际代码调用链。

## 工程实践

记录每轮统一时间戳、轨迹版本、原始观测与编辑参数；在仿真先验证新轨迹，并由人审核真机轨迹的安全范围。对留出起点分别报告插入和全任务完成。当前无公开运行入口，不能直接重现作者实验。

## 局限与风险

单任务单物体单操作员，逐次试验中有人为排除；作者未给最终可靠性统计，没有独立重训、手工调试或残差策略对照。真机动作仍是开环回放，摄像头标定约 5 mm，不保证碰撞安全。文中速度及净距属于该实验条件，不应直接迁移其他设备。

## 关联页面

- [Sim2Real 迁移流程](../methods/sim2real-transfer-workflow.md)：跨回合回归验收。
- [智能体操作策略](../methods/agentic-manipulation-policies.md)：执行时控制与开发时代理分工。
- [接触操作纵深](../../roadmap/depth-contact-manipulation.md)：Stage 3 的装配与接触不一致问题。

## 参考来源

- [原论文归档](../../sources/papers/cold-arxiv-2612-41132.md)
- [项目页归档](../../sources/sites/cold.md)

## 推荐继续阅读

- [论文全文](https://arxiv.org/html/2612.41132v1)
