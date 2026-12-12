---
type: entity
tags: [paper, manipulation, dexterous-manipulation, sim2real, eth-zurich, nvidia]
status: complete
updated: 2026-11-18
project_id: goaldex
arxiv: "2611.02171"
project: https://rffr.leggedrobotics.com/works/goaldex/
related:
  - ./paper-viserdex.md
  - ../tasks/manipulation.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/goaldex.md
  - ../../sources/sites/goaldex.md
summary: "GoalDex 将当前单目 RGB、目标图像与本体感知输入循环策略，直接输出关节目标；训练时由特权状态教师蒸馏并辅以状态重建与连续对比对齐。"
original:
  - ../../sources/papers/next500-20261212-rank-242.md
---

# GoalDex: Learning Image-Goal-Conditioned Policies for Dexterous In-Hand Manipulation / 基于图像目标的灵巧手内操作策略

## 一句话定义

GoalDex 将当前单目 RGB、目标图像与本体感知输入循环策略，直接输出关节目标；训练时由特权状态教师蒸馏并辅以状态重建与连续对比对齐。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RGB | Red Green Blue | 彩色视觉输入 |
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 教师策略优化算法 |
| Sim2Real | Simulation to Reality | 仿真到真机迁移 |

## 为什么重要

25 个物体是仿真训练范围，同一策略实机测试涉及五个物体；图像目标不依赖统一物体坐标系，但仍需几何资产来渲染目标视图。

## 推荐继续阅读

[固定版本原文](https://arxiv.org/pdf/2611.02171v1)

## 核心信息

| 项 | 内容 |
|----|------|
| 机构 | 苏黎世联邦理工学院（ETH Zurich）；NVIDIA |
| 论文 | [arXiv:2611.02171 v1](https://arxiv.org/pdf/2611.02171)，已核对正文、实验及附录 |
| 会议 | CoRL 2026 |
| 官方项目 | [goaldex](https://rffr.leggedrobotics.com/works/goaldex/) |

## 流程总览

```mermaid
flowchart TD
  S["仿真特权状态与目标姿态"] --> T["PPO 教师"]
  T -->|"动作蒸馏"| R["循环学生策略"]
  I["当前物体 RGB"] --> E["视觉编码"] --> R
  G["目标图像"] --> F["目标视觉编码"] --> R
  P["本体感知与动作历史"] --> R
  S -->|"重建与对比监督，仅训练"| R
  R --> A["关节位置目标"]
```

## 核心机制

- 教师使用真实物体状态、物理参数、目标相对旋转及物体类别，经 PPO 训练；部署学生不输入这些特权量。
- 学生将当前帧和目标帧分别编码，与关节状态及动作历史融合，GRU 汇聚时序信息；辅助头重建隐藏状态，连续对比损失使视觉相似度匹配旋转距离。成功预测头估计相机坐标系相对旋转，不是独立物体姿态跟踪器。
- 语言演示由视觉语言模型从候选目标图中选图，低层策略跟踪该图。训练依靠物体掩码，不能理解为直接处理原始完整场景。

## 源码运行时序图

**不适用**：2026-11-03 核对项目页，Code 标记 soon，未提供可运行官方实现。

## 实验与评测

- 单一策略在五个已训练物体的对应实物上零样本迁移，每物体 20 个随机目标，成功 80/100；同一协议下最强所测姿态基线为 27/100。成功、超时、掉落及完成预测失败按论文表 5 的协议统计。
- 仿真图像目标策略连续成功数 77.30 ± 3.25；无视觉记忆为 47.83 ± 9.07，口径见论文表 2。25 物体扩展实验需要增加并行环境改善效果。
- Allegro 16 自由度，策略 30 Hz、关节 PD 300 Hz；真机分割使用微调 SAM2。

## 与其他工作对比

| 维度 | 本页 GoalDex | [ViserDex](./paper-viserdex.md) | [POISE](./paper-poise-in-hand-6d-pose-reaching.md) |
|------|--------------|------|------|
| 目标表示 | 目标图像 | 目标姿态 | 掌心相对的 6D 位姿（SE(3)） |
| 策略输入 | 当前单目 RGB、目标图像、本体感知与动作历史；不显式估计物体姿态 | 单目 RGB 经关键点估计器恢复的物体姿态，再与目标姿态、本体感知一起输入学生 | 目标位姿与物体几何 |
| 训练路线 | 特权状态 PPO 教师 → 循环学生蒸馏，辅以状态重建与连续对比对齐 | 课程 PPO 教师 → 在线 DAgger 学生，注入延迟、噪声与跟踪故障 | 仿真 RL + 自适应 6D 目标课程 + 抓取保持奖励 |
| 真机主指标 | 五物体各 20 个随机目标，成功 80/100 | 每物体每光照 5 次，报告平均连续成功数 | 连续三目标成功率（自身消融 20%→80%） |
| 代码 | 项目页 Code 标 soon | 公开估计器训练等部分代码，非完整真机栈 | 项目页标 Coming soon |

- **怎么选**：需要语言/语义层直接给出“目标长什么样”时看 GoalDex；目标已是姿态且需应对光照变化时看 ViserDex；目标包含位置且要连续多目标不松手时看 POISE。
- **读法**：三者真机指标定义不同（单目标成功次数、连续成功数、连续多目标成功率），不能按数字直接排名。

## 结论

图像目标可成为语义选择与手内控制的接口，但硬件结果依赖已训练物体与分割。

- 训练时仍需仿真特权状态及旋转监督。
- 成功预测失败是真机实验最常见失败类型。
- 比较基线须保持相同目标和判定协议。

## 局限与工程实践

论文说明尚不能泛化到完全未见物体类别；目标视图生成依赖物体几何；真机为掌心向上且需要物体掩码。五物体实验不足以证明开放世界泛化。学生训练约 30 小时，五物体使用两张 H100。

## 关联页面

- [Imitation Learning (IL, 模仿学习)](../methods/imitation-learning.md) — 特权教师向视觉循环学生传递动作监督，部署时不能泄漏真实物体状态或训练用掩码。

- [ViserDex](./paper-viserdex.md)
- [机器人操作](../tasks/manipulation.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [论文归档](../../sources/papers/goaldex.md)
- [项目页归档](../../sources/sites/goaldex.md)


## 一手证据核对：§§4–6、表 4–5

25 个物体是仿真训练范围，同一策略实机测试涉及五个物体；图像目标不依赖统一物体坐标系，但仍需几何资产来渲染目标视图。

核对真机掌心朝上的设置、物体分割和目标图生成；不能从这些试验推出自动推广到全新类别。

- [原文核对归档](../../sources/papers/next500-20261212-rank-242.md)。
