---
type: entity
project_id: resetbot
arxiv: "2612.31359"
status: draft
updated: 2026-12-22
tags: [paper, robotics, cmu, utoronto, uw]
summary: "让编程代理在仿真构造承力接触的中间状态，恢复关节命令偏置及控制器历史，用冻结的五连杆跟踪器辅助 RL 探索。"
original:
  - ../../sources/papers/resetbot-arxiv-2612-31359.md
sources:
  - ../../sources/papers/resetbot-arxiv-2612-31359.md
related:
  - ../tasks/loco-manipulation.md
  - ../tasks/bimanual-manipulation.md
---

# ResetBot：用带预载的初始状态学习人形移动操作 / Mimic-Free Humanoid Loco-Manipulation via Agentic Reset Synthesis

## 一句话定义

让编程代理在仿真构造承力接触的中间状态，恢复关节命令偏置及控制器历史，用冻结的五连杆跟踪器辅助 RL 探索。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| BFM | Behavior Foundation Model | 冻结的全身运动跟踪和平衡先验 |
| PPO | Proximal Policy Optimization | 训练目标条件高层策略 |
| PD | Proportional–Derivative Control | 执行关节期望，预载来自目标和实测的偏差 |
| SGS | Success-Guided Sampling | 优先采样成功率居中的状态–目标对 |

## 为什么重要

双手夹住箱子时，重置到相同关节角并不足够：若目标角也设成实测角，会去掉夹持预载，箱子可能在第一拍便滑落。

## 核心信息

| 维度 | 信息 |
| --- | --- |
| 机构 | 卡内基梅隆大学、多伦多大学、华盛顿大学 |
| 作者 | Yifan Lin、Bowen Li、Ziyong Ma、Patrick Yin、Wenshan Wang、Sebastian Scherer |
| 版本 | [arXiv:2612.31359v1](https://arxiv.org/abs/2612.31359v1) |
| 作者补充材料 | [第一作者项目列表](https://www.yifanl.com/) · [直接视频预览](https://www.yifanl.com/res/videos/agentic-reset-synthesis.mp4)；预览未逐帧核验，不是代码发布。 |
| 论文标注的项目入口 | [原始链接](https://www.yifanl.com/ResetBot/)，2026-12-22 复查为 HTTP 404，未取到正文 |

## 核心原理

代理生成重置程序，在目标体素中铺开姿态和载荷；用零速度命令验证一个策略周期的物理可行性，接受状态后和有效目标配对。PPO actor 根据状态与目标给骨盆、双腕、双踝各 6 维世界系速度（30 维），积分为参考位姿，冻结 ScaleBFM-M 输出关节位置；策略 10 Hz，跟踪器 50 Hz，不能推断电机环频率。非对称 critic 训练时读真值动力学与摩擦等特权信息。

### 流程总览

```mermaid
flowchart TD
  A["任务与仿真资产"]
  A --> B["合成并验证带预载重置库"]
  B --> C["采样状态和目标训练 PPO"]
  C --> D["五连杆速度及冻结跟踪器"]
  D --> E["G1 箱子放置试验"]
```

## 工程实践

记录可复现的重置不仅要有 q/dq，还要有 q_cmd 偏差和前几帧本体/动作历史。先在同位姿对比是否恢复预载对第一拍的影响，再看全程成功率。实时代理不在运动控制循环里；部署的是仿真训练出的策略及冻结跟踪器。

## 评测与证据

五项任务共用奖励结构、每变体训练一个策略，不是一个 checkpoint 执行五项。论文报告使用 Astra 生成 reset 的五项训练分布成功率均超过 97%，每条件单种子。Unitree G1 真机箱子放置 17/26（65.4%），骨盆与物体位姿由外部动捕提供，主要失败是抓空或搬运滑落。

## 与仅恢复运动学的重置对比

论文用相同重置位姿比较是否恢复控制器目标偏置。箱子摆放在仿真训练中达到 50% 成功率所需的数据量，带预载约 13.8 亿步，仅恢复运动学约 30.7 亿步。这是单种子训练曲线上的读数。

## 结论

- 接受重置以承力接触能否保留为准，不能只看位置覆盖。
- 先测带载响应与接触恢复，再把训练成功率作为选型证据。
- 真机 17/26、外部动捕和五项仿真训练不是同一个口径。

## 局限与风险

大规模训练条件不说明小显卡可复现。真机结果只覆盖一个任务；负载下跟踪误差与手–箱摩擦仍是迁移风险。任务自身未用专属参考动作，不等于冻结 BFM 没有运动跟踪预训练。未核验论文所列项目页及 ResetBot 官方代码。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)
- [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [论文全文与读到的范围](../../sources/papers/resetbot-arxiv-2612-31359.md)


## 推荐继续阅读

- [相关一手技术资源](https://scalebfm.github.io/)
