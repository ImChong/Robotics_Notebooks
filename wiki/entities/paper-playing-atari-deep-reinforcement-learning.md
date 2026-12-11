---
type: entity
project_id: playing-atari-deep-reinforcement-learning-2013
tags: [paper, reinforcement-learning, dqn, atari, deepmind]
status: complete
updated: 2026-12-10
arxiv: "1312.5602"
venue: "NIPS Deep Learning Workshop 2013"
summary: "2013 年的早期 DQN 用游戏像素、卷积 Q 网络和随机经验回放学习七项 Atari 离散控制任务；算法 1 不含独立的周期同步目标网络。"
original: ../../sources/papers/playing-atari-drl-2013.md
sources:
  - ../../sources/papers/playing-atari-drl-2013.md
related:
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/reinforcement-learning.md
  - ../concepts/deep-rl-game-milestones.md
  - ./paper-human-level-control-deep-reinforcement-learning.md
---

# 用深度强化学习玩 Atari｜Playing Atari with Deep Reinforcement Learning

## 一句话定义

以图像序列作为状态，用卷积网络预测合法离散动作的折扣回报，并以随机经验回放训练同一 Q 估值器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DQN | Deep Q-Network | 一次前向为各离散动作估值 |
| ALE | Arcade Learning Environment | 运行 Atari 2600 并提供观察与奖励 |
| TD | Temporal Difference | 用下一状态估值自举构造目标 |
| CNN | Convolutional Neural Network | 从预处理后的图像提取状态特征 |

## 为什么重要

提出了一条不以人工对象特征作为输入的深度强化学习基线。游戏直接提供像素、分数变化和终止信号；网络、学习流程可复用于不同游戏，但模型按游戏分别训练。

## 核心原理

- **状态与输出（§4.1）。** 将 RGB 帧转灰度并缩至 110×84 后裁成 84×84，叠最近四帧。两层卷积（16 个 8×8、步幅 4；32 个 4×4、步幅 2）接 256 单元隐藏层，输出全部合法动作的 Q 值。
- **经验回放（§4）。** 用 ε-greedy 行为探索，保存状态、动作、奖励及后继，从历史随机采样训练；训练时将奖励限制为其符号，评测仍用原游戏分数。论文使用 32 样本小批量和 RMSProp。
- **TD 目标（算法 1）。** 终局目标为即时奖励；否则是奖励加折扣后的下一状态最大 Q。背景推导写前次迭代参数，算法 1 的目标行写当前网络参数，未定义一套间隔同步的目标网络。这是与 2015 年正式版本的关键差别。

## 流程总览

```mermaid
flowchart LR
  P["游戏帧"] --> S["灰度、裁剪与四帧堆叠"]
  S --> Q["在线卷积 Q 网络"]
  Q --> A["ε-greedy 选择离散动作"]
  A --> E["模拟器返回新帧、奖励与终止"]
  E --> R["经验回放缓冲"]
  R --> T["随机批次构造当前网络 TD 目标"]
  T --> Q
  E --> P
```

## 工程实践

先记录原始得分、回合长度和固定验证状态上的 Q 值，再检查不同随机种子；Q 值变平滑不等于真实回合成绩稳定。源码运行时序图不适用：没有核实到与本论文算法对应的作者代码，2015 年官方实现另有归档。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

表 1 在七个游戏上比较平均得分与单局最佳得分，两种口径不能互换。按作者比较范围，六项超过此前方法；Breakout、Enduro、Pong 三项超过其专家玩家。Space Invaders 仍低于最佳 HNeat；该游戏还将动作重复间隔切为 3，其他游戏用 4，因此不是所有细节完全相同。报告的训练预算为 1,000 万帧，不等同于独立决策次数。

## 结论

这项工作验证了像素输入加随机回放可以支撑离散控制学习，并不证明在没训练过的游戏上可直接迁移。

- 分开记录观察帧、动作决策步和梯度更新步。
- 对比基线时用相同初始条件、测试步数和统计口径。
- 实现时期刊版的周期目标同步不可倒写成 2013 论文算法。

## 局限与风险

帧堆叠只提供短期观测历史；奖励裁剪消掉同号奖励的大小差别；7 个游戏是各自训练的模拟器任务，并非跨环境部署证据。

## 关联页面

- [基于价值的强化学习](../methods/value-based-reinforcement-learning.md)：理解离散动作最大化和 TD 自举。
- [强化学习](../methods/reinforcement-learning.md)：对照从交互到轨迹、回报和策略更新的基本接口。
- [2015 年 Nature DQN](./paper-human-level-control-deep-reinforcement-learning.md)：对照网络、目标同步和评测变化。

## 参考来源

- [arXiv v1 原文归档](../../sources/papers/playing-atari-drl-2013.md)

## 推荐继续阅读

- [2013 全文的算法 1 与表 1](https://arxiv.org/html/1312.5602v1)
