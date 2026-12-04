---
type: method
tags:
  - reinforcement-learning
  - value-based
  - dqn
  - q-learning
  - discrete-control
status: complete
updated: 2026-12-04
summary: "离散动作 RL：Q-Learning → DQN → Double/Dueling 变体。"
related:
  - ../overview/robot-control-paradigm-rl-intelligent-control.md
  - ./reinforcement-learning.md
  - ./policy-optimization.md
  - ../formalizations/mdp.md
  - ../entities/paper-playing-atari-deep-reinforcement-learning.md
  - ../entities/paper-human-level-control-deep-reinforcement-learning.md
  - ../entities/paper-as-131-highway-env-an-environment-for-autonomous-drivin.md
  - ../entities/paper-ddqn-faster-rcnn-driving.md
sources:
  - ../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md
  - ../../sources/blogs/deepblue-ai-dqn-driving-2026-12-04.md
  - ../../sources/papers/playing-atari-drl-2013.md
  - ../../sources/papers/human-level-control-drl-2015.md
original:
  - ../../sources/papers/playing-atari-drl-2013.md
  - ../../sources/papers/human-level-control-drl-2015.md
---

# Value-based Reinforcement Learning（基于值函数的强化学习）

值函数 RL：估计状态-动作价值 $Q(s,a)$ 或 $V(s)$，通过贪心或 $\epsilon$-贪心选动作，适合离散控制。

## 一句话定义

> 值函数 RL：估计状态-动作价值 $Q(s,a)$ 或 $V(s)$，通过贪心或 $\epsilon$-贪心选动作，适合离散控制。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Q-Learning | Q-Learning | 表格 Q 更新 |
| DQN | Deep Q-Network | 深度 Q 网络 |
| TD | Temporal Difference | 时序差分学习 |

## 为什么重要

简易 AGV、单关节离散任务仍可用；高维连续机器人主流已转向策略梯度。

## 核心原理

$Q(s,a)\leftarrow Q + \alpha [r + \gamma \max_{a'} Q(s',a') - Q]$；DQN 用 NN 近似 Q，经验回放与目标网络稳训练。

```mermaid
flowchart LR
  S["当前观测状态 s"] --> Q["Q 表 / DQN 网络估计 Q(s, a)<br/>(经验回放 + 目标网络)"]
  Q -->|"epsilon-贪心 / argmax 选离散动作"| A["执行离散动作 a -> 得 r, s'"]
  A --> TD["TD 目标 r + gamma * max Q_target(s', a')"]
  TD -->|"最小化 TD 误差更新 Q"| Q
```

## 工程实践

离散化动作用于机械臂格点；Double DQN 减过估计；Dueling 分解 $V,A$。

## 主要技术路线

### 1. Q 表 / DQN 值函数

文内代表实现路径；详见 [关联概念/形式化](../formalizations/mdp.md)。

### 2. 从 Atari 到战术换道：四个证据口径

| 资料 | 能回答的问题 |
| --- | --- |
| [2013 Atari 预印本](../entities/paper-playing-atari-deep-reinforcement-learning.md) | 原始像素能否支撑离散价值学习；算法用回放，不能把 2015 版独立目标网络追写到这一版。 |
| [2015 Nature DQN](../entities/paper-human-level-control-deep-reinforcement-learning.md) | 经验回放和定期同步的目标网络如何形成可扩展的 Atari 训练；不是一个通用驾驶策略。 |
| [HighwayEnv 官方实现](../entities/paper-as-131-highway-env-an-environment-for-autonomous-drivin.md) | 可复现战术驾驶接口：先选离散元动作，再由低层控制跟踪。 |
| [Sensors DDQN + Faster R-CNN](../entities/paper-ddqn-faster-rcnn-driving.md) | 在 GTA V 里组合视觉检测与离散决策；检测准确率不等于避撞率。 |

[深蓝AI 的换道教程](../../sources/blogs/deepblue-ai-dqn-driving-2026-12-04.md)用 Q 值、回放和目标网络串起这个例子。教程中的车流和曲线是讲解，不是独立可复现实验。[SAE 2022-01-0084](https://doi.org/10.4271/2022-01-0084)则是另一项 PreScan 与实车研究，只核到出版方摘要，不能把它或 GTA V 的结果算到 HighwayEnv 名下。

### 3. 与相邻体系融合

常与 [八大机器人控制体系分类](../comparisons/robot-control-eight-paradigms-taxonomy.md) 中相邻类别 **级联或并联**（如 CTC+SMC、MPC+ILC、NN 补偿+PID）。

## 局限与风险

连续力矩控制需离散化，维数爆炸；过估计与不稳定训练。

## 关联页面

- [Reinforcement Learning](./reinforcement-learning.md)
- [Policy Optimization](./policy-optimization.md)
- [MDP](../formalizations/mdp.md)

## 参考来源

- [深蓝AI DQN 换道教程](../../sources/blogs/deepblue-ai-dqn-driving-2026-12-04.md)
- [2013 Atari 原文](../../sources/papers/playing-atari-drl-2013.md) · [2015 Nature 原文](../../sources/papers/human-level-control-drl-2015.md)
- [wechat_shenlan_robot_control_eight_paradigms.md](../../sources/blogs/wechat_shenlan_robot_control_eight_paradigms.md) — 深蓝具身智能《机器人控制算法八大体系详解：从 PID 到强化学习》（<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>）

## 推荐继续阅读

- 深蓝具身智能原文：<https://mp.weixin.qq.com/s/Kp12BMBiC7YiIiDPi_P8-g>

