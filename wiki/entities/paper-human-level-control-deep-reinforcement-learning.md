---
type: entity
project_id: human-level-control-deep-reinforcement-learning-2015
doi: "10.1038/nature14236"
venue: Nature 518 (2015)
code: https://github.com/google-deepmind/dqn
tags: [paper, reinforcement-learning, dqn, atari, deepmind]
status: complete
updated: 2026-12-04
summary: "Nature 2015 版 DQN 用回放与周期同步的目标网络稳定像素到离散动作学习，在 49 个 Atari 游戏中逐游戏训练和评测。"
related:
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/reinforcement-learning.md
  - ../concepts/deep-rl-game-milestones.md
  - ./paper-playing-atari-deep-reinforcement-learning.md
sources:
  - ../../sources/papers/human-level-control-drl-2015.md
  - ../../sources/repos/deepmind-dqn-nature-2015.md
original:
  - ../../sources/papers/human-level-control-drl-2015.md
---

# 通过深度强化学习实现人类水平控制｜Human-level control through deep reinforcement learning

## 一句话定义

Nature 2015 DQN 在随机经验回放之外引入独立目标 Q 网络，把自举标签暂时固定，以降低训练中估值与目标一起移动造成的波动。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| DQN | Deep Q-Network | 用一组 Q 值为离散动作排序 |
| ALE | Arcade Learning Environment | 给训练器提供游戏状态流、奖励和终止 |
| TD | Temporal Difference | 当前估值与自举目标的差 |
| ROM | Read-Only Memory | 原始实现读取的游戏镜像，须自备 |

## 为什么重要

同一套算法扩展到 49 个游戏；隔离目标网络使反馈不立即追着正在修改的估值走。这里复用的是模型结构和学习流程，不是一个能零样本玩 49 个游戏的检查点。

## 核心原理

- **像素编码。** 相邻两帧先做逐像素最大化以减弱闪烁，再取亮度、缩到 84×84 并堆叠四帧；三个卷积层接 512 单元隐藏层，输出每个合法动作的 Q 值。
- **学习。** 在线网络用于选择行为和给当前状态估值；独立目标网络计算后继的最大 Q，每隔一段时间从在线网络拷贝参数。非终止转移引入折扣未来值，终止转移只留奖励。论文 Extended Data Table 1 给出目标同步间隔 10,000。
- **误差尺度。** 训练奖励裁剪到 ±1，TD 误差也裁剪到 ±1；前者改训练奖励尺度，后者限制大误差对梯度的影响。评测不裁剪原分。这里目标动作的最大化和估值都由目标网络完成，不能当作 Double DQN 的分离规则。

## 流程总览

```mermaid
flowchart LR
  F["模拟器帧与奖励"] --> S["两帧最大化、亮度缩放、四帧堆叠"]
  S --> Q["在线 Q：行为与当前估值"]
  Q --> E["模拟器执行离散动作"]
  E --> F
  E --> R["保存交互转移"]
  R --> B["随机回放小批量"]
  B --> T["冻结的目标 Q：后继估值"]
  T --> L["比较 TD 误差并更新在线 Q"]
  L --> Q
  Q -.->|定期复制权重| T
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant U as run_cpu
  participant T as train_agent.lua
  participant E as AleWrap 游戏环境
  participant N as NeuralQLearner
  participant R as TransitionTable
  U->>T: LuaJIT 启动并传入环境、网络及训练参数
  T->>E: setup 后 getState 读取首帧
  loop 训练步
    T->>N: perceive reward screen terminal
    N->>R: 写入前一转移并取最近历史
    opt 预热完成且到达更新步
      N->>R: qLearnMinibatch 采样回放
      N->>N: getQUpdate 计算目标值及 TD 误差
    end
    N->>N: 达到周期时克隆在线网络
    N-->>T: 返回动作索引
    T->>E: step 或终止时重启游戏
  end
  T->>T: 定期评估，保存模型及训练记录为 t7
```

该图追踪的是官方 Lua 实现，不是现代 PyTorch 重写。本次未装旧版 Torch 或启动 Atari 训练。

## 评测与对比

作者报告 **43/49** 优于所比较的旧 RL 方法，**29/49** 超过人类归一化分数的 75% 阈值。图 3 是按 (模型分−随机分)/(人类分−随机分) 归一化，人类基线为 100%，所以 29 不是“超人类”的游戏数。不同游戏分别训练；Montezuma’s Revenge 仍在随机基线附近。2013 论文的 6/7 与 3/7 用当时不同的测试口径，不能直接当成前后同条件对照。

## 结论

这项研究建立了大规模像素控制基线；最可迁移的做法是分开在线估值、冻结目标与回放采样，而非借用 Atari 的奖励或分数阈值。

- 调试时将经验采样、梯度更新和目标同步的计数分开。
- 保留随机与独立基线，以及原始成绩和归一化分数。
- 不用游戏得分推断连续控制、安全驾驶或机器人部署能力。

## 工程实践

官方 `run_cpu` 配置 `convnet_atari3`、`net_downsample_2x_full_y` 和四帧历史；通过 `train_agent.lua` 周期运行不学习的评估并写出 `.t7`。LuaJIT、Torch7、Xitari、AleWrap 和合法自备 ROM 都是复现前置；仓库公开可读，不代表商业使用获得授权。

## 局限与风险

离散动作、奖励密度与训练/评估设定对成绩影响很大；人类归一化可能被多个数量级大的分数拉偏，应看每项游戏分布。该对照未覆盖跨游戏免训练或真机扰动。

## 关联页面

- [基于价值的强化学习](../methods/value-based-reinforcement-learning.md)：目标估值与 Double DQN 的动作选择/估值分离。
- [强化学习](../methods/reinforcement-learning.md)：理解回放样本与在线环境交互的分工。
- [2013 年 Atari DQN](./paper-playing-atari-deep-reinforcement-learning.md)：早期算法并无独立周期目标网络。

## 参考来源

- [Nature 论文及 DeepMind 官方 PDF](../../sources/papers/human-level-control-drl-2015.md)
- [DQN 3.0 固定版仓库与许可](../../sources/repos/deepmind-dqn-nature-2015.md)

## 推荐继续阅读

- [DeepMind 正文、Methods 及扩展数据](https://deepmind-media.storage.googleapis.com/dqn/DQNNaturePaper.pdf)
