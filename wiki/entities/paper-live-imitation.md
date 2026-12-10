---
type: entity
title: "Live Imitation｜在人工接管中实时学习双臂操作"
project_id: live-imitation
project: https://aneeshers.github.io/live-imitation/
code: https://github.com/Aneeshers/live-imitation
tags: [paper, stanford, imitation-learning, reinforcement-learning, bimanual, manipulation, diffusion-policy]
status: complete
updated: 2026-12-08
original:
  - ../../sources/papers/live-imitation.md
  - ../../sources/repos/aneeshers-live-imitation.md
related:
  - ../methods/dagger.md
  - ../methods/diffusion-policy.md
  - ../methods/action-chunking.md
  - ../tasks/bimanual-manipulation.md
  - ./paper-flash-aloha.md
sources:
  - ../../sources/papers/live-imitation.md
  - ../../sources/repos/aneeshers-live-imitation.md
summary: "斯坦福 Live Imitation 从随机权重开始，在真机采集人工接管数据的同时更新扩散策略，每次推理查询使用最新可用权重；可叠加选择式或残差强化学习，不需要单独的离线示范与预训练阶段。"
---

# Live Imitation: Robot Learning in Minutes｜在人工接管中实时学习双臂操作

## 一句话定义

**Live Imitation** 把人工接管、扩散策略训练和真机推理并行运行，在任务尚未结束时，下一次推理查询就能用上已经发布的新权重。

## 英文缩写速查

| 缩写 | 全称 | 含义 |
|---|---|---|
| IL | Imitation Learning | 模仿学习 |
| BC | Behavior Cloning | 用成功回合中的示教动作做监督学习 |
| HG-DAgger | Human-Gated Dataset Aggregation | 由人选择接管时机 |
| IDQL | Implicit Diffusion Q-Learning | 文中用于按价值选扩散候选的变体 |
| RL | Reinforcement Learning | 以回合成功标注作稀疏奖励 |

## 为什么重要

在[双臂操作](../tasks/bimanual-manipulation.md)里，纠错后的策略如果要等下一轮上线，操作者常会重复修正同一种失误。论文在匹配样本数的剪纸与倒酒实验里，把反馈从分钟级重训练轮次缩短到在线更新后，以约一半墙钟时间取得更高成功率。区别不只是训练得快，也在于下一条接管数据由更及时更新的策略产生。

## 核心机制

1. 机器人从随机初始化开始，不做单独的离线预训练。操作者可切换到动觉示教，回合末标注成败；手动示教后的可选无手重放，旨在减少演示图像中操作者双手与自主部署之间的差别。
2. [扩散策略](../methods/diffusion-policy.md)只对成功回合中可用的示教段做 BC，策略自身动作不是模仿标签。全部回合可保留给可选 RL；这一数据流承接[人工接管式 DAgger](../methods/dagger.md)，但不必等待多轮采集后再重新部署。
3. 可选 IDQL 用 critic 对候选动作做选择，可选残差 RL 则冻结基础策略后学习有界修正。这两条不是默认同时运行，冻结策略的收益也要结合 critic 更新预算理解。

```mermaid
flowchart LR
  O["真机观测与当前策略"] --> R["操作者接管或策略控制"]
  R --> E["回合结束：标注成败"]
  E --> B["全部回合进入缓存"]
  B --> S["成功回合的示教段"]
  S --> T["异步训练扩散策略"]
  T --> P["发布权重快照"]
  P --> O
  B --> Q["可选：候选重选或残差 RL"]
```

## 工程实践与适配

## 源码运行时序图

论文双臂共 14 维关节位置输入和动作，使用三路 RGB。默认是 20 Hz 控制和[动作块](../methods/action-chunking.md)的 5 预测 / 4 执行：提前一拍查询，跳过已经承诺的首步。Actor 的回合上传与推理请求分路；训练器更新权重，下一次查询在学习端用最新可用版本，而不是把权重反复传到机器人。定制 CUDA 实现围绕两张 A40 调优，仓库另有原生 JAX 路径。

```mermaid
sequenceDiagram
  participant A as actor.py
  participant S as learner/server.py
  participant D as 回合记录与训练缓冲
  participant L as JAX 或定制 CUDA 学习器
  A->>S: 独立连接上传已标注回合
  S->>D: 保存 HDF5 和账本
  S->>L: 加入该回合可用训练行
  loop 后台学习
    L->>D: 取样训练
    L->>L: 更新可用于推理的快照
  end
  A->>S: 提前一拍发送观测和推理请求
  S->>L: 按当前可用参数生成动作块
  L-->>A: 经服务端返回候选动作
  A->>A: 检查并衔接本段动作
```

## 评测与对比

- 作者报告九项双臂真机任务中七项达到 88%–100%（通电后 17–40 分钟），两个最难任务在一小时内达到 63%–69%；该范围包含可选 RL 变体，不是纯 IL 的统一成绩。
- 剪纸与倒酒的纯 IL 分别在 20 和 22 分钟取得 16/16 次评估成功；匹配总样本的批式重训对照分别为 69% 和 75%，用时 40 和 44 分钟（图 4）。该结论限于这两项对照。
- 附录 B 报告定制实现训练并发时请求往返中位数 11.8 ms、策略滞后中位数 115 ms；二者定义不同，均不是机械臂的端到端执行延迟。

## 结论

实验表明，缩短人工纠错到策略更新的间隔，在作者的双臂平台上可同时节省墙钟时间和重复纠错。

## 局限与风险

可以复用的是让纠错尽快改变下一次查询所用策略的流程，不是把某项任务的训练时长外推给所有机器人。这里没有单独离线示范阶段，**但有人示范、接管、复位和标注**；结果是逐任务学习，不是跨任务泛化。当前公开源码快照未见根 LICENSE，未确认发布任务权重或示范数据；本次仅做合成消息帧测试，未运行 GPU 或真机。

## 关联页面

- [DAgger](../methods/dagger.md) · [Diffusion Policy](../methods/diffusion-policy.md) · [双臂操作](../tasks/bimanual-manipulation.md)
- [Flash ALOHA](./paper-flash-aloha.md)：可对照动觉示教，但不要把前者的离线示教方案当作本篇的在线训练架构。

## 参考来源

- [32 页作者预印本及实验核对](../../sources/papers/live-imitation.md)
- [固定提交、公开边界与运行链](../../sources/repos/aneeshers-live-imitation.md)

## 继续阅读

- [作者项目页](https://aneeshers.github.io/live-imitation/) · [公开实现](https://github.com/Aneeshers/live-imitation)
