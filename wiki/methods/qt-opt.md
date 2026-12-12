---
type: method
tags: [rl, manipulation, vision, continuous-actions, off-policy, google-robotics]
status: complete
updated: 2026-12-12
related:
  - ./reinforcement-learning.md
  - ./mt-opt.md
  - ../concepts/sim2real.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/qt-opt-arxiv-1806-10293v3.md
  - ../../sources/blogs/ted_xiao_embodied_three_eras_primary_refs.md
summary: "QT-Opt 不另训 actor；用 CEM 对深度 Q 近似选动作、构造训练目标。真机放回测评中，58 万次异策抓取为 87%，加约 2.8 万次在线数据后为 96%。"
original:
  - ../../sources/papers/qt-opt-arxiv-1806-10293v3.md
---

# QT-Opt（面向视觉抓取的连续动作 Q 学习）

## 一句话定义

**QT-Opt** 只学一个状态—动作价值函数，使用随机搜索近似动作最大值，把 [Q 学习](../formalizations/bellman-equation.md) 扩展到视觉条件下的连续机械臂操作。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| CEM | Cross-Entropy Method | 采样动作并用高分样本重拟合搜索分布 |
| Q | Action-Value Function | 某状态下执行给定动作的期望回报 |

## 为什么重要

能复用不同历史策略和多机采集的数据，为闭环抓取学习重抓、移动物体等多步行为；无须另训一个 actor 近似最大化。

## 主要技术路线与核心机制


```mermaid
flowchart LR
  H["历史回合和在线收集"] --> R["转移回放"]
  R --> B["Bellman workers 计算目标"]
  B --> L["带标签的训练环形缓冲区"]
  L --> Q["训练 workers 更新 Q"]
  Q --> A["CEM 根据当前图像重新选动作"]
  A --> H
```

- §4 用第一目标网络做 CEM 选动作，两份滞后目标对同一动作取较小的估值，再叠加即时奖励；损失使用交叉熵。CEM 每轮 64 个候选、取 6 个精英，共两轮，也用于在机器人上选动作。
- §5 输入包括肩部单目 RGB、夹爪开合状态、夹爪相对底部的高度；动作包括 XYZ 位移、正弦/余弦编码的偏航变化、开合指令和结束指令。提物成功是终局信号；训练还使用每个未结束步 −0.05 的时间惩罚。
- 表 1：七台机器人各做 102 次的放回真机测试中，58 万次历史抓取训练版为 87%，再联合收集约 2.8 万次为 96%；不放回清箱中同一联合微调策略前 30 次抓取为 76%，30 次内清空 2/5 箱。

## 工程实践

对齐相机裁剪、夹爪状态、结束动作和稀疏奖励判定；分开报告有放回抓取成功率和不放回清箱。把候选打分与机器人周期放在同一延迟预算里，不把加大 CEM 批量视为零成本。

### 源码运行时序（公开 critic 测试，静态核对）

```mermaid
sequenceDiagram
  participant Test as t2r_models_test
  participant Fix as T2RModelFixture
  participant Critic as LegacyGraspingModelWrapper
  participant Net as Grasping44 flexible network
  Test->>Fix: test_random_train 传入模型模块和名称
  Fix->>Critic: 用假输入构建 critic 和训练图
  Critic->>Net: q_func 评分图像、状态和候选动作
  Net-->>Critic: 预测值送入 critic 损失
  Test->>Fix: test_inference 用 action_batch_size 64 验证输出
```

[固定源码](https://github.com/google-research/tensor2robot/tree/034f49c435168151930c6a07abea48b0df58b74b/research/qtopt) 只覆盖 critic 的模拟输入训练和推理测试。CEM 动作闭环和分布式 Bellman 打标来自论文；发布 README 明确目标进程未开源。本次未执行。

## 局限

依赖训练分布、抓取奖励和真实数据。实际连续动作最大化仅为近似，单目观测也不是完全可观察；96% 不可推广到任意物体、复杂操控或清箱吞吐。

## 推荐继续阅读

原文 §4.1–4.3、§6 表 1、附录 D/F；再用 MT-Opt 看多任务共享。

## 关联页面

- [贝尔曼方程](../formalizations/bellman-equation.md) · [强化学习](./reinforcement-learning.md)
- [MT-Opt](./mt-opt.md) · [操作任务](../tasks/manipulation.md)
- [Sim2Real](../concepts/sim2real.md) · [CycleGAN Sim2Real](./cyclegan-sim2real.md)

## 参考来源

- [论文与公开 critic 源码核对](../../sources/papers/qt-opt-arxiv-1806-10293v3.md)
