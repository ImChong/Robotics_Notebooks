---
type: method
tags: [reinforcement-learning, skill-switching, humanoid, skill-graph, motion-imitation, unitree-g1]
status: complete
updated: 2026-12-12
related:
  - ./imitation-learning.md
  - ./any2track.md
  - ./ams.md
  - ../entities/unitree-g1.md
  - ../concepts/whole-body-control.md
sources:
  - ../../sources/papers/switch_humanoid.md
summary: "Switch 用跨技能参考图、缓冲感知跟踪器和在线调度切换技能；MuJoCo 三个难度各 50 回合报告 100% SSR，不是真机成功率。"
original:
  - ../../sources/papers/switch_humanoid.md
---

# Switch: 敏捷技能切换框架

> **Query 产物**：本页由「人形机器人如何实现不同技能间的平滑切换」研究触发。

## 一句话定义

**Switch** 用预训练的全身跟踪器执行技能图上的参考片段，并让上层调度器在指令变化、参考结束或误差触阈时重新选入口。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| PPO | Proximal Policy Optimization | 人形/足式 locomotion 中最常用的 on-policy 策略梯度算法 |
| Reward | Reward Function | 塑造强化学习策略行为的标量反馈 |
| Sim2Real | Simulation to Real | 把仿真中学到的策略迁移落地真机的工程主线 |
| G1 | Unitree G1 Humanoid | 宇树入门级教育科研人形平台 |

## 为什么重要

两段技能各自能跟踪，并不代表任意帧之间能稳定切换。跨技能边和缓冲节点提供过渡样例，调度器把切换和恢复明确做成一项决策。

## 核心技术路线与核心机制

```mermaid
flowchart LR
  M["多技能 MoCap 数据帧"] --> G["1. 构建增强技能图<br/>(运动学相似跨技能边 + 缓冲节点)"]
  G --> P["2. Buffer-Aware PPO 训练<br/>(常规节点跟踪 + 缓冲节点可达性 + FGR 防滑步)"]
  P --> R["3. 部署闭环调度<br/>按误差阈值选择重新接入、急停或恢复"]
  R --> G1["整机参考跟踪与控制"]
```

### 1. 训练：接近的参考帧、过渡样本和接触标签

- 图节点是重定向参考帧，边包括序列内邻接和跨技能最近邻；局部距离加和关节位姿、关节速度和局部刚体位置差。
- 跨技能差距大的连接插入可探索的缓冲节点；这些节点以首个非缓冲后继作为奖励参考，观测包括离缓冲终点的剩余步数。参考状态初始化只在过渡前采样，避免跳过过渡训练。
- §III-B 公式 (6) 的 FGR 比较实测二值足地接触与参考标签，惩罚不匹配；不是把接触时足端速度直接乘进奖励。

### 2. 部署和实验：区分规划选项和验证协议

- 在线可选逆向多源最短路，或低延迟的最近邻（NN）入口。论文真机章节说明硬件用 NN，而非声称真机运行全局图搜索。触发过大偏差时，先阻尼急停，待静止后再执行含起身片段的恢复路径。
- 表 II：IsaacGym 训练后在 MuJoCo 中对一次、两次、三次切换各试 50 回合，Switch 各难度均报告 100% SSR；纯 Base 都是 2%，GMT 为 30%、10%、2%。失败判据是模仿中根相对平均刚体位置误差超过 0.5 m，非安全认证。
- 图 3 中 500 N 踢球扰动会使机器人跌倒，重规划用于恢复；不是“不跌倒承受 500 N”。图 5 的随机 25 N 推扰为仿真对比。实体平台为 29-DoF Unitree G1，板载 Jetson Orin NX；论文策略信号的 23 维关节指令不能与整机总自由度混写。

## 工程实践

先分开验证单技能跟踪、一次和多次切换、误差后急停及恢复。记录入口相似度、是否启动最近邻/最短路、首次越阈帧、是否人工干预，以及真机与仿真试验数量。公开可查的是论文接口，未核实作者实现或运行。

## 局限

可规划过渡由建图时覆盖的动作和连接限制；相似度近似可达性不能证明碰撞或人身安全。仿真的 SSR 不能推广到任意实机场地与受扰情况。

## 推荐继续阅读

先看图 2 与 §III-C 区分训练/部署的边代价和规划选项，再查表 II 与图 3/5 的切换和扰动口径。

## 关联页面

- [全身控制](../concepts/whole-body-control.md)

- [模仿学习 (Imitation Learning)](./imitation-learning.md) — Switch 的基础训练范式。
- [Any2Track & RGMT](./any2track.md) — 基准对比方法，侧重于通用跟踪。
- [AMS](./ams.md) — 侧重于物理可行性过滤。
- [Unitree G1](../entities/unitree-g1.md) — Switch 的实验验证平台。
- [CHOREO（论文实体）](../entities/paper-choreo.md) — **免训练** 轨迹库 + 边界过渡组合；与 Switch 的 **图内 RL 切换** 对照阅读。
- [Query：人形运动跟踪方法选型指南](../queries/humanoid-motion-tracking-method-selection.md) — Switch 在选型链里的位置：叠在通用 tracker 之上的多技能切换编排层。

## 参考来源

- [sources/papers/switch_humanoid.md](../../sources/papers/switch_humanoid.md)
- Lau et al., *Switch: Learning Agile Skills Switching for Humanoid Robots*, 2026.
