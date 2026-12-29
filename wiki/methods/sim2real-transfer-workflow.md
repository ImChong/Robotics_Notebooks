---
type: method
tags: [sim2real, simulation, robotics]
status: complete
updated: 2026-12-29
summary: "将仿真中的感知模型或控制策略接入真实系统，逐项测量、缩小并验证实际迁移误差。"
sources:
  - ../../sources/papers/tan_quadruped_sim2real_reading_arxiv_1804_10332.md
original:
  - ../../sources/papers/tan_quadruped_sim2real_reading_arxiv_1804_10332.md
related:
  - ../entities/dronelab.md
  - ../entities/paper-robotdlss.md
  - ../concepts/sim2real.md
  - sim2real-joint-sysid-experiment-design.md
  - domain-adaptation-for-sim2real.md
  - ../concepts/domain-randomization.md
---

# Sim-to-Real Transfer Workflow · Sim2Real 迁移工作流

## 一句话定义

将仿真中的感知模型或控制策略接入真实系统，逐项测量、缩小并验证实际迁移误差。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| SI | System Identification | 从实际输入输出估计仿真参数 |
| DR | Domain Randomization | 对残余不确定量做分布训练 |
| RL | Reinforcement Learning | 可用于仿真中学习反馈策略 |
| HIL | Hardware-in-the-Loop | 软硬件接口的分级验证方式 |

## 为什么重要

仿真回报高不代表能通过真机验收。执行器、控制周期或观测时延如果错配，策略甚至无法取得它训练时预期的反馈。

[JoyAI-Sim](../entities/paper-joyai-sim.md) 提供了用真机配对任务校准数字孪生的例子：把同一动作的复播一致性与闭环策略检查点的排序一致性分开核验。

[Giant Swing](../entities/paper-giant-swing-dual-arm-robot.md) 显示悬挂任务的接触凸包几何、并联机构奇异、动作延迟和支撑结构振动均会影响迁移；MuJoCo 9/10、真机2/2，唯一仿真失败来自切换命令传输，说明闭环验收应覆盖系统通信而非只看策略。

## 主要技术路线（核心机制）

先冻结传感／动作合约并对时，再用测量标定差距最大的环节；对可量化但不能唯一确定的残差做随机化。Tan 等人的四足案例把执行器模型与时延显式纳入 Bullet 仿真，同时用了动态参数随机化、外扰与紧凑观测；它验证的是组合系统在 Minitaur 上的步法，不是单靠随机化。

```mermaid
flowchart LR
    A["冻结观测·动作·时钟接口"] --> B["真机离线测量、辨识"]
    B --> C["仿真标定与参数残差覆盖"]
    C --> D["离线重放及受控实验"]
    D --> E["真机指标与失败记录"]
    E -->|定位偏差| B
```

## 工程实践

1. 对齐坐标系、单位、关节顺序、观测采集时刻、命令时间戳与实际周期；用日志比对设定、执行与反馈。
2. 用保留的系统辨识数据验证仿真，再在第二仿真器或离线重放中检查接口与边界。日志中区分平均时延、尾部抖动、丢包和饱和。
3. 由受控、低风险的动作开始；先定义现场保护、停机条件和失败回退，再报告速度跟踪、约束超限率、成功率和扰动恢复。

## 局限与风险

模型标定不能消除全部接触、磨损或传感偏差；随机化范围过大也可能拒学有用行为。仿真器一致不是安全证明；没有独立真机数据不要写“迁移通过”。

## 关联页面

- [RobotDLSS](../entities/paper-robotdlss.md) — 参考条件重渲染保持模拟动作标签，区分视觉数据与动力学迁移，检查蒸馏速度和许可。

- [Real2Sim-Anything：从录像重建可评分的仿真任务](../entities/real2sim-anything.md)：同一个项目把场景复原、物理校准和轨迹验收拆成独立产物，比较时可定位失败在哪一环。


- [ASRC](../entities/paper-asrc-sim-real-cotraining.md)：将真机和仿真的数据采集与策略训练错开，用更多的新鲜轨迹推进在线更新。


- [ReEmbody](../entities/paper-reembody.md)：借源示范生成目标本体的数据并微调，区分零目标真机示范与免训练。
- [RoboSimReady](../entities/paper-robosimready.md)：在几何相似之外分别评估资产可加载、物理稳定和实际交互。
- [Real2Gym](../entities/paper-real2gym.md)：把视频重建、仿真验证与技能复用接在一起；[GPT6-real2sim](../entities/gpt6-real2sim.md) 则可对照视觉拟合与接触复演之间的差距。
- [InSpatio-R2S2R](../entities/inspatio-r2s2r.md)：同一双臂工位上对照三种策略与不同真机分布；公开物体资产不等于公开训练轨迹。

- [Sim2Real](../concepts/sim2real.md)
- [关节辨识实验](sim2real-joint-sysid-experiment-design.md)
- [视觉域适应](domain-adaptation-for-sim2real.md)
- [域随机化](../concepts/domain-randomization.md)

- [COLD](../entities/paper-cold.md)：使用同步日志和有限轨迹编辑跨回合修正灵巧装配，最终单次示范与可靠性验收分开。

- [dronelab](../entities/dronelab.md)：区分日志重放、模拟闭环与真实系统结果。

## 相关研究：仿真先验与真实适配

- [ASID：主动探索辨识仿真参数](../entities/paper-asid.md)：先在粗略模拟器训练信息性探索策略，再用一次真机探索辨识物理参数，更新模拟器优化下游任务策略。
- [SGFT：仿真价值引导真机微调](../entities/paper-sgft.md)：冻结仿真价值函数作为势函数，缩短在线真实RL的有效搜索视野，以短模型滚动适应低层动力学错设。

## 参考来源

- [Tan 等人的四足 Sim2Real 一手资料归档](../../sources/papers/tan_quadruped_sim2real_reading_arxiv_1804_10332.md)

## 推荐继续阅读

- [CURRY](../entities/paper-curry.md)：先验证 Isaac Gym 到 MuJoCo 的迁移，再单列 G1 真机证据；跨模拟器成功不等于真机通过。

- [SimScale](../entities/paper-simscale-agentic.md)：用类别级资产生成器和一条仿真人工示范生成多几何、多姿态的双臂训练数据。

- [Vedder：机器人学习的最后一项研究议程](../entities/article-vedder-end-of-robot-learning.md)：比较三类后训练环境的采样与复位成本；研究观点需要真机留出集检验。

- [Tan 等人的四足 Sim2Real 原文](https://arxiv.org/html/1804.10332v2)
