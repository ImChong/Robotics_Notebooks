---
type: entity
tags: [flexion, sim2real, real2sim, robot-learning, reinforcement-learning, manipulation, humanoid]
status: complete
updated: 2026-12-04
project_id: flexion-fuse
project: https://flexion.ai/news/fuse-a-new-post-training-paradigm-for-robot-learning
related:
  - ./flexion-reflect-v1.md
  - ./flexion-niantic-nvidia-rgb-sim2real-pipeline.md
  - ../concepts/sim2real.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
  - ../tasks/humanoid-locomotion.md
sources:
  - ../../sources/blogs/flexion_fuse_2026-12-03.md
original: ../../sources/blogs/flexion_fuse_2026-12-03.md
summary: "Flexion Unified Skill Engine（FUSE）是 Flexion 的仿真强化学习技能后训练管线，把场景变体、并行训练、真机评估和跨本体重训接到一起。官方对八项选定技能各做 100 次真机评估，单项至少 96%，合计约 98%，不能外推到所有任务。"
---

# Flexion FUSE：机器人技能仿真后训练引擎 / Flexion Unified Skill Engine

## 一句话定义

FUSE 把采录场景、生成变体、任务定义、仿真强化学习、真机评估和跨本体重训串起来。它产出可部署技能；Reflect v1.5 是官方随文宣布的第一个由 FUSE 支撑的机器人智能模型版本，不是仿真器。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| FUSE | Flexion Unified Skill Engine | 从仿真练习到真机技能的生产流程 |
| RL | Reinforcement Learning | 基于与环境交互及反馈改进策略 |

## 为什么重要

值得借鉴的不是只换一个更快的仿真器，而是把每项技能的**环境、目标和评估**做成可复用的训练资产。新本体先复用任务定义，再练出自己的策略；真机失败则可以反向帮助定位仿真误差。

## 核心机制

- **FuseGen 对应的场景生成环节：** 用实景录制重建任务，再扩展环境参数。例如从一段开门录像得到场景，在仿真中改变布局、门重、铰链刚度、把手和接近角。发布文展示了这个流程，不足以证明能自动处理任意场景、动作或复位条件。
- **FuseSim 对应的高吞吐训练环节：** Flexion 改造了 Newton 的内部实现，同时优化物理仿真、模型和算力调度，使大量平行环境可用于强化学习。公开的 Newton 不是 FuseSim 的可运行发行版。
- **迁移与反馈：** 先在真机上验证，按失败现象改进系统辨识、传感器噪声等仿真条件，再在仿真重训。跨本体保留训练环境、目标和评估，新机器人替换本体后仍需练习；不是把旧机器人权重直接原样部署。

```mermaid
flowchart LR
  A["真实任务录制"] --> B["场景重建与变体"]
  B --> C["统一训练环境、目标与评估"]
  C --> D["仿真并行强化学习"]
  D --> E["真机部署与评估"]
  E --> F["检查失败与仿真实机差距"]
  F --> B
  C --> G["替换本体并复用任务配置"]
  G --> D
```

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践：怎样解读数字

| 公开结果 | 适用范围 |
|---|---|
| **真机单项至少 96%，合计约 98%** | 官方选取 8 项全程在仿真学习的技能，各测 100 次；是任务成功率，不是跨所有技能或任务的准确率。固定臂插管单例与八技能汇总也不是同一个统计口径。 |
| **50 GPU 小时后超过 95%** | 官方图 3 的代表技能平均值；1、10 GPU 小时分别约为 26%、72%。不要与图 5 的八项真机 96% 下限合为同一试验。 |
| **训练快 1.7–4.8 倍** | 图 2 是三种技能上相对 Isaac Lab + PhysX 的训练测量，另展示 Isaac Lab + Newton；约 2 倍策略更新速度是另一项对 rsl_rl 的测量。不能推广成相对 PhysX、Newton 和 MuJoCo 都快 3–4 倍，也不能换算为同等幅度的成本节省。 |
| **移植耗时中位数不足 10%** | 相对同一技能首次构建时间；发布文统计 51 项新技能与 40 次移植，覆盖 15 多种平台。历史中位数不表示每次都只需 10%，也不保证后续递归移植继续同比缩短。 |
| **工程干预减少而非归零** | 三次以内干预达到训练目标的技能，占各启动季度技能比例从 Q1 的 6% 升至 Q4 的 38%。干预指工程师调整任务、仿真或训练配置；全无人运行仍是后续目标。 |

## 局限与发布状态

- 固定臂插管案例中，朴素仿真预报 98%，对应策略真机全败。Flexion 回灌真机数据校准后，逐位姿仿真与实机差距平均 12→5 个百分点，真机成功率 85%→96%。这说明**吞吐量不能代替接触物理和传感器建模**。
- 证据来自发布方，尚未独立复测。官网未提供足以复算对外传播的成本倍数的完整对照协议，不将其视作普适成本结论。
- 截至 2026-12-04，官网已发布技术文章和演示，并宣布 Reflect v1.5；未核实 FUSE/FuseSim/FuseGen 的公开可运行源码、数据集或权重，也未核实 Reflect v1.5 可下载权重。公开上游 Newton 不等于整栈开源。

## 关联页面

- [Flexion Reflect v1.0](./flexion-reflect-v1.md)：既有平台节点，侧重任务编排、运动层、控制和运行时。
- [Flexion RGB Sim2Real 管线](./flexion-niantic-nvidia-rgb-sim2real-pipeline.md)：早先的 RGB 导航重建与策略迁移案例，不等同于 FUSE。
- [强化学习](../methods/reinforcement-learning.md) · [Sim2Real](../concepts/sim2real.md) · [机器人操作](../tasks/manipulation.md) · [人形移动](../tasks/humanoid-locomotion.md)

## 参考来源

- [Flexion 官方全文（2026-12-03，含图 1–8 和演示）](https://flexion.ai/news/fuse-a-new-post-training-paradigm-for-robot-learning) · [资料归档](../../sources/blogs/flexion_fuse_2026-12-03.md)
- [Flexion 技术页：Reflect 与训练闭环](https://flexion.ai/technology)
- [Newton 上游仓库](https://github.com/newton-physics/newton)

## 推荐继续阅读

- [Sim2Real](../concepts/sim2real.md)：迁移时如何验证仿真误差和真机表现。
- [强化学习](../methods/reinforcement-learning.md)：任务目标、奖励、训练与评估的基本分工。
