---
type: entity
project_id: trackerlab-supermimic
code: https://github.com/Renforce-Dynamics/trackerlab-supermimic
tags: [humanoid, locomotion, motion-tracking, reinforcement-learning, world-model, isaac-lab, unitree-g1]
status: complete
updated: 2026-12-09
summary: "TrackerLab SuperMimic 是独立的非官方复现，提供 G1 等机器人的动作数据准备、PhysX 世界模型训练、完整片段评估与 TorchScript 导出。"
original:
  - ../../sources/repos/trackerlab-supermimic.md
sources:
  - ../../sources/repos/trackerlab-supermimic.md
related:
  - ../methods/amp-reward.md
  - ../methods/whole-body-motion-tracking.md
  - ./instantamp.md
---

# TrackerLab SuperMimic：多机器人的动作跟踪训练与导出 | TrackerLab SuperMimic: Multi-Robot Motion-Tracking Training and Export

## 一句话定义

TrackerLab SuperMimic 是基于 SuperMimic Vibed 改写的非官方复现，把已重定向的动作经过参考管理、仿真采样与世界模型训练，输出可评估和导出的全身策略。

## 英文缩写速查

| 缩写 | 英文全称 | 用途 |
|---|---|---|
| AMP | Adversarial Motion Priors | 用判别器提供动作风格奖励 |
| BPTT | Backpropagation Through Time | 沿世界模型的想象轨迹反传 |
| FK | Forward Kinematics | 从根位姿和关节计算各跟踪连杆状态 |
| CSV | Comma-Separated Values | 保存根位姿和关节角的动作文件格式 |

## 为什么重要

[全身动作跟踪](../methods/whole-body-motion-tracking.md)不只依赖训练器，也依赖关节顺序、采样率、终止帧和评估分母。这个实现把参考运动缓冲与训练转移缓冲分开，便于追查问题落在参考数据、仿真边界还是优化过程。它还提供另一类用 [AMP 奖励](../methods/amp-reward.md) 的速度／技能命令任务：这类 actor 不读参考动作帧，与逐帧跟踪是不同目标。

## 核心原理

- G1 跟踪示例使用已由上游重定向的 40 条 LAFAN1 CSV；36 列分别为根位置、XYZW 四元数、29 个 SDK 顺序关节角。数据从 30 Hz 插值到 50 Hz，计算速度与跟踪连杆状态。参考超出片段末尾时保持末位姿、将外推速度置零，记录的最终帧速度保持不变。
- IsaacLab 2.3.2 / Isaac Sim 5.1 的 PhysX 环境将重置前的终止状态保存到训练回放。策略更新前先用转移数据拟合 8 步自回归世界模型，再沿 32 个想象步反传。标准跟踪 preset 的前 500 次迭代只拟合世界模型。
- 默认 G1 跟踪导出为 `policy.ts`，含归一化：`(B, 10, 99)` 本体观测历史和 `(B, 730)` 参考目标，输出 `(B, 29)` 无量纲动作。关节顺序和缩放见 `metadata.json`，不能把此签名套给命令策略。

```mermaid
flowchart LR
  S["已重定向的运动 CSV"] --> M["MotionLib：重采样和 FK"]
  M --> R["MotionBuffer / MotionManager：参考与重置"]
  R --> E["PhysX 环境"]
  P["跟踪策略"] --> E
  E --> B["训练回放：保留终止并屏蔽跨回合采样"]
  B --> W["拟合 8 步世界模型"]
  W --> I["32 步想象轨迹与 BPTT"]
  I --> P
  P --> V["完整片段评估与 TorchScript 导出"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant C as train.py
  participant M as MotionLib 与 MotionManager
  participant E as TrackingSim
  participant R as ReplayBuffer
  participant A as SuperMimic runner
  participant X as evaluate.py 与 export_policy.py
  C->>M: 读取固定动作配置和 CSV
  C->>E: 启动 Isaac Sim 并构造环境
  loop 采样并训练
    E->>M: 获取参考目标并维护重置队列
    A->>E: 应用动作并步进
    E-->>A: 返回含重置前末状态的转移
    A->>R: 保存转移及参考索引
    R-->>A: 返回带回合边界掩码的序列
    A->>A: 拟合世界模型，预热后更新策略
  end
  A-->>X: 提供保存的检查点
  X->>E: 评估入口执行确定性完整片段
  X->>X: 导出入口保存归一化策略及接口元数据
```

`train.py` 仅启动入口；训练迭代在 `algorithms/supermimic/runner.py`。渲染入口用 MuJoCo 回放已记录的 PhysX 状态，不等于在 MuJoCo 中重新闭环运行策略。

## 工程实践与结果

| 证据 | 可得结论 |
|---|---|
| 作者报告 8,096 环境、RTX PRO 6000、单种子 2,000 迭代约 23.71 分钟，完整片段归一化回报 0.5416，40 条中 12 条失败 | 是 TrackerLab 父实现上的指定配置，不等于 [InstantAMP](./instantamp.md) 的 5090 速度/起身任务计时。 |
| 同一既有 32,000 迭代检查点评估得 0.8694663，40 条中无失败 | 是对训练来源动作库的完整片段评估，不能当作未见动作泛化或真机结果。 |
| `tasks.py list` 返回 46 个任务标识；源码编译检查通过 | 只验证 CPU 任务发现和语法，没有加载权重或启动仿真。 |

评估从参考片段首帧开始，使用确定性动作与固定摩擦、关闭随机化；提前失败后剩余参考帧记零，并同时记录按片段和按帧加权的分数。部署前先验证关节及归一化接口，再判断是否需要外部资产。独立 Warp 入口使用准备好的 root83 缓存，不能沿用 PhysX 结果作为 Warp 训练验证。

## 局限与风险

这是非官方复现，未覆盖原论文完整的 BONES-SEED 基准及真机迁移。仓库不随附机器人模型、数据或检查点。新命令控制／AMP 实验与历史运动跟踪演示不能等同；公开 Warp 集成仍需在目标 GPU 上验证。

## 参考来源

- [固定版本的官方仓库归档](../../sources/repos/trackerlab-supermimic.md)

## 关联页面

- [AMP 奖励](../methods/amp-reward.md)
- [全身动作跟踪](../methods/whole-body-motion-tracking.md)
- [InstantAMP](./instantamp.md)

## 推荐继续阅读

- [上游数据与模块职责](https://github.com/Renforce-Dynamics/trackerlab-supermimic/blob/5d1af044f1943b7f6347f14ea1d1f9dd1a58a458/docs/data_flow.md)
