---
type: entity
project_id: emelia
arxiv: "2612.16207"
project: https://nangongyeee.github.io/Emelia/
code: https://github.com/Nangongyeee/Emelia
tags: [paper, humanoid, loco-manipulation, world-action-model]
status: complete
updated: 2026-12-18
summary: "Emelia 让探索策略采样稀疏目标，用结果与步态筛选轨迹，再以闭环跟踪和 DAgger 反哺目标条件策略。"
original: ../../sources/papers/emelia-arxiv-2612-16207.md
sources:
  - ../../sources/papers/emelia-arxiv-2612-16207.md
  - ../../sources/repos/emelia.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/whole-body-motion-tracking.md
---

# Emelia：探索、掌握与蒸馏的人形移动操作 | Emelia: An Exploration–Mastery–Distillation Loop for Generalizable Humanoid Locomanipulation

## 一句话定义

从少量重定向参考起步，让机器人在仿真里自己试出新轨迹；把合格轨迹练成闭环跟踪技能，再教给只需要目标位置而不需要参考轨迹的策略。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| PPO | Proximal Policy Optimization | 把保留轨迹练成能纠偏的跟踪技能 |
| DAgger | Dataset Aggregation | 学生实际访问的状态由冻结教师标注动作 |
| WAM | World–Action Model | 训练时加未来状态监督的探索网络 |
| FSQ | Finite Scalar Quantization | 部署模型给全身解码器的量化动作表示 |

## 为什么重要

物体到达目的地，不代表动作适合迁移。论文中只看终点的回路也能填满目标网格，换到 MuJoCo 却明显失效；过程筛选才把步态和交互质量纳入数据增长。

## 核心机制

1. **探索：** 按实际到达位置把目标环划成 128 个极坐标格子，优先尝试稀疏区。轨迹须通过物体终点、未跌倒、交互与步态检查才入库。
2. **掌握：** 把新轨迹当参考，用 PPO 训练闭环跟踪器，练会偏离参考时的纠正动作，而不是直接拟合成功回放。
3. **蒸馏：** 学生驱动仿真，冻结的掌握策略给纠正标签；探索 WAM 的 30 帧未来状态是辅助训练目标，执行时只走动作分支。
4. **部署与探索分开：** 真机用另行蒸馏的目标条件策略，接收本体历史、物体位姿与尺寸、相对目标、交互类型。其内部产生两个 32 维 FSQ 潜表示，冻结 SONIC 解码成 29 个关节目标；不是 GR00T–SONIC 的动作接口。

```mermaid
flowchart LR
    D["ULTRA 种子轨迹"] --> E["目标条件探索"]
    E --> C["终点与过程筛选"]
    C --> B["扩展参考库"]
    B --> M["PPO 闭环掌握"]
    M --> A["在线 DAgger"]
    A --> E
    M --> R["部署蒸馏与冻结 SONIC 解码"]
```

## 评测与证据

| 口径 | 作者报告 |
|---|---|
| Isaac Gym，5 项，每项 4,096 个未见目标 | 651 → 8,211 条参考；平均覆盖 40.8 → 128 格，成功率 52.85% → 77.93%。100% 指覆盖格子，不是成功率 |
| MuJoCo 零样本，探索器对照 | 过程筛选后 74.1%，只看终点的条件 40.7% |
| Unitree G1，6 项、4 个方向 | 122/128、零跌倒；50 Hz、OptiTrack 位姿输入；拉箱不在五项公开仿真示例中 |

## 与其他工作对比

与基于固定种子库的参考跟踪路线（Seed：ULTRA 开源数据集，平均覆盖 40.8/128 格、5 项 OOD 成功率 52.85%）相比，Emelia 经过 3 轮「探索–掌握–蒸馏」把参考库从 651 条扩充至 8,211 条，网格覆盖达到 128/128，5 项 OOD 成功率提升至 77.93%（ID：85.92% → 87.74%）。在跨仿真迁移对比（§IV-B）中，仅按终点筛选的探索器在零样本 MuJoCo 中成功率为 40.7%，而加入步态与交互过程筛选后达到 74.1%；部署时采用只接收目标位置的 FSQ 学生策略并由冻结 SONIC 解码，区别于需要全程稠密参考轨迹或高层 TAMP 规划的方案。

## 结论

扩张数据覆盖、保证闭环可学和让学生接住教师技能，是同一循环的三道门槛。

- 同时测格子覆盖、过程合格率和跨仿真通过率，不用单个终点分数替代三者。
- 不把训练期状态预测描述成部署一定要先生成未来。
- 真机成绩描述特定物体、动作和动捕条件，不能当作无外部定位的视觉泛化。

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant S as sim2sim.py
    participant W as EmeliaSimWorld
    participant U as UltraStudent
    participant O as ONNX Runtime
    S->>W: 初始化 G1、物体与目标
    loop 每个控制周期
        S->>W: 读取关节、基座和物体状态
        S->>U: act 及目标
        U->>O: 送观测到融合的部署模型
        O-->>U: 动作
        U-->>S: 关节目标
        S->>W: 推进多个 MuJoCo 物理子步
    end
```

## 工程实践

先用发布的五任务 MuJoCo 入口验证坐标、步态和终点。公开 ONNX 内已融合 SONIC 解码器，仿真不必启动独立 SONIC；真机另有走路与交接栈。此条未跑模型或真机。

## 局限与风险

公开的是部署代码、ONNX 和参考包，不是完整训练管线。随仓仿真示例还以 XY 误差和低速度连续判定落稳；不要不加说明地把它等同于论文三维终点判据。

## 关联页面

- [移动操作](../tasks/loco-manipulation.md)：通用目标条件策略与阶段化控制的取舍。
- [全身运动跟踪](../methods/whole-body-motion-tracking.md)：如何用闭环跟踪将参考变成可纠正动作。
- [人形移动操作纵深](../../roadmap/depth-loco-manipulation.md)：生成式模型和 WAM 分支。

## 参考来源

- [论文全文归档](../../sources/papers/emelia-arxiv-2612-16207.md) · [部署源码与发布文件核对](../../sources/repos/emelia.md)。

## 推荐继续阅读

- [作者项目页](https://nangongyeee.github.io/Emelia/) · [权重及参考动作](https://huggingface.co/yeager1225/Emelia)。
