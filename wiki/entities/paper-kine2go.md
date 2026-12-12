---
type: entity
project_id: kine2go
arxiv: "2606.14433"
project: "https://nomagiclab.github.io/kine2go-pipeline/"
code: "https://github.com/nomagiclab/kine2go-pipeline"
tags: [quadruped, unitree-go2, motion-retargeting, imitation-learning, dataset, genesis]
status: complete
updated: 2026-12-12
summary: "Kine2Go 将多来源四足动作重定向到 Unitree Go2，并以 Genesis 中的 PPO 模仿生成 800 条运动学 rollout。"
related:
  - ../concepts/motion-retargeting.md
  - ./go2-motion-imitation.md
  - ./genesis-world-10.md
sources:
  - ../../sources/papers/health-next500-369-kine2go.md
  - ../../sources/papers/kine2go_arxiv_2606_14433.md
  - ../../sources/sites/kine2go-project.md
  - ../../sources/repos/kine2go-pipeline.md
original: ../../sources/papers/health-next500-369-kine2go.md
---

# Kine2Go：Unitree Go2 多步态运动学数据集

Kine2Go 是面向 Unitree Go2 的四足运动学数据集与生成管线：将狗、马和合成机器人动作重定向到 Go2，在 Genesis 中训练逐动作 PPO 模仿策略，再采集扰动 rollout。它提供动作先验及其策略生成的状态—电机命令轨迹，适合模仿学习与运动数据建模。

## 一句话定义

§6 的 Kine2Go 由 40 个策略生成 800 条 Unitree Go2 状态—动作轨迹；§3 分离形态重定向、运动模仿、采集与筛选。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| Go2 | Unitree Go2 Quadruped Robot | 数据集目标四足机器人 |
| MoCap | Motion Capture | 上游参考动作来源之一 |
| IK | Inverse Kinematics | 将源动作映射到 Go2 关节与足端约束 |
| PPO | Proximal Policy Optimization | 逐参考动作训练的模仿策略 |
| RL | Reinforcement Learning | 在仿真中训练运动跟踪策略 |

## 数据与生成流程

论文与数据卡报告 40 段参考动作，来源包括 AI4Animation 狗动作、Vienna Horse Data Collection 马动作和 Solo8 四足动作；每段参考动作训练一个策略，采集 20 条扰动 rollout，总计 800 条。目标机器人为 12 驱动关节 Go2，仿真和采集使用 Genesis，数据采集频率为 60 Hz。

```mermaid
flowchart LR
  source["狗 / 马 / Solo8 参考动作"] --> retarget["逐帧 IK 重定向到 Go2"]
  retarget --> imitation["Genesis 中 PPO 模仿训练"]
  imitation --> rollout["采集 20 条扰动 rollout"]
  rollout --> filter["过滤摔倒、碰撞与偏离轨迹"]
```

数据卡提供读取接口：参考动作数组为 (T, 61) 的 float32；片段元数据包含来源、许可、频率与帧数，另有配置和 rollout 逐步记录。请以数据集的实际文件与 schema 为准，使用前检查所需字段。

## 为什么重要

数据字段要先核对；同一形态下可用不同来源的策略轨迹作步态学习，不能把它们当成实机采样。

## 核心原理

§6 的 Kine2Go 由 40 个策略生成 800 条 Unitree Go2 状态—动作轨迹；§3 分离形态重定向、运动模仿、采集与筛选。

## 评测与质量控制

已归档的论文摘要、项目页与数据卡给出的是数据规模与生成流程（40 段参考 × 20 条 rollout = 800 条，60 Hz），未摘录逐动作跟踪误差、过滤保留率或下游策略的量化评测。管线内置的质量控制是 rollout 过滤：剔除摔倒、碰撞和偏离参考轨迹的片段。使用前建议自行测量：

- **重定向质量：** 逐帧 IK 后的足端滑动、关节限位与自碰撞；
- **跟踪质量：** 每段 PPO 策略相对参考动作的关节/根位姿误差；
- **扰动覆盖：** 20 条扰动 rollout 的状态分布是否足以支撑下游模仿或 BFM 正则化。

## 与其他工作对比

| 工作 | 动作来源与产物 | 与 Kine2Go 的差异 |
|------|----------------|-------------------|
| [Go2 Motion Imitation](./go2-motion-imitation.md) | MoCap → Genesis 重定向 + 关节速度匹配 RL | 同为 Go2 + Genesis 的模仿管线；它提供代码路径，Kine2Go 额外发布 40 段参考与 800 条 rollout 的成品数据集 |
| [PAN Motion Retargeting](./pan-motion-retargeting.md) | 学习式按身体部位注意力重定向 | PAN 解决跨结构映射本身；Kine2Go 用逐帧 IK 做重定向，重心在后续物理跟踪与轨迹采集 |
| [WalkTheDog](./walk-the-dog.md) | 相位流形上的人↔狗无监督对齐 | 面向动画与运动匹配，不产出机器人可执行的电机命令；Kine2Go 的轨迹经过仿真物理跟踪，含状态—电机命令 |

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant Raw as "源 MoCap"
  participant Retarget as "motion_retargeting"
  participant Genesis as "Genesis 仿真"
  participant PPO as "motion_imitation / PPO"
  participant Gather as "tools/gather_trajectories.py"
  Raw->>Retarget: 读取参考动作并求解逐帧 IK
  Retarget->>Genesis: 写出 Go2 参考轨迹
  Genesis->>PPO: 提供环境状态与动作执行
  PPO->>Genesis: 输出跟踪动作
  PPO->>Gather: 导出训练策略
  Gather->>Genesis: 按策略采集扰动 rollout
  Gather-->>Raw: 保存状态、电机命令、元数据与视频
```

关键复现路径为 motion_retargeting → motion_imitation → tools/gather_trajectories.py；具体环境安装与命令以官方 README 为准。

## 适用范围与许可

- 适合研究 Go2 运动模仿、动物动作到四足机器人的运动重定向，以及策略生成轨迹作为 BFM 训练或正则化数据。
- 这是仿真生成的运动学与控制轨迹集合；不应将其当作 Go2 真机传感器采集数据。
- pipeline 代码为 BSD-3-Clause；数据集不是统一许可。数据卡列出 AI4Animation 子集为 CC BY-NC 4.0、VHDC 子集为 CC BY-SA 4.0、Solo8 子集为 BSD-3-Clause；片段许可以各目录 clip.json 的 license 字段为准。商用或再分发前需逐片段核对原始许可及衍生数据条件。

## 结论

Kine2Go 的主要价值是提供一条可复现的「跨形态动作重定向 → RL 物理跟踪 → 扰动轨迹采集」数据生产流程，而非大规模真机经验数据。

- 研究模仿学习时，可把 40 段参考动作作为技能覆盖，把 800 条 rollout 作为带策略行为的数据。
- 复现或扩展时，优先检查逐帧重定向质量、仿真跟踪误差与过滤规则；论文的总量不能替代这些质量指标。
- 商用或再分发时，逐片段按上游许可处理，不能仅依据 pipeline 的 BSD-3-Clause 许可证。

## 工程实践

数据字段要先核对；同一形态下可用不同来源的策略轨迹作步态学习，不能把它们当成实机采样。

## 局限与风险

§7.1 说明仅覆盖平地，未纳入质量较低的跳跃轨迹，仿真不提供 Go2 足压。

## 一手资料复核

§6 的 Kine2Go 由 40 个策略生成 800 条 Unitree Go2 状态—动作轨迹；§3 分离形态重定向、运动模仿、采集与筛选。

§7.1 说明仅覆盖平地，未纳入质量较低的跳跃轨迹，仿真不提供 Go2 足压。

## 关联页面

- [动作重定向](../methods/motion-retargeting-gmr.md) — 延伸阅读，理解跨本体运动映射。
- [Motion Retargeting](../concepts/motion-retargeting.md)
- [Go2 Motion Imitation](./go2-motion-imitation.md) — 另一套 Go2 Genesis 运动模仿实现，可对照其重定向格式与训练设置。
- [Genesis World 1.0](./genesis-world-10.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [一手资料与原文核对](../../sources/papers/health-next500-369-kine2go.md)

- [Kine2Go 论文摘录](../../sources/papers/kine2go_arxiv_2606_14433.md)
- [Kine2Go 项目页](../../sources/sites/kine2go-project.md)
- [Kine2Go pipeline 仓库](../../sources/repos/kine2go-pipeline.md)

## 推荐继续阅读

- [官方数据集卡](https://huggingface.co/datasets/MIMUW-Robotics/kine2go) — 查看完整数据文件、元数据及逐片段许可。
- [官方 pipeline](https://github.com/nomagiclab/kine2go-pipeline) — 查看环境、训练和采集脚本。
