---
type: entity
project_id: optimist-world-action-value
code: https://github.com/MaxSobolMark/Optimist
repository_owner: MaxSobolMark
institutions: [cmu]
tags: [repo, world-action-model, bimanual, cross-embodiment]
status: complete
updated: 2026-12-17
project: https://maxsobolmark.com/optimist/
original: ../../sources/blogs/optimist-cmu-aire.md
sources:
  - ../../sources/blogs/optimist-cmu-aire.md
related:
  - ../concepts/world-action-models.md
  - ../methods/generative-world-models.md
  - ../tasks/bimanual-manipulation.md
summary: "Optimist 以生成的未来视频推断统一末端动作，在五套留出真机配置上评估无需目标本体微调的双臂操作。"
---

# Optimist：以未来视频驱动跨本体双臂操作 | Optimist: Zero-Shot Bimanual Manipulation with a World-Action-Value Model

## 一句话定义

Optimist 先根据相机历史和子任务指令想象未来，再把未来视觉表征解成双臂末端轨迹；换本体时复用动作语义，不复用关节编号。

## 英文缩写速查

| 缩写 | 含义 | 本项目中的用途 |
|---|---|---|
| WAM | World Action Model | 连接未来视觉预测与机器人动作 |
| UMI | Universal Manipulation Interface | 提供一种手持采集数据来源 |
| IQL | Implicit Q-Learning | 训练状态价值 V 与候选未来评分 Q |

## 为什么重要

机械臂自由度和关节顺序变化后，相同的「抓起并放入箱子」仍可用夹爪相对位姿表达。Optimist 把这种动作接口与推理期视频预测结合，测试不提供新本体示范、不微调时还能做多少，而非只在同本体上换物体。

## 核心机制

```mermaid
flowchart LR
    D["机器人示范、人类第一视角、UMI"] --> A["多视角与状态时间对齐、质量过滤、语言标注"]
    A --> V["LTX-2.5 视频骨干中训练并蒸馏"]
    O["顶视与双腕 RGB、夹爪开度、子任务"] --> V
    V --> F["生成未来视频表征"]
    F --> E["动作专家：结合近期本体状态"]
    F --> Q["可选价值专家：给候选未来评分"]
    E --> T["相对当前夹爪位姿的双臂轨迹"]
    T --> R["机器人适配器和底层控制"]
    R --> O
```

14B 指 LTX-2.5 视频骨干。相机历史只编码一次，在去噪步骤之间复用；蒸馏版用四步生成未来。动作专家读取各层视频特征和 1.5 秒本体历史，输出 3 秒、30 Hz 的夹爪位姿与开合目标。30 Hz 是轨迹采样频率，不是服务每秒推理 30 次。V 估计当前状态，Q 按目标给预测未来打分；不要把可选评分接口当成论文式真机对照已验证的多候选收益。

## 工程实践

- 更换机器人仍需机器人 SDK 适配、顶视和双腕相机同步、提供关节或末端状态，并设定相对臂位与抓取点；零样本不等于零集成。
- 作者在 RTX PRO 6000 上报告视频预测 302 ms、含 VAE 编码与动作预测的策略推理 579 ms；不是端到端任务用时。默认服务验证配置为 96 GB 显卡，磁盘按约 123 GB 预留，不能据此推断 8 GB RTX 3070 可用。
- 真机对照使用高层 VLM 生成子任务，Inkling 2 Mini 检查完成；成绩不应直接归因于单独运行的动作模型。

### 源码运行时序（静态核对）

依据固定提交的 [serve.sh](https://github.com/MaxSobolMark/Optimist/blob/2cb8a0e5218f596976bb534ec1f05a34437a6fd2/scripts/release/serve.sh)、[launch.py](https://github.com/MaxSobolMark/Optimist/blob/2cb8a0e5218f596976bb534ec1f05a34437a6fd2/scripts/release/launch.py) 及 [rig policy client](https://github.com/MaxSobolMark/Optimist/blob/2cb8a0e5218f596976bb534ec1f05a34437a6fd2/apps/planner_harness/rig_client/policy.py)。

```mermaid
sequenceDiagram
    participant L as release launcher
    participant S as serve_policy
    participant H as planner harness
    participant R as robot adapter
    L->>S: 校验并准备权重后启动策略服务
    R->>H: 同步图像、夹爪与本体状态
    H->>S: 观测历史和当前子任务
    S->>S: 生成未来视觉表征并解出动作轨迹
    S-->>H: 返回动作计划
    H->>R: 交由本体执行接口
    R-->>H: 反馈最新观测，进入下一轮
```

## 局限

作者评估涵盖三套 YAM、一套双臂 UR7e 和一套双臂 xArm。最接近训练分布的 ABC 式 YAM 单列；剩余十个任务与机器人组合中，平均成功率 Optimist 51.5%、Dream-1 16.5%。训练集无 xArm 示范，该配置叠 T 恤 70%、装箱 45%，Dream-1 两项均为 0%。这些是指定配置的作者报告，不是对任意机器人的保证。

发布代码、权重与数据工具不等于完整训练快照全部可取；部分数据源需另取上游材料，部分历史校正工具未发布。未在本 wiki 复跑训练、推理或真机动作。

## 关联

- [生成式世界模型](../methods/generative-world-models.md)：视觉预测在此直接进入动作专家的条件。
- [双臂操作](../tasks/bimanual-manipulation.md)：共享任务输出语义，仍保留本体侧映射与执行。
- [世界动作模型](../concepts/world-action-models.md)：与训练使用未来监督、推理不生成未来的路线区分。

## 参考来源

- [作者项目页与技术正文](https://maxsobolmark.com/optimist/)
- [原文和源码归档](../../sources/blogs/optimist-cmu-aire.md)
- [官方代码与发布说明](https://github.com/MaxSobolMark/Optimist)

## 继续阅读

- [官方数据覆盖表](https://github.com/MaxSobolMark/Optimist/blob/2cb8a0e5218f596976bb534ec1f05a34437a6fd2/docs/release/assets.md#source-coverage)：按视频、动作和价值训练分别判断数据可复现性。
