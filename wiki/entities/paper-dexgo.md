---
type: entity
project_id: dexgo
arxiv: "2611.36195"
project: https://egoista0326.github.io/dexgo/
tags: [paper, dexterity, dexterous-manipulation, reinforcement-learning, eth]
status: complete
updated: 2026-12-23
summary: "DexGO 通过四能力依赖图与各任务独立的奖励核退火，令单手策略在换握时同步搬动物体；公开浏览器 actor 141/147 维，训练与真实机器人部署代码待发布。"
original:
  - ../../sources/papers/dexgo-arxiv-2611-36195.md
  - ../../sources/sites/dexgo-project.md
sources:
  - ../../sources/papers/dexgo-arxiv-2611-36195.md
  - ../../sources/sites/dexgo-project.md
related:
  - ../concepts/dexterous-kinematics.md
  - ../concepts/contact-rich-manipulation.md
  - ../methods/reinforcement-learning.md
  - ../tasks/manipulation.md
  - ./paper-dexhot.md
---

# DexGO：搬运物体时同步改变抓握构型

## 一句话定义

给定最终抓握和物体世界位姿，强化学习策略同时协调腕部运动、手内转动、滑移和抓握类型切换，无须中间参考轨迹。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 强化学习 |
| PPO | Proximal Policy Optimization | 策略更新算法 |
| DoF | Degrees of Freedom | 自由度 |
| MLP | Multilayer Perceptron | 策略与价值网络 |
| PD | Proportional-Derivative | 比例微分控制 |
| R/T/G/L | Reorientation / Translation / Grasp type change / Relocation | 四项基础操作能力 |

## 为什么重要

把工具移到目标位姿并不表示已经可以使用它：例如螺丝刀搬到工位，但仍是包络握持，而下一步需要捏持。DexGO 将最终抓握与物体世界位姿同时设为条件。和先学四个独立技能再切换不同，它为每种手训练一套共享的条件策略，困难组合由简单任务逐渐解锁。

| 项目 | 内容 |
|---|---|
| 机构 | 苏黎世联邦理工（ETH Zürich） |
| 作者 | Jiaxin Li、Hui Zhang、Mark Zander、Mirko Meboldt |
| 论文 | 2026-11-26 arXiv v1；14页，含 S1–S3 |
| 平台 | Isaac Lab 仿真；MANO 26 DoF、Sharpa Wave 28 DoF |
| 发布状态 | [项目页](https://egoista0326.github.io/dexgo/) 正式代码标为 soon；[浏览器演示](https://egoista0326.github.io/dexgo/demo/) 已提供部分推理代码及两套 actor 参数 |

## 核心原理

- **目标条件**：世界物体位姿 $G^*$、腕坐标系中的物体位姿 $C^*$、指关节目标 $q^*$；由前两者确定目标腕姿 $H^*=G^*(C^*)^{-1}$。当前抓握从每个对象的可行抓握库采样。物体模型和仿真位姿已知，不把它误读为 RGB 到动作。
- **15 项课程**：R 手内旋转（长轴最多 150°）、T 手内平移（1–10 cm）、G 捏持/包络互换、L 世界重定位（最多60cm/120°）。任务是四能力的非空子集；例如 GL 必须先分别学会 G、L，RTGL 的四个三能力子集均学会才解锁。采样权重是解锁标记乘以失败率，难任务得到更多练习；运行时没有15套不同策略。
- **每项任务独立退火**：目标距离包含归一化腕位姿、手物位姿、手指误差，过大腕误差经对数压缩以免掩盖手物调整。奖励核为 $\exp(-E_t^2/(2\sigma^2))$；各任务从 $\sigma=10$ 开始，过去400目标在当前阈值的成功率超过0.4才下降（依次经8、6.4、5.12、4.1、3.28、2.62、2、1.4、1、0.7至0.5），低于2视为已学会。另加丢物惩罚、接触覆盖、指力矩与动作二阶差分正则。此阈值不是毫米距离。
- **非线性观测**：保留空间误差的方向，用饱和径向对数缩放（Eq.5）放大小偏差相对权重、压缩远目标；物体相对误差、腕姿误差、近邻表面向量均在当前腕坐标系表达。

## 流程总览

```mermaid
flowchart TD
    B["已验证初始/目标抓握库"] --> C["四能力与15任务先修图"]
    C --> S["采样已解锁任务与目标"]
    S --> O["当前仿真状态和目标误差"]
    O --> E["腕坐标系空间非线性编码"]
    E --> P["共享 PPO actor / critic"]
    P --> A["腕平移旋转增量 + 指关节增量"]
    A --> D["PD 与物理仿真"]
    D --> O
    D --> R["各任务成功统计及核奖励"]
    R --> C
    R --> P
```

## 输入输出及频率

原文 Table S3：MANO actor 141 维、critic 294 维、action 26 维；Sharpa 分别 147、302、28。各为独立 512–256–128 ELU actor/critic，critic 另看仿真特权量（含接触力）。下面是从官方网页的 `actor_mlp.json`、`encoder.js` 核对的**浏览器 actor 实际零基索引**，不是凭论文式(4)顺序猜测：

| 字段 | MANO 索引 | Sharpa 索引 | 含义 |
|---|---:|---:|---|
| finger_position | 0–19 | 0–21 | 按各关节范围归一化当前指角 |
| finger_pd_error | 20–39 | 22–43 | 上一位置目标减实际指角，按范围缩放 |
| object_goal | 40–45 | 44–49 | 物体世界目标相对当前状态的腕坐标位置3/旋转向量3 |
| gravity_direction | 46–48 | 50–52 | 腕坐标系单位重力方向 |
| surface | 49–108 | 53–112 | 20 个手部 link 到最近物体表面点的三维向量 |
| process_relation | 109–114 | 113–118 | 当前物体坐标变换到目标手物关系所确定腕姿的误差 |
| task_wrist_error | 115–120 | 119–124 | 世界目标腕姿误差（位置3/旋转3） |
| finger_reference | 121–140 | 125–146 | 当前指角减参考指角，经有符号饱和非线性 |

归一化器使用各 actor 文件均值、标准差并截断至 ±5。局部几何 link 排列与关节排列均取对应手的 control.json，不能按电机 ID 推断。动作 0–2 为当前腕坐标系平移，3–5 旋转；6 起为手指，MANO 分组依次食指6–9、中指10–13、小指14–17、无名指18–21、拇指22–25；Sharpa 食指6–9、中指10–13、小指14–18、无名指19–22、拇指23–27。每项 clip 至 ±1 后缩放 0.03m、0.06rad、0.0417rad。腕部参考当前测量位姿，指角参考先前命令累计，再限制在关节范围。

论文训练物理120 Hz、动作20 Hz（50ms）。演示的物理为480 Hz（24子步/动作），策略仍是20 Hz 仿真时间。它们均不是实际机器人电机控制频率。

## 源码运行时序图

以下仅针对已公开的浏览器推理资产，非 Isaac Lab 训练源码。实际入口和清单链接见[项目归档](../../sources/sites/dexgo-project.md)。

```mermaid
sequenceDiagram
    participant U as main.js
    participant W as sim.worker.js
    participant C as ChainRunner
    participant E as Episode.step
    participant M as MlpPolicy
    participant P as World / MuJoCo
    U->>W: init hand/object/mode
    W->>M: load actor_mlp.json + bin
    W->>P: load scene XML / assets
    W->>C: select start and goal
    loop 每个策略步
        C->>E: step
        E->>M: encodeActor(current state, goal, target)
        M-->>E: 26 / 28 action
        E->>P: decodeAction, 24 PD physics substeps
        P-->>E: updated state
        E-->>C: errors / goal state
        C-->>W: done / drop / timeout
        W-->>U: frame / goal / chain info
    end
```

2026-12-23 用公开二进制及作者 MLP 模块在 Node CPU 测试一次合成零输入，MANO 141→26 和 Sharpa 147→28 均输出有限值；未运行整段仿真和任务成功率复现。浏览器的目标 gate 比论文宽松（15mm/15°、3步、无指误差或双指接触要求），还有 dwell 与失败重启，不能把演示成功计入下表。

## 实验与评测

在 123 个随机生成细长物体训练，46 个未见生成物体测试；MANO 抓握库 46,754 包络与132,200捏持。训练并行8000环境、每回合600控制步，单 RTX 4090 约48h；均为作者报告。严格测试最长1200步，需5步连续满足：不掉物、世界及手物位姿误差均≤5mm/5°、指误差 $P_t\le0.5$（约12°关节平均偏差）、至少2指接触，物体速度<2cm/s和0.4rad/s。测试总回合数未明确列出。

## 与 DexGen 及不同手型对比

| 条件（严格标准） | 同类抓握 TL/RL/RTL 平均 | 变型 GL/TGL/RGL 平均 | RTGL |
|---|---:|---:|---:|
| DexGen 适配基线（同训练预算） | 44.0% | 0.2% | 0.1% |
| DexGO MANO | 92.1% | 67.8% | 60.5% |
| DexGO Sharpa（重新训练） | 88.5% | 66.2% | 59.5% |
| MANO，20件未见日常物体 | 88.9% | 60.1% | 48.9% |

宽松标准（10mm/10°、指误差≤1）MANO 为94.7/70.6/63.1%。日常物体仅评估各自适用任务，所有目标包含 L；手内平移要求持握部至少110mm，不能当作20×7全量试验。附表S4 中黄瓜的 RTGL 仅8.5%，水瓶同类均值34.8%，说明几何变化仍困难。

消融（严格 RTGL）：完整60.5%；取消解锁50.5%；取消任务图和独立核宽35.5%；线性编码48.2%；固定核宽2/6/10分别1.4/28.2/9.6%。其作用不能用静态宽核替代。图S1为三随机种子的15任务训练曲线，而非独立实机重复。

## 结论

**DexGO 的主要增益是明确的最终手物目标与能力课程，让同一手的单策略联合换握、搬运，不是依赖轨迹跟踪或切换15个专家。**

1. 先验抓握池与可测手物相对姿态是输入契约，换目标只更新条件值。
2. 对比训练时固定核宽、独立退火与任务解锁，避免容易任务提前收紧全部奖励。
3. 单独记录同类、换握、四能力组合的成功率和掉物率，附严格阈值。
4. 不把 Sharpa 独立训练视为跨手零样本迁移。
5. 如用公开浏览器推理进一步复核，先对照实际字段、关节名、仿真子步和成功 gate；不把网页交互当成真机结果。

## 工程实践

- 先在[公开交互演示](https://egoista0326.github.io/dexgo/demo/)中同一手/物体分别选择 L、GL 或手动目标，观察腕运动与手指换握的差别，记录失败重启而不仅是最后画面。
- 自建复现实验应隔离抓握库、目标生成、近邻表面编码、actor 控制与判定器；固定初始/目标、随机种子、仿真频率和严格门槛再比较消融。若转向真实臂手，额外验收可达性、状态估计、执行器约束及掉物保护。
- 作者训练采用 rollout 16、4 minibatches、5 epochs、初始学习率 3e-4（KL 自适应）、折扣0.99、GAE 0.95；没有可运行的训练入口，不能保证照表复现。

## 局限与风险

- 论文评估为仿真中已持物状态，6 DoF 浮动腕不包含真实机械臂可达性、碰撞或臂手动力学。没有真实机器人验证、视觉定位或触觉闭环实验；actor 使用仿真物体位姿与表面几何。
- 虽无需人类动作示范，仍依赖每物体的可行初始和最终抓握库，由独立抓取策略生成并经过举升/接触筛选。长时程为外部给定离散目标序列，不代表从自然语言自主规划任务。
- 正式训练/真机部署源码、完整抓握库和独立许可证尚未确认公开；网页运行资产可获取不意味着可再分发。不能从作者网页推出真实硬件 PD 增益或安全阈值。

## 关联页面

- [灵巧手运动学](../concepts/dexterous-kinematics.md)
- [接触丰富操作](../concepts/contact-rich-manipulation.md)
- [强化学习](../methods/reinforcement-learning.md)
- [操作任务](../tasks/manipulation.md)
- [DexHOT](./paper-dexhot.md)：局部手物配置转换与子目标串接的邻近路线，实际腕部接口和评价条件不同。
- [接触操作纵深路线](../../roadmap/depth-contact-manipulation.md)

## 参考来源

- [论文原文及补充材料归档](../../sources/papers/dexgo-arxiv-2611-36195.md)
- [官方站点、实际推理接口与公开边界](../../sources/sites/dexgo-project.md)

## 推荐继续阅读

- [原文 PDF（v1）](https://arxiv.org/pdf/2611.36195v1)
- [官方交互演示](https://egoista0326.github.io/dexgo/demo/)
