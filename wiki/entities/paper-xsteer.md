---
type: entity
project_id: xsteer
tags: [paper, benchmark, manipulation, instruction-following, robot-learning]
status: complete
updated: 2026-12-19
project: https://xsteerbench.github.io/
code: https://github.com/CoCoMatrix/XSteer
summary: "给机器人换一条命令、一段示范或上一次试错的记录，检查它是否改变了行为，而不是沿用训练中学到的默认动作。"
original:
  - ../../sources/papers/xsteer.md
sources:
  - ../../sources/papers/xsteer.md
  - ../../sources/sites/xsteer.md
  - ../../sources/repos/xsteer.md
  - ../../sources/datasets/xsteer.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/imitation-learning.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./paper-roboinf.md
---

# XSteer：机器人策略可引导性基准 / XSteer: A Benchmark for Robot Policy Steerability

## 一句话定义

给机器人换一条命令、一段示范或上一次试错的记录，检查它是否改变了行为，而不是沿用训练中学到的默认动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| SR | Success Rate | 在指定条件下达到成功判据的回合比例 |
| S1 | System 1 | 执行低层动作的学习策略 |
| S2 | System 2 | 可通过分步语言或视觉标记引导 S1 的推理系统 |

## 为什么重要

机器人总拿左边的杯子，碰上任务恰好要求拿左边时也会成功。让它拿右边才知道它是听懂了，还是只记得训练场景中的默认动作。XSteer 用原任务作对照，再改变一个与行为有关的条件，诊断目标定位、运动方式、子任务组合与失败后恢复。论文团队包括 COCO Matrix、清华大学、东南大学等；项目负责人为 He-Yang Xu 与 Pingyue Sheng。

## 核心原理

| 赛道 | 给策略什么 | 如何识别是否用到线索 |
|---|---|---|
| Instruct（告诉） | 任务语言、分步语言或视觉标记 | 改变对象语义、空间关系、对象绑定、路径或技能组合，使默认行为不再通过 |
| Imitate（示范） | 来自另一布局的人手或机器人示范视频 | 当前布局不同，不能照搬轨迹，要迁移目标、动作方式或顺序；构建管线中部分人手视频由 MiniMax H3 合成，不是实采人手数据 |
| Iterate（试错） | 重试时可读的上一次执行记录 | 在同一个重试初态对照仅有当前历史与额外提供前一轮历史；可按前一轮成功与失败分层；权重保持冻结 |

```mermaid
flowchart LR
  A["原任务与原训练数据"] --> B["改动任务条件并保留原任务对照"]
  B --> T["Instruct：任务词语、分步语言或画面标记"]
  B --> S["Imitate：另一布局下的示范视频"]
  B --> R["Iterate：以同一重试初态对比历史条件"]
  T --> E["平台适配器执行并评分"]
  S --> E
  R --> E
  E --> M["分别报告成功率、可引导比与线索增益"]
```

论文 §3 的 Steer 是在原任务成功率超过阈值的任务上，先逐任务算变体 SR÷原任务 SR，再平均；同种子配对不保证原任务和变体初态完全一样。没有成对原任务的 Sequence 不计算这个比值。线索增益是在同一个变体上比较加线索与不加线索的成功率差，不与 Steer 混用。

## 工程实践

从固定版本的 RoboTwin Instruct 和 Standard 套件开始：用同一策略对照原任务，固定套件版本、种子、动作空间和预算。子任务依赖对象或目标绑定时测画面上的点或框；测试技能顺序时另做分步文本对照。低成本检查已加载官方冻结套件，核对了左右杯指令、30 条正式评测条目及公开 Iterate 登记的 140 个实例；没有启动仿真或运行模型。仓库的静止 demo 策略用于确认接口与日志，不是成功率基线。

## 源码运行时序图

按公开 `scripts/evaluate.py`、`xsteer/evaluate.py`、`xsteer/interface/policy_eval.py` 静态核对 RoboTwin 执行路径。S2 可选，按步数间隔在动作块之间更新，不代表异步实时推理。

```mermaid
sequenceDiagram
  participant E as evaluate CLI
  participant P as 平台适配器
  participant H as 可选 S2 规划器
  participant L as S1 策略
  E->>E: 载入冻结套件并选 entry 与 seed
  E->>P: reset(entry, seed)
  E->>L: reset(seed)
  loop 直到达到步数上限或回合结束
    P-->>E: 原生观测转为标准观测
    opt 首次规划或到达 S2 更新间隔
      E->>H: plan(obs, commands)
      H-->>E: 带时间步的命令及可选图像标记
    end
    E->>L: act(obs)
    L-->>E: 返回动作块
    E->>P: 逐步校验并执行动作
  end
  E->>P: check_success(entry)
  E->>E: 写入 results.jsonl、rubric 与命令日志
```

## 评测

- **范围：** 论文列出 2,020 项任务（Instruct 1,100、Imitate 720、Iterate 200）；主实验用 470 项 XSteer-Core（241 / 189 / 40）。附录 C.3 指出常规每任务 25 次，前沿智能体因成本用 10 个种子。公开仓库此版本的 Iterate 登记为 28 个任务、140 个实例，不能与论文的三个统计口径混用。
- **仿真：** 在 RoboTwin 2.0，π0.5 和 OpenWAM-α 在对应原任务上为 59.3% 和 92.0%，在 Motion 变体上均为 0%。Iterate 的 GPT-6.2 Sol 在 RoboTwin 2.0 与 RoboCasa365 上，重试时保留当前完整历史为 67.1%，再给第一轮记录为 83.6%（论文表 1）；初次失败子集为 36.8%→62.1%（表 2）。部分端到端策略反而受历史干扰，不能把重试增益理解成权重更新。
- **真机：** 附录 D 在 Astribot S1、双臂 AgileX PiPER、Fourier GR3 上共测十项任务，每种条件十次；原任务评测的八项平均由 45.0%→77.5%，变体评测的五项由 22.0%→74.0%（仅语言指令 vs 加视觉线索；两组任务有交集）。这不是全基准的真机成绩，也未在真机上报告三条赛道的齐全结果。

## 与其他工作对比

- **对比单测原任务成功率**：原任务表现高不代表策略听懂或响应了新条件；在 RoboTwin 2.0 上，π0.5 与 OpenWAM-α 在对应原任务达到 59.3% 和 92.0%，但换到 Motion 变体后均降至 0%，说明配对变体对照能暴露训练集默认动作惯性。
- **对比 [RoboInF](paper-roboinf.md)**：RoboInF 更聚焦同场景下指令切换与过程约束保真度；XSteer 在 Instruct 之外还以统一框架并行评测跨布局示范（Imitate）与冻结权重下的跨轮试错历史（Iterate）。
- **对比纯语言指令与视觉线索 / 历史条件**：真机对照中叠加视觉线索较仅语言指令将原任务与变体平均成功率分别由 45.0%→77.5% 与 22.0%→74.0%；Iterate 赛道中 GPT-6.2 Sol 加入第一轮记录后由 67.1% 升至 83.6%（初次失败子集 36.8%→62.1%），而部分端到端策略反而受历史干扰。

## 结论

**一句话总判：XSteer 在冻结权重前提下用配对原任务与条件变体拆开「默认动作记忆」与「线索可引导性」，把指令、跨布局示范和试错历史纳入可对照评测。**

1. **严格区分任务集合与种子口径** — 论文全库 2,020 项、XSteer-Core 主实验 470 项与公开仓当前登记子集（如 Iterate 28 任务 / 140 实例）分母不同，常规 25 种子与前沿智能体 10 种子也不可混并。
2. **分开报告 Steer 与线索增益** — `Steer` 为达阈值原任务上的变体 SR ÷ 原任务 SR（无成对原任务的 Sequence 不计），线索增益为同变体加/不加线索的成功率差，二者含义不可互换。
3. **辨清测试时历史条件与权重更新** — Iterate 赛道冻结权重，比较同一重试初态是否提供前次记录；不同架构对历史条件的敏感度差异显著，部分端到端策略会出现负向干扰。
4. **注意仿真真值标记与真机覆盖边界** — 受控实验中的部分视觉标记来自仿真真值，真机十项任务仅对照语言指令与额外视觉线索，不可外推为全基准或三赛道齐全的真机结论。

## 局限与风险

公开仓库包含核心执行器、套件、适配器和部分训练配方，作者明确按阶段发布，不代表十个平台、全部任务和论文用权重已齐备。受控实验中的部分标记来自仿真真值；真实系统能否稳定产出同质量标记应另测。商用不能直接沿用代码许可证解释数据许可。

## 关联页面

- [具身智能体评测方法](../methods/embodied-agent-benchmarking.md)
- [模仿学习](../methods/imitation-learning.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md)：对照指令、示范与试错历史三轨可引导性评测在具身基准选型中的定位。
- [RoboInF：操作指令保真度](paper-roboinf.md) 更聚焦同场景换指令及过程约束；XSteer 另测示范与历史。

## 参考来源

- [作者论文 PDF（40 页）](https://xsteerbench.github.io/XSteer_Paper.pdf) · [项目页](https://xsteerbench.github.io/)
- [固定源码](https://github.com/CoCoMatrix/XSteer/tree/0726ea81d2d51fb87bc7b4f08854c9500d62a0ae) · [正式评测说明](https://github.com/CoCoMatrix/XSteer/blob/0726ea81d2d51fb87bc7b4f08854c9500d62a0ae/docs/evaluation.md) · [官方数据](https://huggingface.co/datasets/COCOMatrix/XSteer)

## 继续阅读

沿着[具身测评纵深：策略成功率与过程判据](../../roadmap/depth-embodied-eval.md)比较同目标不同指令、过程约束和失败后重试。
