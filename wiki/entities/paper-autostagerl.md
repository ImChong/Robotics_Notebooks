---
type: entity
project_id: autostagerl
arxiv: "2612.06980"
code: https://github.com/papers0314/AutoStageRL
tags: [paper, loco-manipulation, reward-design, reinforcement-learning, cuhk]
status: complete
updated: 2026-12-10
summary: "用单段人类视频生成移动操作阶段及奖励，在各本体的冻结低层上分别训练 PPO；奖励形状检查和技能连续性约束用于避免站着得分和后续阶段丢失抓持。"
original:
  - ../../sources/papers/autostagerl_arxiv_2612_06980.md
sources:
  - ../../sources/papers/autostagerl_arxiv_2612_06980.md
  - ../../sources/repos/papers0314-autostagerl.md
related:
  - ../tasks/loco-manipulation.md
  - ../methods/ppo.md
  - ./paper-eureka-llm-reward-design.md
---

# AutoStageRL：从人类视频到跨本体的长程移动操作｜From Human Video to Long-Horizon Loco-Manipulation Across Embodiments

## 一句话定义

把一段人类演示转换成针对机器人可观测量的阶段计划和奖励，用阶段递进的 PPO 在仿真中训练任务层策略；同一视频与流程可复用，各本体仍单独训练。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision–Language Model | 从视频帧和机器人描述生成阶段、奖励及调权建议 |
| RL | Reinforcement Learning | 通过仿真交互优化任务层策略 |
| PPO | Proximal Policy Optimization | 阶段内短训筛选及正式训练算法 |
| WBC | Whole-Body Control | 执行任务层命令的低层控制接口 |
| IK | Inverse Kinematics | G1、CURI 低层末端控制的一部分 |

## 为什么重要

| 项 | 内容 |
|---|---|
| 机构 | 香港中文大学机械与自动化工程学系 |
| 作者 | Andrew Ting Yan Li、Zhelin Yang、Quentin Rouxel、Fei Chen |
| 版本 | 2026-12-04，arXiv v1 预印本 |
| 验证 | B1Z1 四足加臂、Unitree G1 人形、CURI 轮式加臂；均为 Isaac Gym 仿真 |

长任务失败不一定是走不到，而可能是后续奖励不再约束已经练好的抓持。与人体动作重定向不同，这篇工作让视频表达「先做什么、再做什么」，将如何发出末端、夹爪和底盘命令交给各机型的策略与预训练低层。对照 [Eureka](./paper-eureka-llm-reward-design.md)，这里额外考虑阶段之间如何交接，而不只是挑一份全任务奖励。

## 核心原理

1. **计划生成（§III-A/B）：** 均匀抽取 10 帧，与任务观测、可用指标、动作接口和实测可达范围一起交给 Gemini 3.1 Pro。阶段包含可读变量、推进阈值及需连续满足的读数；越界阈值裁到物理范围，结构错误反馈给模型。
2. **先筛形状，再测可学性（§III-C）：** 用合成起点、少量进展和目标状态拒绝奖励静止、起步无信号、悬停优于抓牢等候选。通过后再做短预算 [PPO](../methods/ppo.md)，按阶段指标排名；指标毫无进展时，退回看进展变量的变化。
3. **传递抓持而非只传参数（§III-D）：** 当抓持等接触指标决定阶段推进时，要求下一阶段仍能读取相应状态及夹爪命令。先前奖励以写入时的原始权重累加；根据仿真回放与统计调整的权重只作用于当前阶段。非最终阶段可在达到持续条件后提前结束，最终阶段按预算和进展决定延长。
4. **任务层与底层分开（§IV-A）：** 共享的是末端位姿增量、夹爪和底盘速度的命令布局。B1Z1 使用 VBC，G1 使用 HOMIE 与 IK，CURI 使用速度伺服与 IK；不同本体的可达范围、碰撞与任务状态配置并不通用。

```mermaid
flowchart LR
  V["单段人类视频"] --> P["VLM 拆阶段与定义推进条件"]
  M["本体描述和任务观测"] --> P
  P --> R["逐阶段生成奖励候选"]
  R --> G{"合成状态下奖励有信号吗"}
  G -->|否：诊断反馈| R
  G -->|是| S["短程 PPO 筛选"]
  S --> T["训练胜出奖励并按回放调权"]
  T --> F["冻结已完成奖励的写入权重"]
  F -->|下一阶段继承接触状态| R
  T --> E["任务策略给冻结低层发命令"]
```

## 源码运行时序图

依据[官方快照 5d28438](https://github.com/papers0314/AutoStageRL/tree/5d28438aef2d74852a1e695a88a9098ae252361f)，主线对应 README 的视频、奖励检查、分阶段和回放调参均开启的路径。

```mermaid
sequenceDiagram
  autonumber
  participant E as eureka.py
  participant V as Gemini via Replicate
  participant G as auto_stages.py 和 validation.py
  participant S as train_sample.py
  participant M as micro_iter.py
  participant T as train_full.py 与 Isaac Gym
  E->>V: 传视频帧和本体任务上下文生成计划
  E->>G: 检查计划及阶段继承变量
  loop 可推进的各训练阶段
    E->>G: generate_with_gates_and_retry
    G->>V: 采样奖励并反馈未通过的形状诊断
    G-->>E: 返回通过检查的候选
    E->>S: 子进程短训候选并读取阶段统计
    E->>M: chain_with_refinement 训练胜出候选
    M->>T: 续训 PPO 并保存 checkpoint 与日志
    M->>M: 调用 train_video.py 采集回放帧
    M->>V: 在可调节点提交回放和行为统计
    V-->>M: 返回当前阶段权重建议
    M-->>E: 训练结果
    E->>E: 保存胜出奖励与初始权重并检查推进条件
  end
```

`train_full.py` 调 `task-level/train_multistate.py:get_trainer`，评测则另起 `task-level/record_showcase.py`，从 checkpoint 生成动作并推进仿真。累积奖励以 `EUREKA_REWARD_PATHS` / `EUREKA_PARAMS_PATHS` 传入环境；冻结初始权重依赖候选参数快照，缺失时源码会告警并走回退，而非无条件保证。

## 评测与对比

| 本体 | 抓取举升 | 拉开抽屉 | 搬运放置 |
|---|---:|---:|---:|
| B1Z1 | 84.7% | 96.5% | 70.8% |
| G1 | 79.9% | 98.6% | 77.8% |
| CURI | 97.9% | 90.3% | 68.1% |

表 IV 为各组合三次完整流程的均值；每次用三个评测种子，每种子 16 个并行环境，计首次重置前的 15 秒回合。搬运放置是三种本体上最难的一项。基线主要在 B1Z1 抓取举升的同环境、同评测口径下比较；表 V 的 Eureka 变体与 VBC 手写奖励对照整体完成率均为零。这不是对 Eureka 或 VBC 在原论文设定下的全面排名。

- **奖励检查：** 21 次运行中，100 份初次生成的奖励仅 5 份直接通过；无检查的消融到达桌边却未完成抓取。通过形状检查也不能代替短训，四个通过检查的抓持奖励仍有三个未学会抓。
- **技能连续性：** 从同一抓持 checkpoint 只训练举升，保留约束时 86/96 回合成功，不保留是 67/96；这不是从头训练整条任务的比较。
- **扰动：** 单个参考策略把方块缩到 0.8 倍后，两种足式本体的举升成功率均为 52.1%。这一组与各本体在标准场景的同一参考策略比较，不能直接减表 IV 的三轮均值。

## 工程实践

- 若先看复现，优先从 [B1Z1 抓取举升发布说明](https://github.com/papers0314/AutoStageRL/blob/5d28438aef2d74852a1e695a88a9098ae252361f/release/b1z1_lift/README.md) 的固定产物入手。在汇报首轮结果、三轮均值、形状回归检查时分开记账。
- **公式和实跑有边界：** §III 描述同一任务网络分阶段续训；[G1 搬运发布说明](https://github.com/papers0314/AutoStageRL/blob/5d28438aef2d74852a1e695a88a9098ae252361f/release/g1_carry/README.md) 的评测在目标站姿前调用冻结的 carry checkpoint，到位后由 place checkpoint 控制；仿真也包含自动搬运到目标桌等预设行为。不能把这条回放描述成一份权重完全自主包办搬运。
- 源码公开，含演示、奖励、计划、参数和 checkpoint；快照根目录未见 LICENSE。主流程依赖 Isaac Gym 与 Replicate 模型访问，未执行 GPU 训练、回放或真机。

## 局限与风险

训练与测试使用仿真对象状态，并保留近物停步、自动搬运等提供行为；不能把条件内扰动测试解释成无特权视觉或真机泛化。新工具交互可能要求编写新的形状检查，换本体仍需接控制接口，双臂需扩展动作布局。论文把传感器观测蒸馏、接触随机化和真机部署列为后续工作。

## 结论

真正跨本体复用的是「视频任务意图 → 奖励与训练流程」，不是一份通用控制权重。

- 优先检查站立得分、起步进展、抓持延续，再投入长程训练预算。
- 验收阶段成功时同时看前序技能是否还在，尤其区分到位、抓牢和抬起。
- 若对比端到端策略，明确列出环境脚本、低层技能和 checkpoint 切换；仿真成功率不作为真机承诺。

## 关联页面

- [移动操作任务](../tasks/loco-manipulation.md)
- [PPO](../methods/ppo.md)
- [Eureka 奖励设计](./paper-eureka-llm-reward-design.md)
- [移动操作纵深 Stage 3](../../roadmap/depth-loco-manipulation.md#stage-3-全身技能学习跟踪--残差与视觉分层)

## 参考来源

- [论文原文核对归档](../../sources/papers/autostagerl_arxiv_2612_06980.md)
- [公开代码与复现实验入口](../../sources/repos/papers0314-autostagerl.md)

## 推荐继续阅读

- [原文 §III：阶段推进、参数冻结和技能连续性](https://arxiv.org/html/2612.06980v1#S3)
