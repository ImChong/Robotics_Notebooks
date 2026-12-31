---
type: method
tags:
  - manipulation
  - agentic
  - robotics
  - planning
  - code-as-policy
  - apple
status: complete
updated: 2026-12-31
original:
  - ../../sources/papers/apple_amp1_arxiv_2611_09892.md
related:
  - ../entities/dextutor.md
  - ../entities/paper-prodigi.md
  - ../entities/paper-snowball-robots-should-not-start-over.md
  - ../entities/paper-hiphys-rsi.md
  - ../entities/paper-apple-amp1.md
  - ../entities/paper-harness-vla.md
  - ../entities/paper-robo-harness.md
  - ../concepts/behavior-tree-vla-orchestration.md
  - ./vla.md
  - ../tasks/manipulation.md
sources:
  - ../../sources/papers/apple_amp1_arxiv_2611_09892.md
summary: "Agentic Manipulation Policies 方法：以通用模型进行场景感知、编程、执行和逐步验证，把低层机器人运动约束留给 harness/SDK；Apple AMP1 是代表实例，适合可分解的准静态操作，不宜取代实时反馈控制。"
---

# Agentic Manipulation Policies：可编程的智能体机器人操作策略

## 一句话定义

**智能体操作策略把大模型作为可复查、可修改的上层控制器，通过机器人 SDK 感知、编写并执行工具程序、再观测纠错，而不是让大模型直接替代低层伺服控制。** [Apple AMP1](../entities/paper-apple-amp1.md) 是这一方向的直接实验实例。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| AMP1 | Agentic Manipulation Policy 1 | Apple 的机器人操作 agent 系统 |
| SDK | Software Development Kit | 感知、几何、轨迹、夹爪的可编程接口 |
| VLA | Vision-Language-Action | 直接从视觉语言推断动作的代表方法 |
| RGB-D | Red, Green, Blue and Depth | 机器人融合视觉与深度输入 |
| IK | Inverse Kinematics | 末端轨迹向执行关节目标的求解 |
| API | Application Programming Interface | 大模型/控制服务的工具调用边界 |

## 为什么重要

机器人实际运行需要任务语义理解、三维几何判断、运动可执行性、安全约束和失败恢复。把所有能力塞到一个端到端动作网络中，可能很难调试；把每个操作硬编码，也难覆盖开放任务。agentic 路线让通用模型**决定怎样组合、何时观测、如何修正**，让机器人服务管理可执行的动作。关键研究变量因此从“单一模型是否强”扩展成“模型 × harness × 传感 × 时间预算”。

## 核心原理

| 层 | 需要解决的问题 | AMP1 的实现例子 |
|----|----------------|------------------|
| 任务语义层 | 当前应做什么、做完如何判断 | 模型理解自然语言、根据结果安排下一步 |
| 感知与场景层 | 物体在哪里、坐标系和状态是什么 | SDK 的 RGB-D、标定、点云与可修正场景表示 |
| 可执行计划层 | 动作如何表示和复用 | 持久 Python 程序、可重复调用的函数与文本注释 |
| 机器人安全/控制层 | 轨迹是否可执行、运动如何落地 | IK、末端时间轨迹、夹爪命令、下游机器人服务 |
| 反馈与记忆层 | 未完成/失败后如何修正 | 执行结果后再次观察；AMP1+ 持久笔记 |

### 流程总览

```mermaid
flowchart TD
    GOAL["任务目标与初始观测"] --> PLAN["通用模型规划并编写工具代码"]
    MEMORY["过往实践笔记（可选）"] -.-> PLAN
    PLAN --> EXEC["持久 Python 环境执行"]
    EXEC --> SDK["感知/几何/运动 SDK"]
    SDK --> CTRL["机器人运动与约束执行层"]
    CTRL --> ENV["真实/仿真环境"]
    ENV --> OBS["新观测、错误与完成证据"]
    OBS --> PLAN
```

**接口原则：** 大模型输出“代码级、任务级命令”，低层控制器落实关节目标/接触稳定性；观测闭环的时间尺度比电机伺服慢得多。

## 主要技术路线

以**上层任务决策和下层机器人执行的接口**为分类依据，可以区分以下三种已公开的架构：

1. **代码生成型 agent（[Apple AMP1](../entities/paper-apple-amp1.md)）**：模型直接在持久 Python 环境编写程序，调用感知、几何和轨迹 SDK；适合需要现场几何推理、重复观察和可执行代码审查的操作，但决策回路时延高。
2. **固定原语型 agent（[Harness VLA](../entities/paper-harness-vla.md)）**：上层模型选择已定义的解析原语及冻结 VLA 接触原语，利用记忆恢复和重绑定；不是允许模型无限制生成机器人控制 API。
3. **异构技能编排（[RoboHarness](../entities/paper-robo-harness.md)）**：根据任务和执行证据选择不同的 VLA / RL / TAMP 策略，再处理策略之间的状态交接。

三种路线均不同于直接以大模型输出高频力矩。工程选型时应明确 **谁产生动作、动作接口的权限、反馈频率和恢复边界**；与 [行为树 × VLA 编排](../concepts/behavior-tree-vla-orchestration.md) 对照，可进一步区分确定性流程控制与模型主导的动态工具调用。

4. **结构化程序递归改进（[HiPhys-RSI](../entities/paper-hiphys-rsi.md)）**：冻结编程 Agent，在固定训练实例上反复运行、诊断和修订可执行 Pipeline；跨任务复用后按 policy cards 路由 Pipeline 或 VLA。该方案在 BEHAVIOR 2026 隐藏测试取得 Q-score 0.683、完整任务成功率 48.2%，报告已公开但冠军源码尚未开源。

**共享运动骨干 + 技能适配器（[BodyHarness](../entities/paper-bodyharness.md)）**：VLM 用场景参数调用全身技能；与调度异构策略不同，各技能共享同一个 iGPC 骨干。精细操作可用训练时的可微世界模型预演并修订运动 token；模型内校验不等于真机安全保证。

## 与其他工作对比

| 范式 | 计划生成 | 低层动作 | 能力/时延取舍 |
|------|----------|----------|---------------|
| [AMP1](../entities/paper-apple-amp1.md) | LLM 写 Python 并反复验证 | SDK 运动轨迹/夹爪 | 高表达力、慢推理、易插桩 |
| [Harness VLA](../entities/paper-harness-vla.md) | LLM 调度固定原语 | 冻结 VLA 接触原语 + 解析动作 | 复用已有 VLA，技能接口固定 |
| [RoboHarness](../entities/paper-robo-harness.md) | Agent 路由异构技能 | VLA / RL / TAMP 等 | 多策略协作与交接成本 |
| [HiPhys-RSI](../entities/paper-hiphys-rsi.md) | 冻结 Agent 设计并迭代修订 Pipeline，推理时路由 | 自主程序 / 被选 VLA | 可复用程序级结构和失败恢复；冠军实现未公开 |
| [端到端 VLA](vla.md) | 网络内部生成动作 | 动作 chunk/位姿/关节目标 | 在线执行可快，依赖示范和训练分布 |

## 实验与证据

Apple 的 RoboLab-120 实验同时变更了模型与 harness，报告 AMP1 + Gemini 4 Argon **85.6%**、AMP1 + Opus 5.5 **82.8%**；这些结果验证的是“模型与接口系统”的整体性能。RoboDojo 的 **26.4%→84.1%** 跨越了零样本到有练习记忆的不同设置；不能写成“同设置下仅换模型涨 57.7 个百分点”。真机实验平均约 **211 秒**用于推理、约 **69 秒**用于机器人执行，揭示高成功率背后的时间成本。

## 结论与选型

1. **优先 agentic：** 复杂但相对慢速、可逐步观测和回滚、对象几何可估计的任务。
2. **优先实时学习策略：** 高频接触稳定、快速动态运动、连续操控和需要固定时延的闭环。
3. **混合路线：** 让 agent 选择目标、调用受保护的伺服/运动规划器，并将成功状态写回可审计记忆。
4. **公平评测：** 锁定基座模型、任务/seed、SDK 能力、传感配置、token/墙钟预算及成功判据后，再讨论 harness 的独立增益。

## 工程实践

- **输入契约：** 定义图像、标定、机器人状态、物体姿态和任务成功/停止条件；不可把相机坐标直接当世界坐标。
- **动作契约：** SDK 仅暴露允许的末端路径、抓取/开合及速度/工作空间等限制；代码执行在隔离环境，禁止模型直接绕过安全层。
- **执行循环：** 观察 → 生成小段动作代码 → 动作可行性检查 → 执行 → 独立成功验证 → 必要时修正。
- **日志与回放：** 记录模型版本、提示词、代码、轨迹、图像、episode 结果、总时延、异常和重试次数。
- **可复现入口：** AMP1 的 `amp eval robolab`、`amp eval capgym`、`amp eval robodojo` 与 `amp practice` 见官方仓和 [项目实体](../entities/paper-apple-amp1.md) 的源码时序图。

## 局限与风险

- **控制周期：** 大模型每轮需要秒级甚至分钟级推理，不能替代 100 Hz 以上的底层位置/速度/力矩控制。
- **信息误差：** 遮挡、标定偏差、视觉/碰撞模型误差会使程序化轨迹同样失败。
- **编程错误与安全：** 生成代码必须在沙箱运行，并由运动层二次限幅、可达性与碰撞约束把关。
- **评价混杂：** 比较不同公司模型的 AGI “强弱”时，若模型、工具、视觉输入、成本预算均不同，不可将系统成绩归因为单一权重。
- **任务覆盖：** 静态桌面操作的高成功率不能外推出复杂动态操作、非刚体接触或开放世界安全部署。

## 关联页面

- [ReTrace：跨阶段失败归因](../entities/paper-retrace-failure-attribution.md)：以限量待测缓冲保留有效修正方向并调节幅度，将真机跨阶段失败沉淀为可复用技能（无官方源码）。

- [RUA-Forget](../entities/paper-rua-forget.md)：动作中监控失抓状态并选择性清除过时记忆。

- [DexTutor](../entities/dextutor.md)：先冻结成功判据，Agent教师生成多布局示范，经VLA微调和PPO训练视觉学生；区别任务覆盖与真机成功率。

- [ProDigi](../entities/paper-prodigi.md) — 任务前编写并测试灵巧操作工具，任务中闭环规划多关节动作；注意推理停顿及占位仓库。

- [StreamRUA：全双工流式机器人使用智能体](../entities/paper-streamrua.md)：机械执行速度慢于语言输出时，真正的瓶颈不只在第一条动作，更在队列会变旧。
- [Act2See：主动探测与结构化关节记忆](../entities/paper-act2see.md)：门轴方向不能始终靠看出来，真实试探的结果需要在后续步骤中可复用。
- [GigaBrain-R0：精细操作的在线强化学习](../entities/paper-gigabrain-r0.md)：用训练期样本效率、最终策略和监督器负担三个口径评估在线学习。


- [AGenCode](../entities/paper-agencode.md)：开发时由智能体写策略并迭代，执行时用冻结的闭环程序。

- [ActiveMoMa](../entities/paper-activemoma.md)：从失败快照核验候选并蒸馏重试、重规划与技能参数。
- [Experience-time Scaling](../entities/experience-time-scaling-post-weight-robotics.md)：冻结基础模型，跨回合改进技能代码；分阶段练习后仍用整任务修补交接。

- [CollaParte：协作搭档节奏偏移评测](../entities/paper-collaparte.md)：把双臂示范中的一侧固定成独立搭档，测另一侧策略究竟是在等搭档，还是照训练节拍动作。
- [Echo-RoboWorld：动作条件视频数据平台](../entities/paper-echo-roboworld.md)：把视频预测、双臂末端命令与数据出处成组保存，供机器人预训练与任务微调。
- [PLAMI：冻结 VLA 的长程操作规划与干预](../entities/paper-plami.md)：让冻结的 VLA 负责常规执行，只在失败或卡住时调用推理智能体来重试或直接修正。
- [VTA：用视觉想象指导闭环操作](../entities/paper-visual-thought-action-model.md)：让视频专家规划较长的视觉事件，再把视觉计划压成高频控制可复用的动作记忆。
- [Thinker-RSI：可根据执行经验改进的人形机器人系统](../entities/paper-thinker-rsi.md)：分开积累可复用的任务编排经验和可用于更新底层策略的执行反馈。

- [REVEAL](../entities/paper-reveal-inhand.md)：灵巧手边稳定持物，边主动翻转物体，露出被遮挡的目标标记。


- [GigaEvo-Robotics](../entities/paper-gigaevo-robotics.md)：比较同配置下的父代与子代执行，再把验证后的技能写回库。

- [基础模型的物理对齐](../entities/article-yytime-physical-alignment.md)：通过改变物理条件，比较直接动作和生成程序能否满足同一任务约束；这是研究提议。

- [Fast-RUA](../entities/paper-fast-rua.md)：用短推理和测量工具缩短机器人智能体的决策时间。

- [AgentHOI：为冻结的全身控制器扩展交互技能](../entities/paper-agenthoi.md)：在冻结的全身行为基础模型上，用仿真验证并保存新的接触交互程序，无需为每项新技能重训控制器。

- [SnowBall](../entities/paper-snowball-robots-should-not-start-over.md)：将成功和失败都整理成带适用条件的经验，供后续机器人任务复用。

- [Neso](../entities/paper-neso.md)：通过仿真强化学习让语言模型直接控制末端，区分仿真成绩和有限的跨本体真机验证。

- [STRING](../entities/paper-string-schema-thinking-robot-agent.md)：从多物理接触日志归纳带失败证据的图式，仿真排练后用真机三维观测重绑角色并逐阶段验证。

- [Innata-0](../entities/paper-innata-0.md)：将世界动作模型与任务记忆、核验及恢复结合。

- [Poke & Wiggle 代码技能对比](../entities/paw-agentic-robotics-fable.md)：同布局比较写技能与端到端策略的成功、恢复和耗时。
- [SOLVE](../entities/paper-solve-sparse-keyposes.md)：用稀疏有序关键位姿连接视觉语言推理、技能选择与控制。

- [Boundary-Aware Policy Learning](../entities/paper-bapl-boundary-aware-policy-learning.md) — 训练接触段策略并显式规定交接条件，再用成功轨迹把可接管时点前移。

- [PyRUA-Dex](../entities/paper-pyrua-dex.md) — 把编码 Agent 的任务探索转为可独立执行的双手程序策略；当前 dex 分支仅提供介绍与示意图。
- [SEEK](../entities/paper-seek.md) — 固定多模态模型，持久积累执行动作及其效果以改进程序策略。
- [RoboEvo²](../entities/paper-roboevo2-2611-34675.md) — 一起演化上层训练与执行 harness 和下层策略，作为只改提示或仅写入记忆的对照。

- [ACAP：异步编程智能体团队](../entities/paper-acap.md) — 在同一机器人的多个控制组上调度并行技能，任务依赖与控制权回收同样重要。
- [HiPhys-RSI：BEHAVIOR 2026 冠军方案](../entities/paper-hiphys-rsi.md)
- [Apple AMP1 论文与实现](../entities/paper-apple-amp1.md)
- [VLA 方法](vla.md)
- [Harness VLA 记忆编排](../entities/paper-harness-vla.md)
- [RoboHarness 异构策略路由](../entities/paper-robo-harness.md)
- [机器人操作任务](../tasks/manipulation.md)
- [行为树 × VLA 编排（概念）](../concepts/behavior-tree-vla-orchestration.md)

- [Cog-WM LHMM](../entities/paper-ebkernel-cog-wm-lhmm.md)：显式记忆边界、增强观测归档与真实可部署接口的仿真榜单区别。
- [EBKernel Cog-WM 路线](../entities/ebkernel-cog-wm.md)：导航、操作训练时预测以及长程 Agent 的实测边界。

## 参考来源

- [Apple 原始论文精读与实验记录](../../sources/papers/apple_amp1_arxiv_2611_09892.md)
- [Apple 官方源代码入口](../../sources/repos/apple-ml-amp.md)
- [Apple 项目页资源](../../sources/sites/apple-aiml-research-ml-amp.md)

## 推荐继续阅读

- [On Agentic Manipulation Policies (arXiv HTML)](https://arxiv.org/html/2611.09892)
- [AMP 官方复现文档](https://github.com/apple-aiml-research/ml-amp/blob/main/docs/reproducing-the-paper.md)
