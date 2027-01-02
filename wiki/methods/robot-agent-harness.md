---
type: method
tags: [agentic, robotics, planning]
status: complete
updated: 2027-01-02
summary: "以技能契约、执行状态和限额恢复连接任务规划与机器人控制；模型提议技能，调度器和控制层分别守住执行边界。"
sources:
  - ../../sources/papers/saycan_arxiv_2204_01691.md
  - ../../sources/repos/awesome-agentic-robots-survey-index.md
original:
  - ../../sources/papers/saycan_arxiv_2204_01691.md
related:
  - ../entities/paper-skim-context-management.md
  - ../entities/paper-instant-rua.md
  - ../entities/paper-live-rua.md
  - ../entities/paper-coding-wam.md
  - ../entities/paper-omnirua.md
  - ../entities/paper-obs2act.md
  - ../entities/paper-miniskydive.md
  - ../entities/roboscience-dodopod.md
  - ../entities/article-nadella-golden-age-for-the-living.md
  - ../entities/paper-bbm-brain-body-models.md
  - ../entities/paper-rua-r1.md
  - ../entities/cmu-11768-ai-agents.md
  - ../entities/cmu-11768-assignment-1-harness.md
  - ../entities/paper-explicit-intelligence.md
  - ../entities/article-elad-gil-ai-10x-2027.md
  - ../entities/paper-opensauce.md
  - ../concepts/llm-robotics-control-interfaces.md
  - ../concepts/behavior-tree-vla-orchestration.md
  - ./agentic-manipulation-policies.md
  - ./embodied-agent-benchmarking.md
---

# Robot Agent Harness · 机器人智能体执行框架

## 一句话定义

用可检查的技能接口、执行状态和限额恢复，把高层任务提议变成可观察、可拒绝、可停止的机器人技能调用。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| LLM | Large Language Model | 根据任务上下文提出候选技能，可由规则规划器替代 |
| API | Application Programming Interface | 定义技能参数、权限、反馈和取消的接口 |
| BT | Behavior Tree | 通过节点状态组织序列、回退和有限恢复的编排方式 |
| RL | Reinforcement Learning | 可训练技能或其价值函数的一种方法 |

## 为什么重要

“计划合理”“当前可执行”“机器人确实完成”是三个不同判断。若只依赖模型的自报成功，抓空或动作超时也可能触发下一步。执行框架把失败留在可定位的边界：规划选错技能、当前状态不满足前置条件、技能执行失败，或观测不能验证完成。

## 核心机制

| 层 | 输入与输出 | 边界 |
|---|---|---|
| 规划器 | 任务、状态摘要 → 候选技能及参数 | 提议，不直接发底层驱动指令 |
| 调度器 | 技能契约和最新观测 → 执行、拒绝或请求澄清 | 校验参数、时效、前置条件及资源占用 |
| 技能执行器 | 限定动作请求 → 反馈、完成/失败/取消 | 控制器负责实际运动及独立保护 |
| 结果判定与恢复 | 后置条件、错误码 → 继续、有限重试、重规划或停机 | 只在观测验证后推进；不无限重试 |

```mermaid
flowchart LR
  goal["任务目标和当前观测"] --> plan["规划器给出候选技能"]
  plan --> guard{"技能契约与前置条件"}
  guard -->|"通过"| execskill["技能执行与低层控制"]
  guard -->|"不满足"| recover["按错误分类恢复或终止"]
  execskill --> verify{"后置条件通过"}
  verify -->|"是"| next["进入下一子目标或完成"]
  verify -->|"否"| recover
  recover -->|"允许恢复且未超预算"| plan
  recover -->|"超限或不安全"| stop["停止并保留诊断证据"]
```

SayCan 是“技能提议与可行性结合”的论文实例：对同一技能同时计算语言相关性与状态下的技能价值，再执行得分合适的候选。作者分开报告计划正确率和实机执行成功率，在 101 条指令上报告 PaLM-SayCan 分别为 84% 与 74%；这不是下面这套通用恢复流程的性能。Nav2 的默认行为树是另一个例子：按错误类型尝试局部恢复，超出重试预算则把失败交回上层；它不需要 LLM。

## 主要技术路线

- **固定流程：** 已知且稳定的任务可直接用状态机或行为树约束转移和故障回退。
- **技能排序：** 对开放指令先由模型给候选，再用已声明的接口和可行性约束选择。
- **混合调度：** 用确定性执行器守住资源与恢复边界，只在确实需要重规划时回到模型。

## 源码运行时序图

**不适用**。README 的 Harness 分类按能力归档论文和外链。此处的 harness 指跨项目的系统架构，清单未实现统一的智能体调度器或机器人执行入口。

> 核对依据（2026-12-07，静态阅读）：[`chonghanqin/Awesome-Agentic-Robots@6a4038a3`](https://github.com/chonghanqin/Awesome-Agentic-Robots/tree/6a4038a38d19e9b5331b9d5e62a4360866db8c8c) 的 [`README.md`](https://github.com/chonghanqin/Awesome-Agentic-Robots/blob/6a4038a38d19e9b5331b9d5e62a4360866db8c8c/README.md)。

## 工程实践

- **为技能定义契约。** 例如“把杯子放到托盘”发送前检查杯子与托盘目标有效、坐标系与时间戳匹配、夹爪状态可用；完成条件是观测复核杯子在托盘上且已释放，而非动作请求返回成功。
- **区分恢复错误。** 目标检测过期可刷新一次；持续的坐标或驱动故障要停止并交给维护人员；对有物理副作用的动作，只有重验状态后才重试，避免因等待超时而重复下发。
- **记录并注入故障。** 用请求 ID 串联提议、参数、接收、结果和原因；在仿真或隔离测试中检验重复请求、取消、反馈丢失和重试耗尽是否按契约退出。部署前另行验证硬件急停与接触限制。

[Contact Harness](../entities/paper-contact-harness.md) 是接触任务案例：模型解释状态和提议动作，执行器本地做力反馈、时效校验与停止，避免模型等待阻断快环。

## 局限与风险

可行性分数不是安全证明，规划器或调度器也不能替代实时控制与独立保护。SayCan 官方公开的是桌面仿真示例，不能当成论文中的移动操作真机栈原样复现；Nav2 文档的恢复示例也不等同于任意机器人都可安全执行的策略。本页是跨例子的编排方法，不是独立发布的软件。

## 关联页面

- [Coding-WAM](../entities/paper-coding-wam.md)：先在物理孪生检验程序，再以视频条件交给闭环动作模型；区分规划核验、真实执行与公开评测边界。

- [OmniRUA](../entities/paper-omnirua.md)：单模型原生语音、跨层早退出与有界记忆；分开验收音频块就绪、停止指令、物理制动与重规划。

- [Obs2Act](../entities/paper-obs2act.md)：结构化证据与工具进化的实例。
- [Dodopod](../entities/roboscience-dodopod.md)：云端技能创作产品线索；尚未获得其实际技能契约与 HAL 文档。

- [Nadella：A Golden Age for the Living](../entities/article-nadella-golden-age-for-the-living.md)：能力增益不自动扩大权限，外部控制、可审查记录与实际效用是独立验收项。

- [BBM](../entities/paper-bbm-brain-body-models.md) — 时钟驱动静默/动作集合、异步在途调用与云边语义/控制分层；注意仅仿真原型及同主机计时。
- [RUA-R1](../entities/paper-rua-r1.md) — 跨多个仿真器与机器人本体开展异步在线 RL，依据任务前沿采样提升泛化，同时区分训练规模和硬件验证。

- [GBrain](../entities/gbrain.md)：慢速知识记忆层，可存带版本与证据的实验经验；不能替代物理状态核验或实时控制。

- [WEDex](../entities/paper-wedex.md) — 固定15工具、3决策段缓存及独立人审评分。
- [CMU 11-768 AI Agents 课程](../entities/cmu-11768-ai-agents.md)
- [CMU 11-768 作业 1：Harness](../entities/cmu-11768-assignment-1-harness.md)

- [Cognition on Graph（CoG）](../entities/paper-cognition-on-graph.md)：把开放域检索的 Notebook、候选池和历史分开；用于研究知识检索而非实时机器人控制。

- [Versal](../entities/paper-versal.md)：高频策略与异步Astra路由/监视/精细TCP回退协作；区分模型动作块吞吐与真实机器人控制。

- [ZDTaichu5.1-4B](../entities/zdtaichu-5-1-4b.md)：同一任务运行器可选 VLA/Direct EEF，并分开记录环境成功、超时、缺失与基础设施失败。

- [InterHarness](../entities/interharness.md)：让编码智能体组合技能以合成和检查仿真移动操作轨迹。

- [OpenSauce](../entities/paper-opensauce.md)：任务技能保存跨平台经验，环境 MCP 承担本机接口。

- [Unitree RobotSkills](../entities/unitree-robotskills.md) — 用技能规程与分步脚本衔接已有控制器，分拣以实拍证据验收，真机接入仍需标定。

- [MobileRUA](../entities/paper-mobilerua.md) — 把跨房间移动与双臂操作拆给目标级和运动级原语；明确区分原语运行频率与模型等待。
- [机器人使用智能体（RUA）](../concepts/robot-use-agent.md) — RUA 决定要做什么，Harness 规定请求怎么进入执行以及失败如何返回。

- [Phycoder](../entities/paper-phycoder.md)：用有界执行回执替代全历史，直接输出 6DoF 路点块；仿真 RL 的训练信号与真机定性演示分开评估。

- [从行动十年到交互十年](../entities/paper-robot-learning-decade-of-interaction.md)：区分单机执行闭环与人、机器人、代理之间可问、可教、可复用的知识接口。

- [Genie Master-Harness](../entities/paper-genie-master-harness.md)：以具身执行协议组织技能引导、物理反馈以及多机插单后的任务续接。

- [Robota-RSI](../entities/paper-robota-rsi.md)：冻结权重，区分共享框架改进、技能整合与目标任务后训练。

- [RALLY](../entities/paper-rally.md)：用挑战场景暴露程序策略的脆弱性，用关联任务扩展同一控制程序。

- [Luban 鲁班：任务图驱动的具身智能体框架](../entities/luban.md)：把具身任务拆成技能调用、结果验证和反馈重规划，并将过程写为可检查的结构化运行日志。

- [Lil’Log 阅读索引](../entities/lillog.md)：从作者的智能体与 Harness 原文回查执行框架、评估与训练的边界。

- [EviPilot](../entities/paper-evipilot.md)：用可执行工具与持久工作区复核视觉证据，区分静态问答后训练与闭环迁移评估。

- [MemRSI](../entities/paper-memrsi.md)：在离线续训中迭代记忆写入的奖励归因与更新规则，保留固定读出评估；证据来自对话记忆，不等于真机 Harness 会自行改写。

- [WB-RSI](../entities/paper-wb-rsi.md)：回合内执行受检技能与观测，跨部署轮次整合经实测验证的片段和失败防护。

- [WBC-Agent](../entities/paper-wbc-agent.md)：以独立判据与依赖回归验证所生成的全身技能程序，用冻结 ScaleBFM 执行实时关节目标。

- [EVA 自我改进综述](../entities/paper-eva-self-improving-embodied-agents.md)：将运行时恢复与跨轮保留的框架更新分开；严格递归需额外验证改进过程本身。

- [RoboHarness-RL](../entities/paper-roboharness-rl.md)：经 LiteHarness 调用感知、规划和控制工具；用仿真交互改进工具调用策略，而不是训练低层 VLA。

- [LLM 机器人控制接口](../concepts/llm-robotics-control-interfaces.md)
- [行为树与 VLA 编排](../concepts/behavior-tree-vla-orchestration.md)
- [智能体操作策略](./agentic-manipulation-policies.md)
- [X-Harness](../entities/paper-x-harness.md)：固定策略模型时对照感知、动作与重试设计，将搜索阶段和重跑证据分开。
- [具身智能体评测方法](./embodied-agent-benchmarking.md)
- [SayCan 论文实体](../entities/paper-saycan.md)

- [CaTS](../entities/paper-cats-tactile-supervisor.md)：单条 RGB-D 示范只用于编排与编译，以运行时的触觉接触模式触发本地有界修正和阶段转移。

- [XIAO Robot Lab（Spark）：旧安卓手机与 BLE 机器人底盘](../entities/xiao-robot-lab.md)：低成本手机 Agent 通过结构化 BLE 操作与真实回执确认执行。

- [MiniSkydive](../entities/paper-miniskydive.md)：桌面异步感知、动作后复核和可中断共享上下文，非机器人低层控制验证。

## 参考来源

- [SayCan 原论文及公开示例归档](../../sources/papers/saycan_arxiv_2204_01691.md)
- [Nav2 Jazzy 行为树官方说明](https://docs.nav2.org/jazzy/getting_started/nav2_behavior_trees/detailed_behavior_tree_walkthrough/detailed_behavior_tree_walkthrough/)
- [具身智能体项目索引（延伸检索）](../../sources/repos/awesome-agentic-robots-survey-index.md)

## 推荐继续阅读

- [Elad Gil 的 2027 AI 展望](../entities/article-elad-gil-ai-10x-2027.md)：以观点引出多代理治理，实际部署仍按权限、失败恢复与人类接管验收。

- [EmbodiedExploreGym](../entities/paper-embodied-explore-gym.md)：将主动探索、状态记忆与任务完成放在同一 UnrealZoo 回合中评测；仿真工具负责路径落地，而非由模型输出底层控制量。
- [EmbodiedBrain](../entities/paper-embodiedbrain-3d-visual-harness.md)：让冻结的视觉语言模型在统一三维空间内主动写记忆，并通过俯视图选择可执行的导航目标。
- [RoMA](../entities/paper-roma-vlm-policy.md)：编码智能体先批量构建带可验证成功判据的环境，再把视觉语言模型后训练成能按反馈输出操作原语的策略。

- [SayCan v2 原文](https://arxiv.org/html/2204.01691v2)

## 新增研究入口

### 2026-12-26：Skydive 跨本体界面与实时闭环

- [Skydive 产品与社区入口](../entities/openai-skydive.md)：连续桌面流不是关节控制策略。
- [Tutor Intelligence](../entities/tutor-intelligence-skydive.md) 与 [Tuesday Labs](../entities/tuesday-labs-skydive.md)：作者原帖文本与实机 demo 边界。
- [VBOT VPP Studio](../entities/vbot-vpp-studio.md) 与 [Skydive-Humanoid](../entities/skydive-humanoid.md)：复用本地控制和反馈接口。
- [SuperServo](../entities/paper-superservo.md)、[DexSkydive](../entities/paper-dexskydive.md)、[AeroDive](../entities/paper-aerodive.md)：精确 S0、接触高速反馈、仿真导航评测的不同问题。
- [SuperSONIC](../entities/paper-supersonic.md)：S2 选择既有技能，不替换 S1/S0。


- [从 VLM 潜特征定位的实时操作](../entities/paper-robolive-latent2target.md)：把 VLM 的低频推理、连续目标定位和机器人的高频控制分开运行。

- [RobotsHub：从 Skydive 到 Robot Harness](../entities/article-robotshub-skydive-robot-harness.md)：用三重时间尺度解释任务决策、执行与经验更新。
- [HexaFuture SkyRUA](../entities/skyrua-hexafuture.md) 与 [RoboParty skydive-RUA](../entities/skydive-rua-roboparty.md)：分别核对停表和持续步进仿真的证据边界。

## 近期研究与实现

- [AnyDive：可打断的跨设备语音代理](../entities/anydive.md)：把语音交互、模型会话与动作适配分开，让用户能在执行中改变指令。
- [PEAR-Go：用原子任务与短推理训练 Robot-Use Agent](../entities/paper-pear-go.md)：用比较容易验证成败的短子任务训练，再让同一代理串接完整操作，同时压缩跨子任务上下文。

### 2026-12-22：执行证据与恢复

- [Native-RUA](../entities/paper-native-rua.md)：按动作停止事件返回可检查的回执；使用动作前后观测更新锚点。
- [AuroRUA](../entities/paper-aurorua.md)：在快照中重启错误根因所在回合，把成功纠错回放转成训练数据。
- [Continual RUA](../entities/paper-continual-rua.md)：用异步事件与证据记忆把现场状态延续到下一任务。

- [Omni-Agent](../entities/paper-omni-agent.md)：先核验非原生模态文件的解码与测量，再在独立轨迹分歧时重测；适合离线日志诊断与证据审计，不承担实时物理控制。

- [SKIM](../entities/paper-skim-context-management.md)：独立选择视觉、文本及动作历史，保留失败证据和工具回执；分别验证配对成功率、token 与全回合延迟，不把模型缓存优化当成实时控制。
