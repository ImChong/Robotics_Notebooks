# 智能体机器人（Agentic Robotics）

**首屏导读**：

- **为谁**：想让机器人用「基础模型 + 具身执行框架（Harness）」自主规划、编写或调用技能、核验物理结果并从失败中恢复的人。
- **路径**　Stage 0–1 明确边界与技能契约，Stage 2 按任务选一支，Stage 3 核验物理效果与安全恢复。固定技能直达 Stage 5 公平评测与部署。需要后训练或闭环进化时加读 Stage 4。
- **纵深路线**　已有技能和物理核验条件即可从接口契约开始。训练技能或接入基础模型时，再选读[运动控制主路线](motion-control.md)的 L5 或 L8–L12。起点里程碑为 **2022 年 [SayCan](../wiki/entities/paper-saycan.md) 与 [Code as Policies](../wiki/entities/paper-pai-2209-07753-codeaspolicies.md)**。与 [VLA 纵深](depth-vla.md)、[WAM 纵深](depth-wam.md)、[RSI 纵深](depth-rsi.md)构成「单策略动作 / 前向预测 / 元改进 / 系统级编排闭环」的协同路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　用可调用的抓取和放置技能，按[执行框架](../wiki/methods/robot-agent-harness.md)写出前置条件与可观测结果，区分接口返回、物体移动和最终交付。
- **任务选读**　固定技能先核对 Stage 1 的工具契约，走 Stage 2B 或 2C，接 Stage 3 和[取放验收](#lab-d29)（T3）。在仿真里注入抓空、遮挡和过期命令，出现越权重试即判保护失败。无需先做 Stage 4 后训练。
- **研究复现**　从 [SayCan](../wiki/entities/paper-saycan.md) 的技能选择走到[逐技能反馈](../wiki/entities/paper-agentic-robotics-controlled-study.md)。固定规划模型、布局和时间预算，增加物理反馈能否减少重复动作？
- **带回主线**　给 [M11](motion-control.md#module-m11) 提交调用、核验、重规划与退出记录，附失败前后物体状态。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>边界与全景<br/><em>S2/S1/S0 · 四域地图 · FA/VA/GR · L1–L4</em>"]
  S1["<b>Stage 1</b><br/>Harness 与接口契约<br/><em>SayCan/CaP · 工具契约 · BT vs Agent · 中间层</em>"]
  S2A["<b>Stage 2A</b><br/>在线编程型<br/><em>AMP1 · CaP-X · AOR · RHO</em>"]
  S2B["<b>Stage 2B</b><br/>技能与 VLA 编排<br/><em>Harness VLA · RoboHarness · VoLo</em>"]
  S2C["<b>Stage 2C</b><br/>离线编译计算图<br/><em>GaP · ASPIRE · HiPhys-RSI</em>"]
  S3["<b>Stage 3</b><br/>核验、记忆与安全恢复<br/><em>四层 Verifier · 失败归因 · 记忆 · 安全门控</em>"]
  S4["<b>Stage 4</b><br/>后训练与闭环进化<br/><em>PEAR/HARBOR · Agent 造环境 · ENPIRE 自改进</em>"]
  S5["<b>Stage 5</b><br/>评测、部署与 L3–L4<br/><em>模型×Harness 归因 · 实时边缘 · 多机前沿</em>"]

  S0 --> S1
  S1 --> S2A --> S3
  S1 --> S2B --> S3
  S1 --> S2C --> S3
  S3 -->|固定技能| S5
  S3 -.->|需要更新策略| S4 --> S5

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2A,S2B,S2C,S3,S4,S5 stage
```

## 这条路径怎么用

- **目标读者**：已经熟悉强化学习/模仿学习策略或 VLA 基本概念，不再只问“单个神经网络怎么出动作”，而是要解决 **长时程编排、跨策略交接、物理结果核验、失败恢复与系统级可审计部署** 的研发与工程人员。
- **与其他纵深的明确边界**（避免把所有物理 AI 问题混进同一条路线）：
  - **vs [VLA 纵深](depth-vla.md)**：VLA 聚焦**单个 visuomotor 策略**如何从视觉与语言端到端输出连续动作块（在本路线里它通常是 S1 的一个候选技能）；本路线聚焦 **Embodied S2 + Harness** 如何调度、监控、纠偏或编程组合这些技能。
  - **vs [WAM 纵深](depth-wam.md)**：WAM 专攻「未来世界状态与动作的联合前向预测」；本路线关注系统级任务闭环、工具契约与执行验证（WAM 可在 Stage 3–4 作为反事实合成或规划组件接入）。
  - **vs [RSI 纵深](depth-rsi.md)**：RSI 探讨「改进机制本身如何递归变强」的一般谱系；本路线仅在 Stage 4 衔接真机策略与 Harness 的有界自改进工程闭环，不重复展开理论分级细节。
  - **vs [具身测评纵深](depth-embodied-eval.md)** 与 **[Real2Sim 纵深](depth-real2sim.md)**：通用基准建设与三维重建底层留在原路线；本路线在 Stage 4–5 专注「模型 vs Harness 独立归因」「Paused-world vs Live-world 实时差」及「Agent 驱动场景与任务生成」。
  - **vs [安全控制纵深](depth-safe-control.md)** 与 **[双/多机器人协作纵深](depth-multi-robot-collaboration.md)**：CLF/CBF 与闭链动力学控制理论留在原路线，本路线处理「语义护栏、任务安全契约与多编码智能体协作调度」。
- **按已有能力分流**　已能调用固定技能时，从 Stage 1 核对契约，走 2B 或 2C，完成 Stage 3 的物理核验与恢复后[直接评测](#lab-d29)。需要在线编程时选 2A。只有要更新策略或训练执行框架时才进 Stage 4。

---

## Stage 0 边界、全景与范式定位

**先把 Embodied S2（基础模型 + 具身 Harness）、S2/S1/S0 分层、四域十七类与 FA/VA/GR 任务谱钉死，再读具体系统论文，否则所有“接了 LLM 的机器人项目”都会被混为一谈。**

### 前置知识
- 熟练使用 Python，对 ROS 2 或机器人仿真/控制循环有基础认识
- 了解 LLM、VLM 与 VLA 的基本区别（可先速览 [VLA 纵深](depth-vla.md) Stage 0）
- 看过软件 Agent 的工具调用与循环概念（参考 [LLM OS](../wiki/concepts/llm-os-karpathy.md)）

### 核心问题
- 为什么把通用“数字 Agent”（聊天/写代码）直接搬到物理机器人会失效？**物理世界不会暂停、观测会过期、工具返回 ≠ 物理成功、动作与磨损不可逆**意味着什么？
- **Embodied S2 = 基础模型 + 具身 Harness** 中，S2 / S1 / S0 的时间尺度、权限与职责怎么划分？它与传统“大脑 / 小脑 / 脊髓”三层控制架构是什么关系？
- **Towards Agentic Robots** 的 Model / Data / Environment / Harness 四域十七类如何用来定位任意一篇新工作？
- 固定自动化（FA）、**变体自动化（VA）** 与通才机器人（GR）各自适合什么方法？为什么不能用不同接口、不同预算下的系统成功率直接横向排名？

### 推荐做什么
- 对照 [Envisioning Agentic Robotics](../wiki/entities/paper-envisioning-agentic-robotics.md) 与 [Towards Agentic Robots](../wiki/entities/paper-towards-agentic-robots-survey.md)，画一张自己团队现有系统的 **S2 / S1 / S0 × 四域** 缺口诊断表。
- 用 [六条研究路线对照](../wiki/comparisons/agentic-robotics-six-paths-2026.md) 梳理清楚「系统编排 / 机器人使用后训练 / 超大 VLA / 全身跟踪 / 触觉 / Real2Sim」六类工作的接口边界。

### 推荐读什么
- [机器人使用智能体（RUA）](../wiki/concepts/robot-use-agent.md) — 从 JustRUA、X-Harness 与后训练论文区分决策主体、执行框架和动作模型。
- [Envisioning Agentic Robotics：展望智能体机器人](../wiki/entities/paper-envisioning-agentic-robotics.md) — 确立 Embodied S2（FM + 具身 harness）、S2/S1/S0 分层、四层完成核验、9 维评测与 L1–L4 职责阶梯（核心立场与路线框架）。
- [Towards Agentic Robots：模型、数据、环境与编排综述](../wiki/entities/paper-towards-agentic-robots-survey.md) — 按 Model / Data / Environment / Harness 四域十七个非互斥类别绘制全领域功能地图。
- [Awesome Agentic Robots 330 条独立节点导航](../wiki/overview/awesome-agentic-robots-node-index.md) — 固定快照 330 项工作的规范入口索引，按四域十七类检索并跟踪开源与核读进度。
- [Agentic Robotics 六条研究路线对照（2026）](../wiki/comparisons/agentic-robotics-six-paths-2026.md) — 横向定位决策层、PEAR 后训练、ScaleVLA、SuperMimic、LingBot-Touch 与 RoboSimStudio 的系统边界，避免跨口径比数字。
- [变体自动化（Variational Automation, VA）](../wiki/concepts/variational-automation.md) — 界定介于固定自动化（FA）与开放通才（GR）之间的商业/工业靶心任务类与形式化口径。
- [具身机器人三层控制架构（大脑 / 小脑 / 脊髓）](../wiki/concepts/embodied-three-layer-control-architecture.md) — 对照传统分层控制带宽与故障降级机制，防止高层推理阻塞伺服环。
- [具身智能分级 LoEI：迈向自进化机器人](../wiki/entities/paper-levels-of-embodied-intelligence.md) — 以 L0–L5 区分任务覆盖广度与学习机制自主性，校准当前系统的真实自进化证据。
- [LLM OS（Karpathy）](../wiki/concepts/llm-os-karpathy.md) — 理解大模型作为协调上下文、工具与持久存储的核心过程隐喻（及其向物理世界迁移的限制）。
- [具身大模型分类学选型闭环](../wiki/queries/embodied-fm-taxonomy-loop.md) 与 [五大具身模型分类：VLM、VLN、VLA、VLX 与世界模型](../wiki/comparisons/vlm-vln-vla-vlx-world-model-taxonomy.md) — 建立被 Harness 调度的下游底层模型家族地图。
- [Agentic Robot 这一年（2026 工程复盘）](../wiki/entities/article-yusen-agentic-robot-evolution.md) — 工程视角复盘慢推理、常规决策、技能执行与故障恢复的职责切分（非新算法/基准发布）。

### 学完输出什么
- 一份团队/目标任务的「S2–S1–S0 分层与四域缺口表」，明确当前卡点到底在模型能力、技能词表、场景约束还是 Harness 调度。
- 能对任何新发布的 Agentic Robotics 论文一眼判定它位于 FA/VA/GR 哪一象限、改的是模型还是 Harness。

---

## Stage 1 Harness 底座与技能接口契约

**模型提议技能、Harness 守住契约与恢复上限、控制层守住物理实时边界——没有清晰接口契约的 Agentic 系统只是在用随机字符串赌真机安全。**

### 前置知识
- Stage 0 内容
- 熟悉 Python 函数/异常设计，了解 ROS 2 Topic / Service / Action 或基础 JSON Schema 工具调用

### 核心问题
- 从 **SayCan（概率筛选固定技能）** 到 **Code as Policies（编译动态 Python 程序）**，两条 2022 年源头范式各自解决了什么、又各自留下了什么盲区？
- 为什么“同一模型的物理能力主要由接入机器人的抽象层级决定”？直接输出关节力矩 vs 位姿目标 vs 技能原语在成功率与可解释性上差在哪里？
- 一份合格的机器人工具契约必须包含哪些字段（坐标系、单位、时间戳有效期、前置条件、后置物理判据、**取消后确认停机语义**与重试上限）？
- 什么时候该用**行为树（BT）/ 状态机**做确定性编排，什么时候才让 LLM/Agent 参与动态路由？MCP、Agent Skill 封装与本地 CLI/SDK 在机器人栈里各自怎么选？

### 推荐做什么
- 阅读 [Robot Agent Harness](../wiki/methods/robot-agent-harness.md)，为你常用的两个机器人技能（如 `pick_object`、`move_to_pose`）手写一份含前置检查、超时取消与物理后置验证的接口契约。
- 对比同一模型经由「行为树节点 / MCP 工具契约 / Python SDK」暴露同一组抓取与导航原语时的延迟与可审计性差异。

### 推荐读什么
- [Robot Agent Harness · 机器人智能体执行框架](../wiki/methods/robot-agent-harness.md) — 用技能契约、前置校验、执行状态与限额恢复连接高层提议和底层控制的核心方法页。
- [Genie Master-Harness：具身执行协议](../wiki/entities/paper-genie-master-harness.md) — 把策略引导、物理反馈和可续接的工作进度放进同一接口，结合真机插单与仿真回归案例阅读。
- [SayCan（Do As I Can）](../wiki/entities/paper-saycan.md) — **2022 起点之一**：LLM 语义评分（Say）× RL 价值 affordance（Can），奠定可行性门控技能编排范式。
- [Code as Policies（语言模型程序控制策略）](../wiki/entities/paper-pai-2209-07753-codeaspolicies.md) — **2022 起点之二**：Hints + Examples 将指令编译为调用感知/控制 API 与 NumPy/Shapely 的 Python LMP，含 AST 递归生成与沙箱隔离。
- [LLM 机器人控制接口](../wiki/concepts/llm-robotics-control-interfaces.md) — 系统阐明抽象访问层级（力矩 / 轨迹 / 技能）如何决定大模型实际表现与评测归因。
- [行为树 × VLA 编排](../wiki/concepts/behavior-tree-vla-orchestration.md) — 基于 Cyclo Intelligence 实码核对确定性行为树生命周期状态机与 VLA 策略容器启停、防陈旧机制。
- [智能体规划反馈循环 vs 确定性工作流 vs 机器人执行框架](../wiki/comparisons/agent-planning-feedback-vs-deterministic-workflow.md) — 划清静态工作流、受限 FSM 重规划与独立机器人执行框架的选型边界。
- [Agent Skill 封装 vs MCP 工具契约 vs CLI/SDK 调用接口](../wiki/comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md) — 对比三类主流扩展接口在上下文开销、跨客户端契约与同机执行中的取舍。
- [Agent Tool-use Interface · 智能体工具调用接口](../wiki/methods/agent-tool-use-interface.md) — 外部工具调用契约与结果回传的通用抽象基础。
- [ROSClaw：基于 OpenClaw 与 ROS 2 的智能体控制框架](../wiki/entities/paper-agentic-2603-26997.md) — 面向 ROS 2 的形式化四元组契约、动态能力发现、观测归一化、执行前安全包络与审计日志。
- [RoboClaw：数据采集、策略训练与调度一体框架](../wiki/entities/paper-agentic-2603-11558.md) — 用纠缠动作对（EAP）打通自重置采集、π0.5 VLA 训练与长程闭环调度。
- [ManipToolHub：用跨层工具协议扩展具身能力](../wiki/entities/paper-agentic-2605-26637.md) — 提出 ETP 工具协议、112 项跨层工具库与 EmbodiedToolBench，量化工具外置化对感知/认知与精细操作的不同收益。
- [Situated Embodied HRI Tool-Calling 系统配方](../wiki/entities/paper-agentic-2602-04157.md) — 实时多模态对话流结合主动注视/感知工具与 $SE(3)$ 几何绑定层，处理情境人机交互。

### 学完输出什么
- 一套可运行（或在仿真中跑通）的最小 Harness 原型：含白名单工具注册表、状态时间戳校验、超时/取消停机处理与结构化执行日志。
- 一张清晰的决策表：你的业务流程中哪些跳转交给确定性 BT/状态机，哪些分支才允许模型做动态工具调用。

---

## Stage 2 三大执行范式选型：在线编程 / 技能与 VLA 编排 / 离线编译计算图

**走到工程选型分叉口：同样的机器人栈，是让大模型在线写代码、在线调度冻结 VLA/原语，还是离线把任务编译成零大模型延迟的计算图？**

### 前置知识
- Stage 1 的工具契约与沙箱安全意识
- 对经典运动规划（IK/碰撞检查）或冻结 VLA（如 π₀ / OpenVLA）调用流程有实践经验

### 分支 2A：在线编程型（模型现写代码调用几何与感知 SDK）

#### 核心问题
- 当任务依赖灵活的三维几何推理（对称轴、相对位姿、多步条件循环）且环境允许秒级/分钟级推理时，模型在持久 Python 环境中现写代码相比固定原语词表强在哪、慢在哪？
- 多轮「生成代码 → 仿真/真机观测 → 诊断并整段重写（AOR）」与「面向多文件仓库演化（RHO）」各适用于什么场景？

#### 推荐做什么
- 在仿真中跑通一条「多轮编码 → 几何/碰撞检查 → 执行 → 读关键帧诊断改代码」的闭环任务，记录每轮的**总墙钟推理时间 vs 物理执行时间**。

#### 推荐读什么
- [Agentic Manipulation Policies：可编程的智能体机器人操作策略](../wiki/methods/agentic-manipulation-policies.md) — 综述代码生成型、固定原语型、异构路由与结构化演化四类操作代理接口及延时边界。
- [Freehand](../wiki/entities/paper-freehand.md) — 数字任务上的少预设框架对照；用来思考权限、接口与模型能力，不是真机证据。
- [RoboAgentLab](../wiki/entities/paper-roboagentlab.md) — 按执行（Acting）、建设（Building）和演进（Evolving）三角色组织智能体机器人平台与 Pi 扩展（`RoboAgentLab/RoboAgentLab` 已开源）。
- [Apple AMP1：面向机器人操作的智能体策略](../wiki/entities/paper-apple-amp1.md) — 前沿模型在持久 Python 环境中编排感知/几何/轨迹 SDK；记录 RoboLab-120 高成功率背后的 211 s 平均推理耗时与 AMP1+ 练习记忆。
- [AGenCode](../wiki/entities/paper-agencode.md) — 编程发生在开发阶段而非部署时，冻结低层程序后再做留出评估。
- [CaP-X：机器人编码智能体统一评测与改进框架](../wiki/entities/paper-agentic-2603-22435.md) — 继承 Code as Policies 思路，提供 CaP-Gym、三轴 CaP-Bench、CaP-Agent0 及可验证环境奖励强化学习 CaP-RL。
- [Act-Observe-Rewrite（AOR）](../wiki/entities/paper-agentic-2603-04466.md) — 双时间尺度上下文学习：回合间利用关键帧图像与轨迹证据直接重写低层 Python 视觉与控制器代码。
- [RHO：Repositories-as-Policies 编程智能体优化](../wiki/entities/paper-agentic-2606-16458.md) — 训练期围绕多文件策略仓库做演化搜索，部署期收敛为低开销或单轮零代码生成运行。
- [Poke & Wiggle 第 3 章：代码技能 vs 端到端策略对比](../wiki/entities/paw-agentic-robotics-fable.md) — 同真机布局对比智能体编写的 Python 技能与端到端策略在成功、恢复、耗时和成本上的真实权衡。
- [PyRUA-Coder 1.0：面向实时开放世界操作的机器人使用智能体](../wiki/entities/paper-pyrua-coder.md) — 27B 策略每轮生成可执行 Python 单元并以行间注释保留任务目标与失败上下文（`DAGroup-PKU/PyRUA-Lean` Apache-2.0 已开源）。
- [ZDTaichu5.1-4B](../wiki/entities/zdtaichu-5-1-4b.md) — 多模态 RUA 可选择既有 VLA 或 Direct EEF；公开 SFT/在线 RL 入口与任务清单，RoboDojo 专项权重和真机脚本未发布。
- [Fast-RUA：后训练实时机器人使用智能体](../wiki/entities/paper-fast-rua.md) — 星动纪元（ROBOTERA）：将 3D 目标定位与几何测量委托给 Python 工具，经短推理 SFT + 在线 RL 训练低延迟本地 RUA（`roboterax/Fast-RUA`）。

---

### 分支 2B：冻结 VLA 与异构技能编排（S2 调度 S1，不动或少动底层权重）

#### 核心问题
- 如何把擅长高频接触的**冻结 VLA**（或局部力控/RL/TAMP 技能）封装成可重试的短时爆发原语（如 `vla_act`），而把长程状态机、空间重绑定与分布外恢复留给上层 VLM/Memory？
- 异构技能之间如何做**边界感知路由**与 **Memory Bridge 状态交接**？何时该由高层语言反馈实时修正 VLA（Language Steering），何时该把接触监督下沉到本地触觉/力控快环？

#### 推荐做什么
- 参考 [Harness VLA](../wiki/entities/paper-harness-vla.md)（开源 `RLinf/RPent`）或 [Hi-VLA 系统研究](../wiki/entities/paper-agentic-2606-10267.md)，把一个冻结操作策略封装成带起止前提与成功判据的技能原语，对比「纯端到端 VLA」与「解析过渡 + 冻结 VLA 接触段」在长程扰动下的成功率。

#### 推荐读什么
- [Harness VLA：记忆引导的冻结 VLA 原语编排](../wiki/entities/paper-harness-vla.md) — 冻结 VLA 作 `vla_act` 接触原语，蒸馏 Task/Global Memory 并在扰动场景下语义/空间重绑定，已开源 `RLinf/RPent`。
- [RoboHarness：异构策略边界感知路由与交接](../wiki/entities/paper-robo-harness.md) — 将 VLA/RL/TAMP 封装为技能，通过辅助技能与 Memory Bridge 稳定交接，在 LIBERO-LoHo 大幅领先单策略基线。
- [MobileRUA](../wiki/entities/paper-mobilerua.md) — 同一多模态模型用在线空间提示和两级原语做家庭移动操作；对照公开仿真轨迹，分开量模型等待与控制频率。
- [Unitree RobotSkills](../wiki/entities/unitree-robotskills.md) — 用已有的确定性程序技能做编排，不要求 VLA；核对如何将图像验收、控制接入与模型决策分开。
- [Contact Harness：多模态 VLM 调度本地力控接触原语](../wiki/entities/paper-contact-harness.md) — 冻结 VLM 判断接触阶段，本地阻抗控制与力反馈执行短动作，兼顾语义判断与快环稳定性。
- [X-Harness：机器人执行框架大规模受控设计研究](../wiki/entities/paper-x-harness.md) — 跨 8 个基准对比感知、动作与恢复框架设计，展示固定模型权重下仅演化闭环代码的增益与代价。
- [Hi Robot：分层 VLA 的开放式指令与实时纠正](../wiki/entities/paper-hi-robot.md) — 高层 VLM 将开放指令与现场口头纠正拆解为低层 π₀ 可执行的短语言步骤。
- [VoLo：异步物理编排与 126 任务 RoboVoLo 基准](../wiki/entities/paper-agentic-2606-07723.md) — 0.2 Hz 异步 VLM 监控协同 15 Hz VLA/WAM 与 GraspGen/cuRobo/IK 原语的可中断工具闭环。
- [RoboRouter：免训练多智能体策略路由](../wiki/entities/paper-agentic-2603-07892.md) — 检索历史执行经验与评估反馈，在异构现成策略池中为回合挑选最优执行器。
- [Hi-VLA 系统研究（What Matters in Orchestrating Robot Policies）](../wiki/entities/paper-agentic-2606-10267.md) — 基于 Options 框架系统消融 VLM 规划器、VLA 控制器、终止条件、观测与记忆五大设计轴。
- [CaTS：示范与触觉监督编译为本地控制器](../wiki/entities/paper-cats-tactile-supervisor.md) — 单条示范离线编排，运行时靠固定触觉表征触发有界修正与阶段切换，避免快环回调基础模型。
- [Steerable VLA](../wiki/entities/paper-agentic-2602-13193.md) 与 [LFP：闭环语言反馈转向冻结 VLA](../wiki/entities/paper-lfp-vla-language-steering.md) — 分别通过多抽象层转向微调与保形校准语言改写，控制低层 VLA 动作走势。
- [SOLVE：稀疏有序关键位姿接口](../wiki/entities/paper-solve-sparse-keyposes.md) 与 [BAPL：边界感知策略学习](../wiki/entities/paper-bapl-boundary-aware-policy-learning.md) — 解决编排 Agent 与底层视觉运动策略交接时的起姿分布对齐与位姿接口效率。
- [CoRAL：VLM 先验 + LLM 代价合成 + 高频 MPPI](../wiki/entities/paper-agentic-2605-02600.md) 与 [AgenticNav：工具调用式零样本导航框架](../wiki/entities/paper-agentic-2606-10577.md) — 分别把工具化/编排范式延伸到接触丰富优化控制与无航点视觉语言导航。
- [Harness²：让 VLM 构建精细操作工具链](../wiki/entities/paper-harness2-robotic-2611-41846.md) — 外层编码智能体在仿真中为受限步骤训练或编写专用工具，内层 VLM 逐步调用视觉定位器、视觉运动技能与控制脚本。
- [ATLAS：人类视频 + Agentic Harness 人形全身控制](../wiki/entities/atlas-agentic-harness.md) — 单段人类视频 + 指令由 System 2 Agent 编排、冻结 ScaleBFM 全身跟踪执行并在真机在线训练末端残差重试（正式报告已发布，完整控制实现未见公开）。
- [Luban 鲁班：任务图驱动的具身智能体框架](../wiki/entities/luban.md) — 将具身任务拆解为技能调用、结果验证与反馈重规划，并产出可检查的结构化运行日志。
- [AgentHOI：为冻结全身控制器扩展交互技能](../wiki/entities/paper-agenthoi.md) — 在冻结 BFM 上借助仿真验证并保存新的接触交互程序，无需为新技能重训低层控制器。
- [SParseToBody：智能体与稀疏全身控制自动生成移动操作](../wiki/entities/paper-sparsetobody.md) — 智能体编写稀疏身体姿势与抓握计划，由冻结平衡控制器执行并依据仿真日志迭代修复。

---

### 分支 2C：离线编译计算图与可复用技能库（真机零在线 LLM 延迟，主攻 VA）

#### 核心问题
- 当产线或高频任务**绝不允许真机运行期等大模型思考数秒**，同时任务又存在**有界几何/位姿变化（VA）**时，如何用多智能体离线把技能库编译成有向计算图（或静态 Python Pipeline），在仿真里反复排练修图后导出轻量级 edge 程序？
- 如何把一次性成功修复蒸馏进可跨任务复用的技能树/关系图式，而不是每次都从零写代码？

#### 推荐做什么
- 复现或静态走读 [GaP](../wiki/entities/paper-gap-graph-as-policy.md) 仓中的工作流执行器与静态类型检查思路，为你自己的操作任务画出「感知节点 → 抓取节点 → 验证节点 → 恢复子图」的有向计算图（并标明哪些节点可接入 VLA staging）。

#### 推荐读什么
- [Explicit Intelligence：预编译状态图与闭环纠偏](../wiki/entities/paper-explicit-intelligence.md) — 编码智能体在物理孪生迭代，部署时无需在线大模型；区分真机货架跨目标复用与孪生跨场景迁移。
- [GaP（Graph-as-Policy）](../wiki/entities/paper-gap-graph-as-policy.md) — 多智能体离线将 VA 任务编译为 MORSL 类型检查计算图，经仿真排练自学习后由轻量 edge 解释器零 LLM 延迟执行；并可 staging VLA 提升成功率。
- [ASPIRE：进化搜索与技能库蒸馏](../wiki/methods/aspire.md) — 闭环执行引擎暴露逐原语多模态 trace 供编码智能体修补，再将验证通过的程序蒸馏入可扩展技能库，实现跨任务与跨本体上下文加速。
- [HiPhys-RSI：BEHAVIOR 2026 冠军结构化扩展 Pipeline](../wiki/entities/paper-hiphys-rsi.md) — 冻结编码智能体离线诊断并迭代修订可执行机器人 Pipeline，推理时按 policy cards 路由 Pipeline 或 VLA。
- [PyRUA-Dex：编码智能体学习双臂灵巧操作程序](../wiki/entities/paper-pyrua-dex.md) — 并行探索并按失败阶段打磨双手技能，部署期只跑冻结 Python 程序。
- [STRING：多物理经验归纳关系图式](../wiki/entities/paper-string-schema-thinking-robot-agent.md) — 从人类示范与多物理接触日志归纳可复用图式，并在真机三维观测上逐阶段重绑定验证。
- [Uni-Skill：四层自演化技能树](../wiki/entities/paper-agentic-2603-02623.md) — 结合技能感知 VLM 规划与四层技能树 SkillFolder 实现 6-DoF 操作轨迹零样本迁移。

### 学完输出什么
- 一份清晰的**执行范式选型矩阵**（2A vs 2B vs 2C）：写明各自的控制周期、推理时延上限、对 VLA/经典规划器的依赖度、以及部署期是否允许联网/大模型在线推理。
- 至少一条在仿真中完整跑通的任务脚本或计算图/技能编排原型。

---

## Stage 3 物理核验、记忆、故障归因与并发安全恢复

**Agentic 系统真正拉开可靠度差距的不是“第一次规划有多聪明”，而是：能分清物理上到底成功了没有、能把失败归因到上游决策、能记住跨时序隐状态，以及在危险发生前毫秒级并发停机。**

### 前置知识
- Stage 2 至少跑通一条执行分支
- 理解时间戳同步、控制频率与基本安全限位（急停/碰撞/力阈值）概念

### 核心问题
- 为什么“有执行反馈”有时依然修不好策略？为什么 **Per-skill 语义级反馈 + 物体相对功能几何** 在 [631 配置对照研究](../wiki/entities/paper-agentic-robotics-controlled-study.md) 中远胜于逐时间步世界坐标日志？
- 如何落实现场“四层验证”：**API 已接收 → 调用终止 → 物理效果达成 → 满足用户最终意图**？
- 机器人记忆为什么不能照搬文本 RAG？当世界在推理期间继续演化时（**Live-world vs Paused-world**），如何处理观测过时、遮挡物体持久身份追踪（4D 时空图）与过时经验防固化？
- 如何处理**不确定性校准**（何时直接 Act、何时 Ask 澄清、何时请求 Learn）与**独立并发安全门控**（执行前静态合约检查、在线概率 CBF、抗指令注入/越狱）？

### 推荐做什么
- 给你在 Stage 2 搭好的闭环加一个**独立 Verifier**：禁止用模型自报或 `return 0` 当成功判据，必须读取独立观测或接触/力传感器证明物理效果（例如「杯子离桌且在托盘上方稳定保持 0.5 s」）。
- 设计一个最小记忆/恢复测试：故意在抓取前移动目标或遮挡物体，检查系统能否区分「观测失效需重感知」与「抓空需重规划」，并在超出重试配额后安全停机求助。

### 推荐读什么

**一、独立验证与因果故障归因**
- [Elad Gil 的 2027 AI 展望](../wiki/entities/article-elad-gil-ai-10x-2027.md) — 观点补读：将能力进步与现场部署分开，用同任务对照检查多代理协作的净收益。
- [ARISE](../wiki/entities/paper-arise-stage-structured-skill-tree.md) — 在执行前用分阶段技能树审阅并改写冻结策略提议的末端轨迹。
- [FormalGen](../wiki/entities/paper-formalgen.md) — 设计期验证的对照：Lean 核对机制组合，有限元检验数值，二者都不代替物理测量。
- [Agentic Robotics 模型、技能、反馈与课程对照研究（631 配置）](../wiki/entities/paper-agentic-robotics-controlled-study.md) — 量化证明语义级 Per-skill 反馈（52% vs Per-episode 25%）与对象相对几何对自修复的关键作用，及 privileged→perception 课程陷阱。
- [ActiveMoMa](../wiki/entities/paper-activemoma.md) — 从仿真失败快照核验重试与替代目标，把主动恢复蒸馏到可迁移的技能编排器。
- [Critic in the Loop：三系统异步视觉 Critic 框架](../wiki/entities/paper-agentic-2603-05185.md) — 在快慢双系统 VLA 之外增加异步视觉 Critic（System 3）触发事件驱动中断与停滞重规划。
- [AgentChord：预编译前向恢复任务图](../wiki/entities/paper-agentic-2605-11951.md) — 执行前编入恢复分支，扰动触发时无需重调 MLLM 即可低延迟切换恢复路径。
- [CoVer-VLA](../wiki/entities/paper-agentic-2602-12281.md) 与 [VERITAS：视觉验证器驱动 Best-of-N 引导](../wiki/entities/paper-agentic-2606-18247.md) — 用对齐验证器与静态像素路径点在推理期筛选并回收成功轨迹。
- [Reflective Test-Time Planning](../wiki/entities/paper-agentic-2602-21198.md) — 行动前多候选内部反思打分 + 行动后里程碑事后回溯的双环测试时纠错。
- [Physical Agentic Loop：看门狗监控抓取状态](../wiki/entities/paper-agentic-2604-07395.md) — 用 Watchdog 将夹爪遥测抽象为离散执行状态并驱动有界恢复与澄清。
- [Dream2Fix：反事实…14971 tokens truncated…on.md) |
| Stage 2 | 经典导航栈 | [Navigation2（Nav2）](../wiki/entities/navigation2.md) |
| Stage 3 | 学习型导航 | [分层四足导航栈](../wiki/concepts/hierarchical-quadruped-navigation-stack.md) |
| Stage 4 | VLN 主线 | [视觉–语言导航（VLN）](../wiki/tasks/vision-language-navigation.md) |
| Stage 5 | 进阶方向 | [3D-IC](../wiki/entities/paper-3d-ic-joint-navigation-manipulation-planning.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [感知越障](depth-perceptive-locomotion.md) — 腿式平台上「往哪迈」与「往哪走」的交界
  - [VLA](depth-vla.md) — 导航 VLA / VLN 的模型侧展开
  - [Loco-Manipulation](depth-loco-manipulation.md) — 到点之后还要动手
  - [WAM](depth-wam.md) — 出动作前预知场景如何变
  - [AI 竞速赛车](depth-car-racing.md) — 赛道化极端抓地/漂移控制与轮胎摩擦极限展开
  - [AI 竞速无人机](depth-drone-racing.md) — 高速机载视觉门框估计与 5g 级三维时间最优穿障展开

## 参考来源

- [导航·SLAM·自动驾驶开源栈总览](../wiki/overview/navigation-slam-autonomy-stack.md) 与 [VLN 10 篇论文技术地图](../wiki/overview/vln-10-papers-technology-map.md)
- "On the Representation and Estimation of Spatial Uncertainty" (Smith & Cheeseman, 1986) — 概率 SLAM 起点
- "Vision-and-Language Navigation: Interpreting Visually-Grounded Navigation Instructions in Real Environments" (Anderson et al., 2018) — R2R 任务确立
- "NaVILA: Legged Robot Vision-Language-Action Model for Navigation" (2024) — 腿式导航 VLA 代表
