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

- [Cognition on Graph](../wiki/entities/paper-cognition-on-graph.md) — 在知识问答中对照图文双向检索、证据记忆和策略恢复；不把问答基准当作机器人任务结果。
- [机器人使用智能体（RUA）](../wiki/concepts/robot-use-agent.md) — 从 JustRUA、X-Harness 与后训练论文区分决策主体、执行框架和动作模型。
- [Awesome Robot Use Agent](../wiki/entities/awesome-robot-use-agent.md) / [Awesome RUA Papers](../wiki/entities/awesome-rua-paper.md) — 分别按执行、演进、接口三轴浏览，或用 SQLite 结构化检索一手资料候选；不将热度视为实测性能。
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
- [Chris Paxton：机器人学习走到头了吗？](../wiki/entities/article-paxton-is-robot-learning-over.md) — 对“前沿通用大模型吃掉基础抓放”的一线部署校准：拆解 API 化趋势与 RL、训练效率、传感数据、硬件、高成功率评测五大未解瓶颈（观点长文，已对照 Dyna-1 / Tinker / 本库论文归档核验）。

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

- [Clank Bot](../wiki/entities/clank-bot.md)：桌面交互链的文本技能、MCP 工具、权限与独立运动环；尚无完整实体验收。

- [XIAO Robot Lab（Spark）：旧安卓手机与 BLE 机器人底盘](../wiki/entities/xiao-robot-lab.md) — 对照低成本 BLE 平台的受限技能、K 受理、F 终态与本地停止。

- [CMU 11-768 AI Agents](../wiki/entities/cmu-11768-ai-agents.md) 与 [Assignment 1](../wiki/entities/cmu-11768-assignment-1-harness.md) — 数字 Agent 的 ReAct、工具契约、上下文压缩教学；迁移到物理技能时补独立实时保护。

- [Omni-Agent](../wiki/entities/paper-omni-agent.md) — 通用文件感知、单位与时间基准核验、独立解题轨迹和分歧重测；用于离线机器人数据诊断，不是实时控制环。
- [Brainμ-MCP](../wiki/entities/brainmu-mcp.md) — 跨领域结构化工具接口实例，核对工具过滤、文件权限、试次对齐和实际验证；不属于机器人控制策略。
- [足式机器人未来十年：使命就绪综述](../wiki/entities/paper-legged-robots-mission-readiness.md) — 任务技能接口、预算与约束下传以及可行性/证据上报，明确使命级恢复与技能级成功的区别。
- [Small drones 同刊观点](../wiki/entities/paper-small-drones-embodied-autonomy.md) — 从单项技能到民用任务能力的证据、资源与责任约束。
- [Humanoid-Use Agent（HUA）](../wiki/entities/humanoid-use-agent.md) — 直接数值五点接口、状态版本预检与独立物理回放；同一记录换 tracker 可能失败，分开验证接口兼容与任务结果。
- [Agent2Body](../wiki/entities/paper-agent2body.md) — 通用 CLI Agent 在仿真暂停等待推理，物理短命令转换为 50 Hz SONIC 遥操作流；独立验收回执和任务成功，未验证真机。
- [StickRUA](../wiki/entities/paper-stickrua.md) — 由 System 2 编写六部件位姿时序与跟踪模式，System 0 保持50 Hz执行；对照G1仿真与X2实机、区分独立训练权重与阶段反馈。
- [Robot Agent Harness · 机器人智能体执行框架](../wiki/methods/robot-agent-harness.md) — 用技能契约、前置校验、执行状态与限额恢复连接高层提议和底层控制的核心方法页。
- [Genie Master-Harness：具身执行协议](../wiki/entities/paper-genie-master-harness.md) — 把策略引导、物理反馈和可续接的工作进度放进同一接口，结合真机插单与仿真回归案例阅读。
- [SayCan（Do As I Can）](../wiki/entities/paper-saycan.md) — **2022 起点之一**：LLM 语义评分（Say）× RL 价值 affordance（Can），奠定可行性门控技能编排范式。
- [Code as Policies（语言模型程序控制策略）](../wiki/entities/paper-pai-2209-07753-codeaspolicies.md) — **2022 起点之二**：Hints + Examples 将指令编译为调用感知/控制 API 与 NumPy/Shapely 的 Python LMP，含 AST 递归生成与沙箱隔离。
- [LLM 机器人控制接口](../wiki/concepts/llm-robotics-control-interfaces.md) — 系统阐明抽象访问层级（力矩 / 轨迹 / 技能）如何决定大模型实际表现与评测归因。
- [行为树 × VLA 编排](../wiki/concepts/behavior-tree-vla-orchestration.md) — 基于 Cyclo Intelligence 实码核对确定性行为树生命周期状态机与 VLA 策略容器启停、防陈旧机制。
- [智能体规划反馈循环 vs 确定性工作流 vs 机器人执行框架](../wiki/comparisons/agent-planning-feedback-vs-deterministic-workflow.md) — 划清静态工作流、受限 FSM 重规划与独立机器人执行框架的选型边界。
- [Agent Skill 封装 vs MCP 工具契约 vs CLI/SDK 调用接口](../wiki/comparisons/agent-skill-packaging-vs-mcp-cli-tool-interfaces.md) — 对比三类主流扩展接口在上下文开销、跨客户端契约与同机执行中的取舍。
- [PromptHub](../wiki/entities/prompthub.md) — 数字侧辅助工具：统一管理、版本化并分发工程 Agent 的 Prompt 与 Skill，先验收实际执行接口，不承担机器人控制。
- [可靠智能体架构：Harness、记忆、循环与图](../wiki/entities/article-bubbdex-reliable-ai-agent-architecture.md) — 数字侧 11 节工程指南：通过契约与假设分离、四类状态分离、定向退回及对账恢复保护交付，机器人执行另需物理保护。
- [Agent-first 软件工厂与 Harness Engineering](../wiki/concepts/agentic-software-factory-harness.md) — 对读实际交付工位与 McDonagh 的 2027 前瞻：把结果契约、独立验证、权限与可追溯成本固化在工程环境中，预测非生产基准。
- [Lauren Tan Coding Agent 信任金字塔与软件交付](../wiki/concepts/agentic-coding-trust-pyramid.md) — 数字侧任务隔离、独立行为核验、确定性门禁与权限控制；七个公开组件不等于完整 Grok Bot 生产配置，用于离线工程迭代而非物理实时环。
- [Claude Code Best Practice](../wiki/entities/claude-code-best-practice.md) — 数字侧 Command/Subagent/Skill 编排案例；用独立评审、结构化产物和最小授权理解 Harness 设计，不承担物理实时控制。
- [MiniMax Code（含 Bunny 协调器）](../wiki/entities/paper-minimax-code.md) — 数字侧效率导向 Harness 案例（arXiv:2612.13801）：以工具按需加载、90/10 主从配模与异步软压缩衡量 token 与注意力效率，不承担物理实时控制。
- [Grape：AI Native DevOps](../wiki/entities/grape-devops.md) — 数字侧对照：需求、A2A 角色交接、持久化事件、QA 和人工发布门槛，不承担机器人控制。
- [Skydive Duo：冻结基座的可微潜空间桥接](../wiki/entities/paper-skydive-duo.md) — Skydive Duo 以低秩跨层残差桥接冻结语言与语音专家，四条独立历史共享权重实现全双工；同一方法探索冻结视频扩散与动作策略的离线潜变量耦合。
- [Interaction Models](../wiki/entities/paper-interaction-models-survey.md) — 语音、视听与 Agentic 全双工综述，区分停播、取消任务、过期结果与实际交付；资源仓库待核。
- [Mossdive（纸飞机）](../wiki/entities/mossdive.md) — 全双工桌面产品的中途改需求体验；公开 SDK 独立提供异步任务回传和取消契约，物理停稳另验。
- [Agent Tool-use Interface · 智能体工具调用接口](../wiki/methods/agent-tool-use-interface.md) — 外部工具调用契约与结果回传的通用抽象基础。
- [Unity-MCP](../wiki/entities/unity-mcp-ivanmurzak.md)、[Godot-MCP](../wiki/entities/godot-mcp-ivanmurzak.md)、[MCP for Blender](../wiki/entities/mcp-for-blender.md) 与 [GamRef MCP](../wiki/entities/gamref-mcp.md) — 数字侧编辑器动作、观察验证与参考检索的分工；不承担物理实时控制。
- [Ultralytics MCP](../wiki/entities/ultralytics-mcp.md) — 视觉研发的授权工具与后台任务回执案例；区分自动标注、模型验证、边缘推理和计费。
- [NVIDIA Auto Ontology](../wiki/entities/nvidia-auto-ontology.md) — 可选的数字侧数据语义接口案例：把已审阅业务定义转换为可检索的 SQL 契约；适合借鉴机器人运维数据查询与证据验证，不负责实时控制或物理动作。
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
- [Roz](../wiki/entities/paper-roz.md) — 在线工具与受限 Python 共用逐项授权执行，评测原判与人工复核分开；初态留出与真机验证仍需另测。
- [PodeRUA](../wiki/entities/paper-poderua.md) — 2B VLM 写目标像素与三维偏移的 Python 单元，持久变量、解析几何和模板投机解码；模型等待与真机执行时间分开。
- [Agentic Manipulation Policies：可编程的智能体机器人操作策略](../wiki/methods/agentic-manipulation-policies.md) — 综述代码生成型、固定原语型、异构路由与结构化演化四类操作代理接口及延时边界。
- [Freehand](../wiki/entities/paper-freehand.md) — 数字任务上的少预设框架对照；用来思考权限、接口与模型能力，不是真机证据。
- [RoboAgentLab](../wiki/entities/paper-roboagentlab.md) — 按执行（Acting）、建设（Building）和演进（Evolving）三角色组织智能体机器人平台与 Pi 扩展（`RoboAgentLab/RoboAgentLab` 已开源）。
- [Apple AMP1：面向机器人操作的智能体策略](../wiki/entities/paper-apple-amp1.md) — 前沿模型在持久 Python 环境中编排感知/几何/轨迹 SDK；记录 RoboLab-120 高成功率背后的 211 s 平均推理耗时与 AMP1+ 练习记忆。
- [AGenCode](../wiki/entities/paper-agencode.md) — 编程发生在开发阶段而非部署时，冻结低层程序后再做留出评估。
- [Beating Neural Nets with Code](../wiki/entities/beating-neural-nets-with-code.md) — 独立 HL 实验：固定程序运行与开发期搜索/调参分离；Dex5-S 自由落笔复跑对照但无真机证明。
- [CBWBT](../wiki/entities/cbwbt-heuristic-whole-body-tracking.md) — 代理在开发期生成并迭代经典模型控制，冻结后在线以 C 内核求解，不把 LLM 当实时电机控制器。
- [What Heuristic Learning Leaves Behind](../wiki/entities/paper-heuristic-learning-leaves-behind.md) — 区分编程期沉淀、任务内探测与在线更新；计入试错预算并验证末帧交接。
- [CaP-X：机器人编码智能体统一评测与改进框架](../wiki/entities/paper-agentic-2603-22435.md) — 继承 Code as Policies 思路，提供 CaP-Gym、三轴 CaP-Bench、CaP-Agent0 及可验证环境奖励强化学习 CaP-RL。
- [Act-Observe-Rewrite（AOR）](../wiki/entities/paper-agentic-2603-04466.md) — 双时间尺度上下文学习：回合间利用关键帧图像与轨迹证据直接重写低层 Python 视觉与控制器代码。
- [RHO：Repositories-as-Policies 编程智能体优化](../wiki/entities/paper-agentic-2606-16458.md) — 训练期围绕多文件策略仓库做演化搜索，部署期收敛为低开销或单轮零代码生成运行。
- [Poke & Wiggle 第 3 章：代码技能 vs 端到端策略对比](../wiki/entities/paw-agentic-robotics-fable.md) — 同真机布局对比智能体编写的 Python 技能与端到端策略在成功、恢复、耗时和成本上的真实权衡。
- [PyRUA-Coder 1.0：面向实时开放世界操作的机器人使用智能体](../wiki/entities/paper-pyrua-coder.md) — 27B 策略每轮生成可执行 Python 单元并以行间注释保留任务目标与失败上下文（`DAGroup-PKU/PyRUA-Lean` Apache-2.0 已开源）。
- [ZDTaichu5.1-4B](../wiki/entities/zdtaichu-5-1-4b.md) — 多模态 RUA 可选择既有 VLA 或 Direct EEF；公开 SFT/在线 RL 入口与任务清单，RoboDojo 专项权重和真机脚本未发布。
- [Fast-RUA：后训练实时机器人使用智能体](../wiki/entities/paper-fast-rua.md) — 星动纪元（ROBOTERA）：将 3D 目标定位与几何测量委托给 Python 工具，经短推理 SFT + 在线 RL 训练低延迟本地 RUA（`roboterax/Fast-RUA`）。

---


- [ProDigi](../wiki/entities/paper-prodigi.md) — 任务前编写并测试灵巧操作工具，任务中闭环规划多关节动作；注意推理停顿及占位仓库。

### 分支 2B：冻结 VLA 与异构技能编排（S2 调度 S1，不动或少动底层权重）

#### 核心问题
- 如何把擅长高频接触的**冻结 VLA**（或局部力控/RL/TAMP 技能）封装成可重试的短时爆发原语（如 `vla_act`），而把长程状态机、空间重绑定与分布外恢复留给上层 VLM/Memory？
- 异构技能之间如何做**边界感知路由**与 **Memory Bridge 状态交接**？何时该由高层语言反馈实时修正 VLA（Language Steering），何时该把接触监督下沉到本地触觉/力控快环？

#### 推荐做什么
- 参考 [Harness VLA](../wiki/entities/paper-harness-vla.md)（开源 `RLinf/RPent`）或 [Hi-VLA 系统研究](../wiki/entities/paper-agentic-2606-10267.md)，把一个冻结操作策略封装成带起止前提与成功判据的技能原语，对比「纯端到端 VLA」与「解析过渡 + 冻结 VLA 接触段」在长程扰动下的成功率。

#### 推荐读什么
- [MoMaInf](../wiki/entities/paper-momainf.md) — 标准化沙箱接口、受信物理事件验收与同步/异步时间口径；外循环课程进化仍是研究提议。
- [DexWLA](../wiki/entities/paper-dexwla.md) — VLM 与快速视觉触觉策略共享提示接口，critic 恢复不更新策略权重。
- [Harness VLA：记忆引导的冻结 VLA 原语编排](../wiki/entities/paper-harness-vla.md) — 冻结 VLA 作 `vla_act` 接触原语，蒸馏 Task/Global Memory 并在扰动场景下语义/空间重绑定，已开源 `RLinf/RPent`。
- [HomeBody](../wiki/entities/paper-homebody.md) — G1 自探索、Real2Sim、场景记忆与程序技能；地图/记忆消融76% vs≤12%（25任务仿真），真机独立抓放各18/21，远程 VLM 决策间暂停。公开 SIM/REAL2SIM/REAL 栈，区别论文演示与发布 registry。
- [RoboHarness：异构策略边界感知路由与交接](../wiki/entities/paper-robo-harness.md) — 将 VLA/RL/TAMP 封装为技能，通过辅助技能与 Memory Bridge 稳定交接，在 LIBERO-LoHo 大幅领先单策略基线。
- [MobileRUA](../wiki/entities/paper-mobilerua.md) — 同一多模态模型用在线空间提示和两级原语做家庭移动操作；对照公开仿真轨迹，分开量模型等待与控制频率。
- [Dodopod（咚咚包）](../wiki/entities/roboscience-dodopod.md) — RoboScience 云端技能创作产品入口；对照技能封装与本体适配，原厂开发文档尚待核验。
- [Unitree RobotSkills](../wiki/entities/unitree-robotskills.md) — 用已有的确定性程序技能做编排，不要求 VLA；核对如何将图像验收、控制接入与模型决策分开。
- [Contact Harness：多模态 VLM 调度本地力控接触原语](../wiki/entities/paper-contact-harness.md) — 冻结 VLM 判断接触阶段，本地阻抗控制与力反馈执行短动作，兼顾语义判断与快环稳定性。
- [X-Harness：机器人执行框架大规模受控设计研究](../wiki/entities/paper-x-harness.md) — 跨 8 个基准对比感知、动作与恢复框架设计，展示固定模型权重下仅演化闭环代码的增益与代价。
- [RoboLive](../wiki/entities/paper-robolive-latent2target.md) — 冻结 VLM 事件编排程序技能、4–5 Hz 潜目标定位与 20 Hz 伺服；对照已公开的三线程实现、目标年龄与真机接入边界。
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

- [Skydive 与机器人界面](../wiki/entities/openai-skydive.md)：用连续桌面反馈调用已有执行接口；区分社区目录与一手实验。
- [SuperServo](../wiki/entities/paper-superservo.md)：低频路点规划结合高频跟踪，真实 R1 Lite 与仿真控制器证据有别。
- [DexSkydive](../wiki/entities/paper-dexskydive.md)：低频语义指令驱动 50 Hz 局部灵巧手执行。
- [Dex-S0](../wiki/entities/paper-dex-s0.md)：语义技能 token + 粗略 2 s 腕部轨迹接入局部腕部深度 Rectified Flow 控制器，修正通用智能体的接触前最后几厘米误差（未公开代码）。
- [Dataset as Policy (DaP)](../wiki/entities/paper-dataset-as-policy.md)：把 300 h 触觉示范数据集切分为接触片段图，由编码智能体检索、视触觉适配并补写自由运动代码零训练组合长程灵巧任务（仅数据集公开）。
- [Skydive-Humanoid](../wiki/entities/skydive-humanoid.md) 与 [VBOT VPP Studio](../wiki/entities/vbot-vpp-studio.md)：人形与四足机器人界面工程。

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
- [RUHL：机器人操作启发式学习](../wiki/entities/ruhl.md) — 两层离线闭环演化 33 个纯 Python 模块（`NumPy`/`OpenCV`/`SciPy`，零神经网络/零在线 LLM，MIT 已开源）；对照其 RoboDojo Seed-0 自报分与 Agent Track 合规规则边界。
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

- [WoRV-0](../wiki/entities/paper-worv-0.md) — 历史证据监督与可提前观察的 AK4，区分记忆推理和20/30Hz仿真执行；没有实时真机验证。
- [Instant-RUA](../wiki/entities/paper-instant-rua.md) — 成功程序逐接触对齐与跨回合记忆；分清共同成功速度及失败成本。
- [LiveRUA](../wiki/entities/paper-live-rua.md) — 监控器、规划器与执行 harness 分层抢占；区分触发延迟与物理停止。
- [ThinkTime-Bench](../wiki/entities/paper-thinktime-bench.md) — 将技能级思考时间计入任务预算，验证暂停评分与实时决策效率的差异。

- [GenericAgent](../wiki/entities/paper-genericagent.md) — 记忆索引、工作锚和历史压缩的通用 Agent 设计；不能把计算机任务成绩当作真机控制证据。

- [Obs2Act](../wiki/entities/paper-obs2act.md)：逐子任务记录追溯上游策略和局部感知工具缺陷，三轮冻结验证。

- [RUA-Forget](../wiki/entities/paper-rua-forget.md) — 动作中检测失抓和选择性遗忘的反事实审计。
- [GroundedRUA](../wiki/entities/paper-groundedrua.md) — 局部几何、可行性预检、动作偏差诊断与进度连续性。

- [CMU 11-768 Assignment 2](../wiki/entities/cmu-11768-assignment-2-evaluation.md) — 用独立标签、oracle/NOP/反例和输入扰动定位验证器盲区，迁移至仿真终态与过程核验。

**一、独立验证与因果故障归因**
- [ReTrace：跨阶段失败归因与渐进修正](../wiki/entities/paper-retrace-failure-attribution.md) — 无示范/无参数更新的双智能体回溯归因框架，以容量受限待测缓冲保留有效方向并调节修正幅度（Astra-low 倒球 0%→100%、插头 0%→80%，暂无官方源码）。
- [Coding2Anything](../wiki/entities/paper-coding2anything.md) — 从七领域区分程序、执行器与验收；比较代码策略和在线 Agent 时固定接口、预算及留出条件。
- [Coding-WAM](../wiki/entities/paper-coding-wam.md) — Agent 在粗粒度数字孪生先验证，再提供参考视频给 WAM；仿真7项比较 54.57→61.64%，真机闭环仍需适配，注意分钟级准备与实际推理等待。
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
- [Dream2Fix：反事实失败视频合成恢复策略](../wiki/entities/paper-agentic-2603-13528.md) — 用动作条件世界模型对成功演示注入扰动生成失败恢复样本与四维筛选。
- [EviPilot](../wiki/entities/paper-evipilot.md) 与 [Innata-0](../wiki/entities/paper-innata-0.md) — 分别示范证据驱动工具取证执行与世界预测三塔协同任务监控恢复。

**二、具身持久记忆与时空状态追踪**
- [WorldRUA](../wiki/entities/paper-worldrua.md) — 先预演后执行，主动观察缩小几何不确定性，跨任务验证并复用场景记忆；注意规划判定与真机安全的区别。
- [GBrain](../wiki/entities/gbrain.md) — 共享 Markdown 记忆与证据检索，用于慢速研发经验和失败复盘；不能替代实时位姿、观测或物理安全核验。
- [Agent 记忆与 Dreaming](../wiki/concepts/agent-memory-and-dreaming.md) — 拆解「当场写笔记」与「后台 dreaming 整理（纠错、结构化提升、补缺口）」的记忆设计原则。
- [PhysMem：三层科学记忆测试时推理](../wiki/entities/paper-agentic-2602-20323.md) — 共鸣门控筛选意外经验、符号聚类生成假设、动作级归因验证后升格，防止过时经验污染长期记忆。
- [RoboLiveMem：持续运行世界中的机器人记忆评测](../wiki/entities/paper-robolivemem.md) 与 [RoboMemArena：部分可观测长程记忆基准](../wiki/entities/paper-agentic-2605-10921.md) — 严格区分推理延迟、观测过时与隐状态遗忘三类记忆失效。
- [EmbodiedBrain（三维俯视记忆）](../wiki/entities/paper-embodiedbrain-3d-visual-harness.md)、[EventVLA（事件关键帧证据记忆）](../wiki/entities/paper-eventvla-visual-evidence-memory.md)、[RoboStream（4D 因果时空图）](../wiki/entities/paper-agentic-2603-12939.md) 与 [EmbodiedLGR（轻量语义空间记忆图）](../wiki/entities/paper-agentic-2604-18271.md) — 解决非马尔可夫遮挡、身份持久追踪与低延迟边缘检索。
- [SnowBall（Robots Should Not Start Over）](../wiki/entities/paper-snowball-robots-should-not-start-over.md) — 蚂蚁灵波：冻结执行 VLM，由独立记忆智能体把操作历史整理成带适用条件、反例与出处的经验库（`robbyant-research/Agentic-SnowBall` 已开源）。
- [VLX-Decide：数字与物理多模态智能体的系统一决策与核验模型](../wiki/entities/paper-vlx-decide.md) — 将选项、二元验证与序数判断统一为候选决策问题，为执行期快速校验提供轻量化决策模块（`om-ai-lab/VLX-Decide` 已开源）。

**三、不确定性求助与物理安全护栏**
- [Lean 4 语言与定理证明器](../wiki/entities/lean4.md)及 [LEAP](../wiki/entities/paper-leap-lean-as-policy.md) — 区分手写动作契约、数值候选、形式证据和硬件侧监护；先从最小离散不变量练习。
- [UPS（When to Act, Ask, or Learn）](../wiki/entities/paper-agentic-2602-22474.md) — 结合世界模型推演与共形预测校准，区分「指令语义歧义（Ask）」与「底层策略能力不足（Learn）」。
- [CORE：开放世界在线上下文安全推理与概率 CBF](../wiki/entities/paper-agentic-2602-19983.md) — 无需先验地图即可从视觉观测实时构造安全集合并约束执行。
- [SafeGate：执行前安全门控与 Z3 任务安全契约](../wiki/entities/paper-agentic-2604-05427.md) — 融合 ISO 标准前向门控与静态 SMT 验证 + 运行时监控守卫。
- [VASO：模型检测反例驱动可形式化验证技能](../wiki/entities/paper-agentic-2606-05395.md) 与 [AgentRob：MCP 联网机器人劫持与安全边界](../wiki/entities/paper-agentic-2602-13591.md) — 覆盖时序逻辑合规验证与联网外部指令防越狱风险。
- [Cog-WM LHMM](../wiki/entities/paper-ebkernel-cog-wm-lhmm.md) — 冻结经验、当前观察和可失效的假设分开，比较首次尝试、挑选有效结果与官方观测约束。


### 学完输出什么
- 带「独立物理 Verifier + 限额异常恢复 + 并发安全看门狗」的鲁棒执行框架。
- 一份《实时记忆与安全故障演练记录》：验证过时观测拦截、取消停机与未知风险拒止均按契约触发。

---

## Stage 4 后训练、环境自举与真机闭环进化

- [η₀-RL：仿真 RLVR、环境审计与多 harness](../wiki/entities/paper-eta-rl.md)

- [ABot-Sim 0：部件级仿真资产与自动示范生成](../wiki/entities/paper-abot-sim-0.md)

- [mujoco-robot-lab：程序化资产与接触装配检查](../wiki/entities/mujoco-robot-lab.md)

**冻结通用模型终有上限：下一跃迁是让模型在仿真里通过海量交互学会“原生使用机器人”，让智能体自己搭建带物理校准的训练环境与奖励，并建立带 held-out 验证锚的真机经验回流闭环。**

### 前置知识
- Stage 3 内容
- 了解 PPO / GRPO / SFT 等微调流程及基本仿真运行经验（如 MuJoCo / Isaac Lab）

### 核心问题
- 什么是 **Robot-Use RL**（如 PEAR、HARBOR）？如何不靠海量人类遥操作示范，仅凭仿真中的可验证二值/进度奖励，训练推理模型原生调用末端位姿与感知工具？
- 大模型微调与小模型蒸馏怎么配合（如 GPT-5.4 在 Harness 采轨迹蒸馏 Qwen-4B 的 Guava、或 27B→4B 的 Neso）？
- 如何用编码智能体自动完成 **Real2Sim 建场 → 物理沉降与碰撞校验 → 写奖励函数（Eureka/RDA）→ 全生命周期数据治理（RoboLineage）**？
- 当引入真机自改进（**ENPIRE / RoboEvo² / π\*₀.₆**）时，如何严格区分 **单次适应（Adaptation） / 跨轮经验留存（Continual Improvement） / 递归自我改进（RSI）**，并用物理自动复位与 held-out 回归门防止过拟合与性能退化？

### 推荐做什么
- 选一条开源训练入口深入源码与实验配置：如 [PEAR](../wiki/entities/paper-pear-robot-use-rl.md)（原生机器人使用 RL）、[HARBOR](../wiki/entities/paper-harbor.md)（RL 自动化 harness）或 [ENPIRE](../wiki/methods/enpire.md)（真机策略自改进）。
- 在仿真中跑通一次「Agent 自动生成或修改环境/奖励代码 → 训练或筛选策略 → 独立 held-out 种子对比」闭环，确认增益可留存且旧任务不退化。

### 推荐读什么

- [ETA0](../wiki/entities/paper-eta0.md) — 统一工具协议下的闭环原生模型与仿真后训练，区分有限真机和跨任务泛化。

- [DexTutor](../wiki/entities/dextutor.md) — 编码教师、冻结成功判据与视觉学生后训练：覆盖、学习效率、真机定性证据分别核验。

- [RUA-R1](../wiki/entities/paper-rua-r1.md) — 跨多个仿真器与机器人本体开展异步在线 RL，依据任务前沿采样提升泛化，同时区分训练规模和硬件验证。

- [XR-Harness](../wiki/entities/paper-xr-harness.md) — RAP 三原语（Describe/Read/Write）统一异构本体发现与契约校验，四角色异步协调 + 原子因果围栏与可逆人工接管（MIT 已开源）。

- [CMU 11-768 Assignment 3（ScottyRL）](../wiki/entities/cmu-11768-assignment-3-scottyrl.md) — token 轨迹的同步/异步强化学习教学，优先核对版本差、组退化与实际反馈，不能直接替代连续动作策略。

**一、原生机器人使用 RL 与蒸馏**
- [Body-of-Thought](../wiki/entities/paper-body-of-thought.md) — 在训练工具沙箱中改变控制抽象，通过 ROS bag 的真机反馈修订程序及仿真，核验控制器、程序与物理迁移能力。
- [PEAR（Post-training Engine for Agentic Robotics）](../wiki/entities/paper-pear-robot-use-rl.md) — 用纯仿真二值成功奖励训练推理模型多轮看图并决策末端位姿（无机器人示范轨迹），官方训练/部署代码与权重已公开。
- [Robota-PD](../wiki/entities/paper-robota-pd.md) — 冻结特权教师只通过奖励/优势帮助学生纯 RL，分别检验低 effort 思考 token 与新 RGB 几何 harness 训练成本。
- [Datum](../wiki/entities/paper-datum.md) — 特权状态脚本产生示范与恢复标签，SFT 冷启动后用在线 RL 巩固技能。
- [JevBot](../wiki/entities/paper-jevbot.md) — 用分类关键帧取代生成式推理，再经 BC 和 RURL，区分单轮推理与外部规划及真实执行。
- [RoboHarness-RL](../wiki/entities/paper-roboharness-rl.md) 与 [Neso](../wiki/entities/paper-neso.md) — 分别优化 LiteHarness 工具调用策略与将 27B 闭环操作 RL 成果蒸馏到 4B 边缘模型。
- [AgentGarten：可执行世界与文本经验传承](../wiki/entities/paper-agentgarten.md) — 引擎维护规则，神经渲染给出视觉观察，预训练智能体每轮撰写经验；这是不更新智能体权重的对照路径，完整交互环境待发布。
- [HARBOR：智能体机器人强化学习自动化框架](../wiki/entities/paper-harbor.md) — 把环境搭建、奖励设计、域随机化与 RL 调参组织成带关卡和持久工件的 Harness 工程。
- [Guava：经共享语义 Harness 将前沿 VLM 蒸馏到 4B 模型](../wiki/entities/paper-guava-harness.md) — 采成功及扰动恢复轨迹 SFT 蒸馏，在保持语义鲁棒的同时把推理降到端侧可运行规模。
- [RoMA：批量构造可验证仿真环境后训练 VLM 策略](../wiki/entities/paper-roma-vlm-policy.md) 与 [VLAs-as-Tools（TAPT 工具对齐后训练）](../wiki/entities/paper-agentic-2605-13119.md) — 打通「环境供给」与「VLA 带进度反馈工具化」的协同微调。
- [Phycoder：高效强化学习训练原生机器人使用模型](../wiki/entities/paper-phycoder.md) — 清华/Manifold AI 等：用高效 RL 后训练原生机器人物理编程模型（arXiv:2612.15470）。
- [GoodRUA](../wiki/entities/paper-goodrua.md) — 布局四桶动态采样、无特权失败态纠错；对照有效组产出、在线计时与泛化。
- [PAT：在本地编排闭环中自举动作策略](../wiki/entities/paper-pat-local-physical-agent.md) — 让 VLA 在编排器实际产生的子目标与状态分布下持续自举训练，消除编排与底层策略分布错配。

**二、智能体驱动的仿真场景、奖励与数据自举**

- [VisionCoder](../wiki/entities/paper-visioncoder.md) — 将交互视频重建为可执行 MJCF，物理门控反馈训练空间和动力学先验。
- [Eureka：编程大模型进化式奖励函数设计](../wiki/entities/paper-eureka-llm-reward-design.md) 与 [RDA：VLM 轨迹诊断双层奖励反思](../wiki/entities/paper-agentic-2606-01672.md) — 自动化代码奖励设计与视觉失败轨迹反思闭环。
- [RoboSimStudio](../wiki/entities/robosimstudio.md)、[SceneSmith](../wiki/entities/paper-agentic-2602-09153.md)、[SAGE](../wiki/entities/paper-agentic-2602-10116.md) 与 [SimWorld Studio](../wiki/entities/paper-agentic-2605-09423.md) — 多智能体从视频或文本自动合成带关节属性、碰撞分解与物理沉降的仿真环境与训练数据。
- [Cléo：Robot-Dev Agent 仿真构建与蒸馏](../wiki/entities/cleo-robot-dev-agent.md) — 让编程智能体在开发阶段建仿真、生成教师示范并迭代蒸馏，让快策略而非开发智能体留在真机控制回路。
- [Agentic Data Curation](../wiki/entities/paper-agentic-data-curation.md) — 编码智能体追踪学生 rollout 失败并反查仿真 GaP 教师节点，迭代修正演示程序、配比与训练设置（`XinyueZhuXY/agentic-data-curation` 已开源）。
- [RoboLineage：跨策略迭代的数据生命周期治理](../wiki/entities/paper-robolineage.md) — 用 schema 验证轨迹、审阅、数据锁与复采工件治理多轮策略迭代中的数据漂移。
- [PhysHow：把文字操作教程编译成可验证物理练习环境](../wiki/entities/paper-physhow.md) — 编码智能体将过程知识编成带物理规则与目标断言的仿真环境，经静止失败与专家成功筛查后产出训练轨迹。

**三、真机经验回流与有界自改进**
- [ENPIRE（论文实体）](../wiki/entities/paper-enpire.md)、[ENPIRE（方法页）](../wiki/methods/enpire.md) 与 [真机策略 Autoresearch Harness 搭建指南](../wiki/queries/real-robot-policy-autoresearch-harness.md) — 自动 reset/verify 环境 + 编码智能体自主迭代 BC/RL/启发式代码 + 多机并行演化闭环。
- [RoboEvo²：Harness 与底层策略协同演化](../wiki/entities/paper-roboevo2-2611-34675.md) — 策略失败驱动代码修复，再把纠错轨迹与偏好对回流训练策略，突破单侧演化瓶颈。
- [AdaRSI：按需递归自我改进](../wiki/entities/paper-adarsi.md) — 先修执行框架，再以小规模探针决定是否为特定子步骤新增示范和微调专用策略。
- [SEEK（执行知识持久化改进）](../wiki/entities/paper-seek.md)、[WB-RSI（人形全身经验与世界模型规划）](../wiki/entities/paper-wb-rsi.md) 与 [EVA（虚拟到真机自改进路线框架）](../wiki/entities/paper-eva-self-improving-embodied-agents.md) — 对比改外部记忆/程序与改模型权重的演进路线。
- [WBC-Agent](../wiki/entities/paper-wbc-agent.md) — 让可执行技能、场景与判据共同演进；回归门保护库，感知接地迁移到实时 G1 全身控制。
- [π\*₀.₆：用经验（RECAP）改进的 VLA](../wiki/entities/paper-rcl-2511-14759-0-6-a-vla-that-learns-from-experience.md) — 将自主真机经验与人工纠正转化为优势条件，实现困难任务吞吐翻倍与失败率减半。
- [CoEvoDAgger：自改进智能体 DAgger 框架](../wiki/entities/paper-coevodagger.md) — 以可还原探索树并行试验局部修复，将失败回合闭环转化为策略迭代。
- [GigaEvo-Robotics：从失败回合演化可复用长程技能](../wiki/entities/paper-gigaevo-robotics.md) — 编码智能体修改可执行闭环控制器并按成对比较、多样性与复用证据筛选保留。
- [RALLY：对抗与协作改进机器人执行框架](../wiki/entities/paper-rally.md) — 第二智能体读取控制程序与轨迹主动构造易失败场景，驱动原 Harness 修订代码。

### 学完输出什么
- 一套带独立验证锚与版本回退规则的「仿真 RL / 蒸馏」或「真机经验回流」迭代脚本。
- 一张《改动归属审计单》：清楚记录每次迭代改的是**记忆、代码程序、Harness 还是模型权重**，以及 held-out 回归结果。

---

## Stage 5 公平归因评测、实时边缘部署与 L3–L4 多机前沿

**单次成功演示不算工程交付：最后一站把「模型 × Harness 独立归因」「Live-world 实时与端边云延迟预算」以及「多技能异步与多机协同（L3–L4）」装进可复现验收体系。**

### 前置知识
- 一条可执行的 Stage 2 分支、Stage 3 的核验与退出记录。评估后训练收益时另带 Stage 4 的训练前后版本。
- 熟悉系统级延迟 profiling（TTFT、推理周期、网络抖动）或分布式通信框架（ROS 2 / DDS）

### 核心问题
- 为什么“不固定 Harness 比较两家大模型”或“在暂停仿真里跑 30 秒思考再动”会制造虚假繁荣？**控制变量评测协议**应如何分别隔离基础模型、Harness、工具接口、重试预算与真实墙钟时限？
- 面对 10–100 Hz 控制需求，VLA / VLM 推理性能的 Roofline 瓶颈在哪？如何用 KV Cache 共享、云边协同切分、轻量 C++ 运行时与实时动作块拼接满足硬实时约束？
- 从单臂 L1/L2 走向 **多技能并行（ACAP）、多机产线调度（IMR-LLM）、个性化长期人机交互（M2HRI）与科学实验（LabVLA）等 L3–L4 持续职责**，目前仍存在哪些真实阻塞？

### 推荐做什么
- 为你的 Agentic Robot 系统建立一份**五轴验收仪表盘**：① 固定 Harness 下的模型消融、② 固定模型下的 Harness 消融、③ Paused vs Live 世界实时掉分幅度、④ 成功–延迟–Token 成本三轴曲线、⑤ 异常停机与人工接管率。
- 使用 [VLA-Perf](../wiki/entities/paper-agentic-2602-18397.md) 或同类 Roofline/延迟剖析方法，测出你目标硬件上的真实推理耗时分布。

<a id="lab-d29"></a>

### 固定技能的取放任务怎样验收

沿用 [M12 取放与恢复](motion-control.md#module-m12)，固定感知、规划器、技能版本、布局与总时限。一组在技能返回结束后核验并退出，另一组在核验失败且允许重试时重新定位，最多重试一次。两组使用相同的最终物理判据与安全保护。每个种子成对复跑，不可重置失败现场后再记恢复成功。

| 注入点 | 核验与动作 | 单列失败 |
|---|---|---|
| 抓取返回成功但物体仍在桌上 | 用夹持与物体相对位姿复查，安全条件满足后再抓 | 判为已抓稳、携空移动 |
| 放下时目标区被遮挡 | 暂记未知，重新观测物体身份、释放和目标区占用，证据不足就退出 | 用接口返回值替代物理证据、重复投放 |
| 动作过期或保护接管 | 撤销旧动作，等待新授权，禁止自动重试 | 旧指令生效、越权恢复 |

**T3 验收**　提交每次调用、观测时刻、核验结果、重试和退出原因。最终成功率以全部回合为分母，超时和中止保留。恢复率以首次失败且允许重试的回合为分母，零样本记为不适用。用仿真真值独立统计误报成功数、重复动作数与总耗时 P95。即使成功率上升，出现一次越权动作也要判保护失败。再到[具身测评](depth-embodied-eval.md#lab-d27)复核同预算归因。

### 推荐读什么

- [BBM 云脑与边缘本体](../wiki/entities/paper-bbm-brain-body-models.md) — 用时钟驱动的空集/动作/DEFER、call ID 与决策时限分析分布式本体；区分已实现仿真原型与尚未实现的快速适应和跨体监督。
- [AsyncRUA](../wiki/entities/paper-async-rua.md) — 用同模型、同初态比较同步与异步调度，把首条命令等待、后续空闲和实际运动计入仿真逻辑时钟，再对照真机端到端计时所需的通信与控制数据。

- [Anthropic FDE 智能体交付手册](../wiki/entities/anthropic-fde-agent-playbook.md)：用书面验收、影子运行与上线签署组织交付证据；这是企业软件流程参考，不替代本阶段的真机安全与实时评测。

**一、公平归因评测与高保真基准**
- [OmniRUA](../wiki/entities/paper-omnirua.md) — 单GPU语音视觉连续监控，从早退出和时限预算解释高频为何可能反而排队；区分halt指令与机械停稳、代表演示与全量成功率。
- [MiniCPM-o 5.5](../wiki/entities/minicpm-o-5-5.md) — 同一时轴 spoken/non-spoken 槽的连续交互与工具调用；用 OmniLiveAct 作软件层事件验收，另测真机物理停稳、技能结果与取消。
- [SimMarketBench](../wiki/entities/simmarketbench.md) — 跨域市场仿真参考：固定初态配对、冻结代码与逐轮决策分开评测，按最终收益结算并保留失败归因；不作为真机证据。
- [Galbot-RUA](../wiki/entities/galbot-rua.md) — Separate 榜与 Mixed 榜的排序、四维等权与展示回放分母不同；Streaming 原文待核。
- [RUABench](../wiki/entities/paper-ruabench.md) — 同任务四档严格时钟、73 配置，分开验证 clock lag / frame age 与进度、成功率及 AT-Score；不把少样本 CUA TEST 视为全量排名。
- [RUA Leaderboards](../wiki/entities/rua-leaderboards.md) — 用固定逐样本记录、双代理配对差异与 25 Hz 等待推进区分暂停世界成绩和动态实时评测，不能把不同 Harness、预算和硬件下的成绩当受控模型对照。
- [OSWorld 2.0 / 2.1](../wiki/entities/paper-osworld-v2.md) — 软件 Agent 长时程工作流的版本、终态及安全分离评测参考；不替代机器人真机控制验收。
- [BehR：文本世界模型的行为一致性](../wiki/entities/paper-behr-text-world-models.md) — 用原环境与世界模型动作回放的逐任务交集识别被总成功率掩盖的偏差，作为软件评测协议参考。
- [Embodied Agent Benchmarking · 具身智能体评测方法](../wiki/methods/embodied-agent-benchmarking.md) 与 [AI Agent 评测](../wiki/concepts/ai-agent-evaluation.md) — 制定固定任务回归、真机盲测与防 grader 泄漏/过拟合的评估规范。
- [Embodied Studio](../wiki/entities/paper-embodied-studio.md) — 以独立 Critic 生成、验收和冻结可编辑任务包，RoboCha-40 测试动态、精度和协同；推理期间暂停物理。
- [VABAR：变体自动化可复现仿真基准](../wiki/entities/paper-vabar-variational-automation-benchmark.md) — 6 类产线操作任务 × 2 档难度 × 33 项技能，带四类失败归因与人工图 vs 自动生成图严格对照。
- [RoboLab（通用策略高保真评测）](../wiki/entities/robolab.md) 与 [KinDER（运动学与动力学物理推理基准）](../wiki/entities/paper-agentic-2604-25788.md) — 分别补足高保真真机排名一致性（Spearman ρ=0.94）与物理推理/TAMP/FM 横向标尺。
- [Agentic AI for Robot Control: Flexible but still Fragile](../wiki/entities/paper-agentic-2602-13081.md) — 真实揭露基于强推理模型构建跨平台控制代理的「一天快速迁移灵活性」与「长程任务脆弱性」。
- [EmbodiedExploreGym](../wiki/entities/paper-embodied-explore-gym.md)、[DTU-Bench（中途改指令评测）](../wiki/entities/paper-dtu-bench.md)、[RoboEscape（可验证多房间逃生室）](../wiki/entities/paper-roboescape.md) 与 [PAW-GEN-10 真机评测](../wiki/entities/paw-reality-check.md) — 覆盖主动探索、动态切目标、长程逻辑与真机同布局配对评测。
- [Robot Daily Exam：机器人连续工作与自我改进评测](../wiki/entities/paper-robot-daily-exam.md) — 在持续变化的仿真工作场所连续十天评测记忆、反馈学习与技能复用。

**二、实时约束与端边云推理基础设施**
- [VLA-Perf：基于 Roofline 模型的 VLA 推理性能分析](../wiki/entities/paper-agentic-2602-18397.md) — 量化模型规模、长上下文、动作块与云边网速对 10–100 Hz 实时闭环的影响。
- [OxyGen（多任务并行 KV Cache 管理）](../wiki/entities/paper-agentic-2603-14371.md)、[RoboECC（云边协同切分部署）](../wiki/entities/paper-agentic-2603-20711.md) 与 [vla.cpp（零 PyTorch 统一 C++ 运行时）](../wiki/entities/paper-agentic-2606-08094.md) — 打通边缘 Jetson/Orin 部署与多任务吞吐优化。
- [Real-Time Execution of Action Chunking Flow Policies（RTC）](../wiki/entities/paper-real-time-chunking.md) — 解决异步推理窗口下的动作块无缝衔接，避免低层执行卡顿。
- [PAI-Router：面向通用物理 AI 的模型即服务路由平台](../wiki/entities/paper-pai-router.md) — 上海人工智能实验室提出传感器观测与动作接口协商及第三方模型路由服务架构。

**三、并行控制组、多机协作与 L3–L4 应用前沿**
- [ACAP：单机多编码智能体异步并行调度](../wiki/entities/paper-acap.md) — 按物理空间与任务依赖协调同一机器人上的多个并行技能并安全回收控制权。
- [分层 LLM 多机器人任务规划（TextGrad + PDDL）](../wiki/entities/paper-agentic-2602-21670.md) 与 [IMR-LLM：工业多机器人无冲突调度与程序生成](../wiki/entities/paper-agentic-2603-02669.md) — 从单机走向多臂产线协同规划与代码生成。
- [M2HRI：带人格与长期记忆的多模态人机交互](../wiki/entities/paper-agentic-2604-11975.md) 与 [LabVLA：科学实验室自动化操作](../wiki/entities/paper-agentic-2606-13578.md) — 探索向长期社会协作与专业实验自动化角色（L3–L4）延伸的系统实践。

### 学完输出什么
- 一份可交给工程与评审团队的《Agentic Robot 系统上线验收单》，涵盖模型/Harness 消融归因、Live-world 实时成功率、安全中止实测与延迟/成本预算边界。

---

## 领域里程碑编年史

| 年份 | 代表事件 / 论文 | 核心技术突破 |
|---|---|---|
| **2022** | **[SayCan](../wiki/entities/paper-saycan.md)**（04 月） & **[Code as Policies](../wiki/entities/paper-pai-2209-07753-codeaspolicies.md)**（09 月） | 分别确立「LLM 语义打分 × 物理可行性筛选固定技能」与「LLM 递归编译可调用感知/控制 API 的 Python 策略程序」两条源头范式 |
| **2023–2024** | **REFLECT / Safety Chip / VoxPoser / ReKep** | 引入执行失败总结与修正、LTL 安全护栏、3D 可组合值图与时空关键点约束，补全早期开环生成的空间几何与安全缺失 |
| **2025** | **[Hi Robot](../wiki/entities/paper-hi-robot.md) / π₀.₅ / [RTC](../wiki/entities/paper-real-time-chunking.md) / RoboSafe** | 形成「高层 VLM 理解纠正 + 低层流匹配 VLA 连续控制 + 异步动作块衔接」双系统雏形，并推进可执行安全逻辑门控 |
| **2026** | **[Towards](../wiki/entities/paper-towards-agentic-robots-survey.md) & [Envisioning Agentic Robotics](../wiki/entities/paper-envisioning-agentic-robotics.md)、[GaP](../wiki/entities/paper-gap-graph-as-policy.md)、[AMP1](../wiki/entities/paper-apple-amp1.md)、[Harness VLA](../wiki/entities/paper-harness-vla.md)、[PEAR](../wiki/entities/paper-pear-robot-use-rl.md)、[ENPIRE](../wiki/methods/enpire.md)、[VABAR](../wiki/entities/paper-vabar-variational-automation-benchmark.md)** | Embodied S2 / Harness 正式从隐性工程胶水独立成研究一等公民：分化出在线编程、冻结 VLA 编排、离线计算图三分支，并落地纯仿真 Robot-Use RL、真机自改进与 VA 可复现基准 |

---

## 常见高频翻车点排障清单

| 故障症状 | 最可能根因 | 对症排查入口 |
|---|---|---|
| API 返回成功但桌面上东西没抓到，系统却继续下一步 | 把「工具调用返回」当成「物理效果达成」，缺少独立状态核验 | 对照 [Envisioning 四层核查](../wiki/entities/paper-envisioning-agentic-robotics.md) 与 [Robot Agent Harness](../wiki/methods/robot-agent-harness.md) 补齐独立 Verifier |
| 仿真里成功率很高，一上真实连续世界就撞停或抓空 | 在 **Paused-world** 下忽略了数秒至数分钟的 LLM 推理时延与观测过期 | 核对 [RoboLiveMem](../wiki/entities/paper-robolivemem.md)、[VoLo](../wiki/entities/paper-agentic-2606-07723.md) 异步监控与 [VLA-Perf](../wiki/entities/paper-agentic-2602-18397.md) 时延预算 |
| 换了基座模型或换了团队就宣称模型强很多，但复现对不上 | 未固定 Harness、技能库、视觉视角、重试配额与墙钟预算做单变量消融 | 按 [Towards §8.1 评测协议](../wiki/entities/paper-towards-agentic-robots-survey.md) 与 [Embodied Agent Benchmarking](../wiki/methods/embodied-agent-benchmarking.md) 锁死控制变量 |
| 打断当前任务改新目标时，机械臂残留上一条轨迹发生碰撞 | 发出 `cancel` 后未等待底层确认停机与状态稳定就下发下一条规划 | 参考 [Envisioning 取消停机原则](../wiki/entities/paper-envisioning-agentic-robotics.md) 与 [SafeGate](../wiki/entities/paper-agentic-2604-05427.md) 并发事件守卫 |
| 写了一圈执行日志并加了记忆库，却发现复杂失败怎么都修不好 | 只有逐帧数值日志，缺少**技能语义边界反馈与物体相对几何关系** | 参考 [631 配置对照研究](../wiki/entities/paper-agentic-robotics-controlled-study.md) 改按技能节点汇报相对位姿与因果失败位置 |
| 把“写入几条反思笔记 / 调通几个 prompt”当成实现了通用自进化 | 混淆记忆留存、有界程序修复与可迁移的策略/元改进 | 用 [LoEI](../wiki/entities/paper-levels-of-embodied-intelligence.md) 与 [RSI 纵深 Stage 0](depth-rsi.md) 的四层门禁与 held-out 集重新验收 |

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|---|---|---|
| Stage 0 | Embodied S2、四域十七类与 VA 边界 | [Envisioning Agentic Robotics](../wiki/entities/paper-envisioning-agentic-robotics.md) · [Towards Agentic Robots](../wiki/entities/paper-towards-agentic-robots-survey.md) · [变体自动化](../wiki/concepts/variational-automation.md) |
| Stage 1 | 技能契约、SayCan/CaP 基因与接口选择 | [Robot Agent Harness](../wiki/methods/robot-agent-harness.md) · [SayCan](../wiki/entities/paper-saycan.md) · [Code as Policies](../wiki/entities/paper-pai-2209-07753-codeaspolicies.md) |
| Stage 2 | 2A 在线编程 / 2B VLA 编排 / 2C 离线计算图 | [AMP1](../wiki/entities/paper-apple-amp1.md) · [Harness VLA](../wiki/entities/paper-harness-vla.md) · [GaP](../wiki/entities/paper-gap-graph-as-policy.md) · [ASPIRE](../wiki/methods/aspire.md) |
| Stage 3 | 因果归因、持久记忆、求援与安全护栏 | [对照研究 (631 配置)](../wiki/entities/paper-agentic-robotics-controlled-study.md) · [PhysMem](../wiki/entities/paper-agentic-2602-20323.md) · [SafeGate](../wiki/entities/paper-agentic-2604-05427.md) |
| Stage 4 | 原生 Robot-Use RL、造环境与真机自改进 | [PEAR](../wiki/entities/paper-pear-robot-use-rl.md) · [HARBOR](../wiki/entities/paper-harbor.md) · [ENPIRE](../wiki/methods/enpire.md) · [RoboSimStudio](../wiki/entities/robosimstudio.md) |
| Stage 5 | 公平归因评测、实时推理与 L3–L4 多机前沿 | [VABAR](../wiki/entities/paper-vabar-variational-automation-benchmark.md) · [VLA-Perf](../wiki/entities/paper-agentic-2602-18397.md) · [ACAP](../wiki/entities/paper-acap.md) |

---

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（完整目录见[路线总览](motion-control.md#depth-optional-index)）：
  - [视觉-语言-动作模型（VLA）](depth-vla.md) — 负责作为 S1 核心执行器的端到端语义动作策略（本路线负责上层调度与恢复）
  - [世界-动作模型（WAM）](depth-wam.md) — 负责动作与世界演化的前向联合预测（可为智能体提供反事实推演与校验）
  - [递归自我改进（RSI）](depth-rsi.md) — 与 Stage 4 真机/Harness 自改进闭环衔接的元改进方法谱系
  - [具身测评（Embodied Evaluation）](depth-embodied-eval.md) — 通用仿真/真机评测基础设施与防作弊协议底座
  - [真实到仿真（Real2Sim）](depth-real2sim.md) — 为 Stage 4 智能体造环境与离线排练提供三维重建与物性孪生支撑
  - [安全控制（Safe Control）](depth-safe-control.md) — CLF / CBF / Safe RL 为 Stage 3 并发安全守卫提供可证明底层约束
  - [双/多机器人协作（Multi-Robot Collaboration）](depth-multi-robot-collaboration.md) — 与 Stage 5 多智能体产线协同规划及车队安全部署汇合

---

## 参考来源

- [Envisioning Agentic Robotics 论文全文归档](../sources/papers/envisioning_agentic_robotics_arxiv_2611_18359.md) · [项目页归档](../sources/sites/envisioning-agentic-robotics-roadmap.md) — Grid Robotics, arXiv:2611.18359
- [Towards Agentic Robots 综述全文归档](../sources/papers/towards_agentic_robots_arxiv_2610_20442.md) · [Awesome Agentic Robots 330 条索引](../sources/repos/awesome-agentic-robots-survey-index.md) — Qin et al., arXiv:2610.20442
- [SayCan 全文归档](../sources/papers/saycan_arxiv_2204_01691.md) — Ahn et al., arXiv:2204.01691
- [Code as Policies 全文与源码核对归档](../sources/papers/code_as_policies_arxiv_2209_07753.md) — Liang et al., arXiv:2209.07753
- [GaP 原文通读与实现复核](../sources/papers/gap_arxiv_2607_05369_full_reading_2026_11_15.md) · [VABAR 全文归档](../sources/papers/vabar_arxiv_2611_06881.md)
- [Apple AMP1 全文归档](../sources/papers/apple_amp1_arxiv_2611_09892.md) · [Harness VLA 全文归档](../sources/papers/harness_vla_arxiv_2607_08448_full_reading_2026_11_15.md) · [PEAR 全文归档](../sources/papers/pear_robot_use_rl_mit_2026.md)
