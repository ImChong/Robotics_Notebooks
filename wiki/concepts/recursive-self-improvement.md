---
type: concept
tags: [recursive-self-improvement, ai-auto-research, llm-agents, governance, anthropic, scaling]
status: complete
updated: 2026-12-24
related:
  - ./software-singularity.md
  - ../entities/paper-rsi-compass.md
  - ../entities/paper-terminal-rsi.md
  - ../entities/openai-research-acceleration-jagged-frontier.md
  - ../../roadmap/depth-rsi.md
  - ../queries/rsi-four-tier-five-pushes.md
  - ./ai-auto-research.md
  - ./embodied-scaling-laws.md
  - ./bitter-lesson.md
  - ../queries/real-robot-policy-autoresearch-harness.md
  - ../methods/aspire.md
  - ../methods/enpire.md
  - ../entities/karpathy-autoresearch.md
  - ./llm-robotics-control-interfaces.md
  - ../entities/paper-from-agi-to-asi.md
  - ../entities/sol-pi.md
  - ../entities/paper-metarsi-v1.md
  - ../entities/paper-rrsi-2609-24972.md
  - ../entities/awesome-rsi.md
  - ../entities/paper-self-refine-2303-17651.md
  - ../entities/paper-rsi-survey-2607-07663.md
  - ../entities/paper-last-ai-built-by-humans-rsi.md
  - ../entities/paper-neohorse-1.md
  - ../entities/paper-rsi-anything.md
  - ../entities/paper-robodoctor.md
  - ../entities/paper-harness2.md
  - ../entities/paper-duplexagent-rsi.md
  - ../entities/researchboost-agent.md
  - ../entities/paper-toward-self-improving-robotic-agents.md
  - ../entities/paper-aide2-recursive-self-improvement-ai-research-agents.md
  - ../entities/paper-self-improvement-memory-crsi.md
sources:
  - ../../sources/sites/hypervolve-m-rsi.md
  - ../../sources/sites/openai-research-acceleration-jagged-frontier-2026.md
  - ../../sources/blogs/wechat_datawhale_rsi_survey_2026-09-19.md
  - ../../sources/sites/anthropic-recursive-self-improvement.md
  - ../../sources/papers/ai_auto_research_survey_2605_18661.md
  - ../../sources/papers/rsi_survey_arxiv_2607_07663.md
  - ../../sources/papers/rrsi_arxiv_2609_24972.md
  - ../../sources/repos/awesome-rsi.md
  - ../../sources/sites/awesome-rsi-github-io.md
  - ../../sources/repos/awesome-embodied-self-improvement.md
  - ../../sources/papers/harness2_arxiv_2610_14224.md
  - ../../sources/papers/duplexagent_rsi_arxiv_2610_11299.md
  - ../../sources/papers/toward_self_improving_robotic_agents_preprints_202610_3088.md
  - ../../sources/papers/self_improvement_memory_arxiv_2611_18856.md
original:
  - ../../sources/sites/openai-research-acceleration-jagged-frontier-2026.md
  - ../../sources/sites/anthropic_rsi_when_ai_builds_itself_reading_rsi7k.md
summary: "递归自改进（RSI）指 AI 系统充分自主地设计并训练自己的后继者。Anthropic Institute（2026）用公开时程与内部工程数据论证：我们尚未到达、也非必然，但 AI 已在加速 AI 研发；完全 RSI 若出现，具身智能（机器人）被预期会跟随。判断/选题仍是人侧瓶颈。"
---

# 递归自改进（Recursive Self-Improvement）

## 一句话定义

**递归自改进（RSI）** 是：在足够算力下，AI 系统 **充分自主地设计、训练并部署自己的后继者**——不是「帮人写训练脚本」，而是把后继模型的规格与优化闭环从人类手里接过去。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RSI | Recursive Self-Improvement | 系统自主设计并训练后继者的极限情形 |
| METR | Model Evaluation & Threat Research | 公开任务时程基准；文内 50% 可靠时长约每 4 个月翻倍 |
| SWE | Software Engineering | SWE-bench 等代码修复基准；已近饱和 ≠ 会选题 |
| LOC | Lines of Code | 内部生产率代理；文内承认高估真实 uplift |
| Amdahl | Amdahl's law | 加速未覆盖的部分成为新瓶颈（如人审代码） |

## 为什么重要

[Self-Refine（2303.17651）](../entities/paper-self-refine-2303-17651.md) 用同一个 LLM 在推理期反复生成、反馈与改写当前输出，属于**不更新模型权重的有界自改进**，与此处自主设计训练下一代模型的 RSI 严格区分。

具身操作中的一个训练免费策略改进案例见 [RoboDoctor](../entities/paper-robodoctor.md)：它冻结低层策略，通过 Agent 调整控制组织、介入判断与经验复用。

1. **对本库读者：先分清「研究自动化」和「RSI」。** [AI Auto-Research](./ai-auto-research.md) 与 [karpathy/autoresearch](../entities/karpathy-autoresearch.md) 是 **人设目标、agent 跑实验**。[ENPIRE](../methods/enpire.md) / [ASPIRE](../methods/aspire.md) 同构，对象换成真机策略或控制程序。RSI 要求系统 **自己决定下一代模型是什么**。Anthropic 明确：还没到，判断与选题仍是人的比较优势。
2. **内部证据说明「做」已经极便宜。** 2026-05 合入生产的代码行 **>80%** 可归于 Claude；Q2 工程师 LOC/天约 2024 的 **8×**（LOC ≠ 质量）。实验微型环从 ~3× 加速到 ~52×。这意味着机器人研究里，**写 env/reward/脚手架的墙钟** 会继续塌缩，瓶颈滑向评测、真机 reset 与安全。
3. **具身跟随假设。** 文内情景 3：递归智能若出现，**机器人（embodied intelligence）可能迅速跟随**，走类似能力升、成本降的路径——但药监、选举、信任仍按人类时间走。不要把「实验室算力速度」读成「明年工厂全自动」。
4. **Grounded RSI（产业叙事对照）。** [Axis 可组合能力库](../entities/axis-composable-capability-library.md)（2026-09-25）把 **部署策略在真机产生的少量成功 rollout** 与仿真数据 **共训** 称为 robotics 语境下的 RSI：报告真机成功率约 **22%→52%**，属于 **有界、数据闭环** 而非「自主设计下一代模型架构」。与上文四层标准对照，更接近 **持久改进 + 真机 co-training**，仍 **不是** ignition。
5. **治理含义与单边暂停。** 作者认为可信全球放慢需要可验证停训；单边暂停只换领跑者。本库不展开军控，只把这条标成「能力叙事旁的约束」。

## 核心原理

### OpenAI 研究加速测量：当前是人机协作，不是完全 RSI

[OpenAI《Research acceleration: The jagged frontier》（2026-11-18）](../entities/openai-research-acceleration-jagged-frontier.md) 将 AI 研发拆成投入、研究过程与产出三层。其内部估计显示 2–4 小时任务无人工介入成功率由 2026-03 的 23% 增至 2026-10 的 46%，但监控训练（79%）与编写推理服务栈（25%）存在巨大差异；研究人员仍主要负责提出关键想法、审核实验及采纳。代码行数和实验次数只是活动代理，OECI 上升也不是 agent 驱动科研提速的因果证明。此证据支持「研究自动化正在加深」的现状，不支持宣称已经自主设计、训练后继模型的 ignition。


### 四层 RSI 标准（与五次推进）

[Datawhale RSI 科普综述](../queries/rsi-four-tier-five-pushes.md) 用可观察标准把常见混读拆开：

| 层 | 名称 | 2026 文内状态 |
|----|------|----------------|
| 1 | 持久改进（权重/记忆/harness/流程） | 已有较直接证据 |
| 2 | 有界 RSI（边界内 propose–eval–accept） | AIDE² 等阶段性信号 |
| 3 | ignition（更会设计下一轮改进） | 尚无充分公开证据 |
| 4 | 稳健可控（隐藏评测、对齐、审计） | 远未解决 |

**会自我改进 ≠ 会自我加速。** OpenAI **RSI Index**（GPT-5.6 Sol 57.9%）衡量「参与改进 AI」的研发能力，不是 ignition 证明。具身侧 [Motus2](../entities/paper-motus2.md) 等属于第五次推进中的 **有界权重级闭环**，详表见 query 页。

### 还差哪一块

Anthropic 把 internally 的工作分成工程（写代码、训模型）与研究（选实验、读结果、定下一步）。Claude 已能在 **目标给定** 时匹配或超过熟练人类执行实验；在 **开放式任务** 上 2026-05 会话成功率约 76%（六个月 +50 pt）。仍弱的是：**选什么问题、信哪张图、何时停**。这与 Auto-Research 综述「结构化+可核验则强，开放判断则骤降」同构。

```mermaid
flowchart LR
  h[人类：选题 / 品味 / 问责]
  a[Agent：实现 / 跑实验 / 写代码]
  m[后继模型]
  h --> a
  a --> m
  m -.->|尚未闭合| h
```

完全 RSI = 上图虚线变成实线，后继规格不再经人手。中间态（作者认为更可能）是：人继续定方向，每人 steer 的实验量复合增长，直到 **人审** 成为 Amdahl 瓶颈。

### 怎么读内部数字

| 数字 | 宜读成 | 不宜读成 |
|------|--------|----------|
| 8× LOC/工程师/天 | 方向：产出加速；拐点在 Claude 能自己跑代码之后 | 8× 科学发现或 8× 对齐进展 |
| \>80% 行由 Claude 写 | 实现层已高度代理化 | 人类不再理解系统 |
| 主观 4× | 与其它观察同向；作者认为高估 | 已校准的因果效应 |
| 52× 训练脚本加速 | 固定目标的优化环变强 | 真实预训练墙钟 52× |
| 弱监督强模型收回 97% 差距 | 给定地板/天花板与打分器时 agent 可搜实验 | 已转移到生产模型；人类已退出选题 |

公开侧：METR 时程翻倍、SWE-bench / CORE-Bench 饱和，说明 **长程软件与复现** 在涨；它们不测量「该研究什么」。

### 三个情景（压缩）

1. **失速 + 扩散：** 指数实为 S 曲线，或能源/芯片卡住。作者判为最不可能。即使能力冻结，今日模型的扩散仍会改经济（文内：漏洞发现已快过修补）。
2. **复合效率、人仍掌舵：** 最可能。组织要学会拆 Amdahl 瓶颈（代码审查、想法过载）。
3. **完全 RSI：** 进度≈算力与算法效率。对齐可能被后继者改善或在代际复合恶化。机器人被预期跟随，但社会时钟不跟随。

### Harness 自进化的正则化：RRSI

[RRSI（arXiv:2609.24972）](../entities/paper-rrsi-2609-24972.md)研究的是**冻结模型周围的 agent harness**：它不把可编辑对象缩小到某几个提示词，而是保留 prompt、工具、工作流、记忆等开放编辑空间，约束搜索提案与候选接纳。提案侧逐步减少单个候选可打包的改动数，并把完整修改历史交给提案器；筛选侧先排除基准泄漏，再要求候选超过基线噪声区间、用实测收益支付额外 token 成本，并移除近期不再贡献收益的组件。

这使 RRSI 落在**有界 harness RSI**：被优化的是脚手架，底座模型保持冻结。项目页报告演化集与未见基准都有平均提升，同时策略 token 成本低于无正则化搜索；这说明迁移与成本可以同时作为 accept 条件，不等于模型权重本身变强。官方 [Google Research 仓库](../../sources/repos/rrsi.md)包含可运行搜索框架与三类 benchmark adapter；复现仍需要配置模型服务、各 benchmark 的独立运行环境与评测凭证。

### 预测式世界模型辅助的任务级 RSI：RSI-Anything

[RSI-Anything](../entities/paper-rsi-anything.md) 将 **Propose → Predict → Select → Evaluate → Learn → Retain** 用于代码修复、GUI 与科学任务：世界模型先预测候选后果，真实任务评估再为策略/工作流更新提供反馈，按需适配的模型组件需通过兼容性检查。其 CodeContests 消融在近似预算下由静态候选选择 26.3% 提升至预测选择 29.2%，再到模型适配后的 31.2%。这属于**有界任务闭环**：优化对象可只是 policy/workflow，且多轮联合改进仍待验证；它不构成系统已自主设计、训练并部署完整后继模型的证据。实现和实验边界见[官方仓库归档](../../sources/repos/rsi-anything.md)。

### 具身自我改进：按可执行能力增量分级

[Awesome Embodied Self-Improvement](../../sources/repos/awesome-embodied-self-improvement.md) 将范围限定为机器人、具身智能与 Physical AI 的部署后自我改进，并用「改进后是否新增一个此前无法执行的动作/技能」划分能力层级：L1 只在当前 episode 生效、重置即归零；L2 能跨 episode 保留，但只改善已有能力的记忆、调度或参数；L3 持久增加此前做不到的可执行技能；L4 改进产生改进的诊断、验证或晋级机制。清单 README 当前列出 45 项工作、3 个 benchmark 与 4 篇综述，前沿集中在 L3；PhysEvo 触及 L4 下界，但完整的物理 AI L4 仍开放。

这套判据适合补充宏观 RSI 与 agent 层清单：它把具身研究中的「自进化」落到可检查的技能集合变化上，也避免把在线纠错、长期记忆、权重更新或论文自称 RSI 自动等同于能力扩张。条目按 README 的一次性策展快照理解；具体方法、真机/仿真条件、验证强度与代码开放状态仍应回到各自论文和官方仓库核验。

**另一套不可混同的证据分级：** [Toward Self-Improving Robotic Agents（2026）](../entities/paper-toward-self-improving-robotic-agents.md) 从 162 项机器人操作研究的「构造→保留→测得操作增益→独立重复获取」出发，提出 **L1–L5 实证证据等级**（9/18/70/65/0）；其中 L5 额外要求迁移、旧任务保持和人力/物理 reset 成本核算。它衡量**论文已证明什么**，不是上文按**能力增量**划分的 L1–L4，请勿因编号相近而套用。

## SIM：可继承改进原因的持续 Harness 级 RSI

[Self-Improvement Memory（SIM，arXiv:2611.18856）](../entities/paper-self-improvement-memory-crsi.md) 指出：把已演化的 harness **作为单一最终产物**移植到新模型或任务时，修改背后的根因、预期与实测被丢掉，会损害后续的延续优化。SIM 把每个根因的多次修改理由、评测前预测、评测后结果、模型与数据上下文记成可追加的结构化记忆，并同时供优化器的 proposer 与 selector 读取。它改的是**权重冻结的 agent harness**，不是模型权重。

论文的跨模型 Workspace 对照中，源 harness 直接迁移使起点由 73.89 降至 68.41；同一起点再优化 10 轮，完整 SIM 为 **84.75**，仅继承 harness 为 **73.42**。此外十组独立编程配对实验有 9 组更好，平均提升 **2.36** 分。**注意两组实验的重复次数与评测口径不同**；证据仅覆盖 harness 接口兼容的文本/编程/工作台/工程设计任务，尚无机器人真机实验。原始资料见[论文精读归档](../../sources/papers/self_improvement_memory_arxiv_2611_18856.md)与[官方项目页归档](../../sources/sites/self-improvement-memory-sim.md)。

## Harness²：冻结模型的 Harness 层 RSI

[Harness²](../entities/paper-harness2.md) 把模型权重保持冻结，仅让 agent 修改周围的八类 harness 文件；单任务以 Propose–Probe–Compose 比较参考与候选执行，跨任务再将有证据的经验保存到改进库。它展示的是 **harness 层的持久改进**，不等于模型权重自我训练，也不证明机器人任务迁移。论文在 WorkBuddy-Bench、JobBench 和法律 LAB 上评测；执行轨迹差异并非正确性证明，且模型驱动实验仍有调用成本与 rubric 网络泄漏风险。原始资料见[论文来源归档](../../sources/papers/harness2_arxiv_2610_14224.md)、[项目页](../../sources/sites/harness2.md)和[源码仓库](../../sources/repos/google-research-harness2.md)。

## DuplexAgent-RSI：全双工语音协作的 Harness 层 RSI

[DuplexAgent-RSI](../entities/paper-duplexagent-rsi.md) 将全双工交互模型留在实时对话通道，把长程推理和编码委派给后台代理，并将任务策略、任务解析、等待反馈、执行、结果交付与共享记忆拆成六个 harness 模块。Duplex-Harness-RSI 用定时对话考试产生有归因的失败 trace，由 Exam Planner 规划下一轮测试、Harness Editor 定向修改，再用配对评估和独立 protection set 决定是否保留；论文活动中附件模型权重固定。

这比“连续改 prompt”多了**任务状态和发言时序**这一明确优化对象。VoiceChat 的十轮 checkpoint 在固定核心上从 54.6 升至 85.3，Qwen-Realtime 经八个保留版本从 47.1 升至 84.8；结果属于两个独立交互附件上的 harness 评测。项目页截至 2026-10-22 标注代码即将发布，尚无公开仓库，故此工作目前是可阅读的案例，非可复现的软件实现；语音协作结果也未验证机器人真机迁移。

## 工程实践

对 **机器人研究自动化**（本库真正能用的一层）：

| 做法 | 说明 |
|------|------|
| 把目标与验证写死 | 与 [autoresearch](../entities/karpathy-autoresearch.md) 一样：固定 metric 与预算，才允许 agent 改训练脚本 |
| 真机先做 EN | [autoresearch harness 指南](../queries/real-robot-policy-autoresearch-harness.md)：没有自动 reset/verify，RSI 叙事帮不上忙 |
| 程序技能 vs 权重 | [ASPIRE](../methods/aspire.md) 把经验放进技能库；Embody 的「LLM 训 PPO」仍弱于写控制器——RSI 不会自动修好 reward hacking |
| 人保留选题 | 即使 80% 代码是模型写的，评测协议、安全限与「这个问题该不该做」仍应是人的门 |
| 读厂商自报时打折 | LOC、主观倍数、内部 judge 都有偏；对外只当方向信号 |

## 局限与风险

- **一手来源是当事实验室。** 生产率与成功率不可外部复现；wiki 只编译公开论述，不背书数字精度。
- **SWE-bench 饱和 ≠ 会做机器人科研。** 修 issue 与设计 [Sim2Real](./sim2real.md) 协议不是同一能力。
- **RSI 不是时间表。** 文内 20XX 带问号；情景 1 仍可能。
- **具身跟随是预期不是定律。** 递归智能不自动给接触力、延迟与安全认证；见 [LLM 控制接口](./llm-robotics-control-interfaces.md) 的物理瓶颈。
- **加速未覆盖部分更危险。** 代码变多而理解变少（文内员工引言）；真机上这会变成不可复现的危险策略。

## Hypervolve M-RSI：方法与评测分开看

[官方技术博客](../../sources/sites/hypervolve-m-rsi.md)描述两条循环：固定研究者做下游任务，外循环再依据实验记录改进研究流程。博文冻结研究者自身模型权重；训练下游模型与更新研究者自身不是一回事。另见 [RSI-Compass](../entities/paper-rsi-compass.md)：它区分固定研究者的表现、一次改进后的重新评估，以及在留出任务上对照下一轮改进幅度。前两项有 v0.1 结果，第三项不能用公司案例代替。

## 关联页面

- [AdaRSI](../entities/paper-adarsi.md)：先修执行框架，再用临时微调实验筛选确实能改善子步骤的示范。

- [Terminal-RSI](../entities/paper-terminal-rsi.md)：验证重跑轨迹写入 actor、继承 critic 后精炼策略；与只改 harness 的迭代分开。

- [十篇 RSI 论文阅读索引](../overview/rsi-ten-papers-2026.md) — 横向核对科研执行、程序进化、元级改进、技能记忆和外推验证。

- [AIDE²：AI 研究智能体的递归自我改进](../entities/paper-aide2-recursive-self-improvement-ai-research-agents.md) — 固定预算、私有 held-out 评分下迭代改写研究 agent 的 harness；七次候选通过门控，但 ignition test 未证实递归加速，不能外推为真机机器人自主进化。

- [Toward Self-Improving Robotic Agents（162 项研究综述）](../entities/paper-toward-self-improving-robotic-agents.md) — 执行/获取双轨、能力谱系与 L1–L5 实证证据审计（不同于能力增量等级）。

- [Darwin Gödel Machine（DGM）](../entities/paper-darwin-godel-machine.md) — 冻结基础模型下，以开放式版本档案与编程基准验证 Agent 代码自改；区分 harness 级 RSI 与模型权重级 RSI。
- [Gödel Agent（ACL 2025）](../entities/paper-godel-agent.md) — 在 Python 运行时自省、动态修改 solver 与自改逻辑的早期自指 agent；属于 harness 级实验，不等于完全模型级 RSI。

- [ResearchBoost-Agent：冻结判官驱动的训练代码优化](../entities/researchboost-agent.md) — 真实可运行的有界 AI4AI/Infra 性能改进实例；与自主设计、训练完整后继模型的完全 RSI 不同。

- [RSI 纵深路线](../../roadmap/depth-rsi.md) — Stage 0–5 学习路径（判别边界 → 持久改进 → 权重级有界闭环 → 打分器与验证锚 → harness 进化 → ignition 与治理）
- [软件奇点（Software Singularity）](./software-singularity.md) — Boris Cherny 的窄义概念（构建软件快于规划软件）；原文显式区分**产品开发加速**与**模型研究 RSI**，不宜混同为 ignition 证据
- [RSI 四层标准与五次边界推进](../queries/rsi-four-tier-five-pushes.md) — 记忆→权重→打分→harness→研究过程的技术史与 2026 信号
- [AI Auto-Research](./ai-auto-research.md) — 学术全生命周期自动化；人机共治与 RSI 的当前距离
- [真机策略 autoresearch 闭环](../queries/real-robot-policy-autoresearch-harness.md) — 物理世界能自动化的前提
- [ASPIRE](../methods/aspire.md) · [ENPIRE](../methods/enpire.md) — 机器人侧的 agent 研发自动化，不是模型自训练后继者
- [具身规模法则](./embodied-scaling-laws.md) · [Bitter Lesson](./bitter-lesson.md)
- [From AGI to ASI 白皮书实体](../entities/paper-from-agi-to-asi.md) — 另一条「能力跃迁」论述，勿与 RSI 机制混读
- [SoL-Pi](../entities/sol-pi.md) — 「先让 harness 更省再 scale RSI」的工业实例；efficiency for efficiency 愿景
- [Awesome RSI](../entities/awesome-rsi.md) — agent 层 RSI 方法/基准策展（artifact × mode 索引）
- [RSI Survey（2607.07663）](../entities/paper-rsi-survey-2607-07663.md) — 1,250 篇机制 taxonomy + 验证层级 + 开源语料
- [The Last AI Built by Humans（2609.11873）](../entities/paper-last-ai-built-by-humans-rsi.md) — 五级自治与 HCI；是证据框架，不代表递归闭环已实现
- [Dream-RSI（2609.14858）](../entities/paper-dream-rsi.md) — discovery history 作 exact replay「世界」；exploration 层 dreaming RSI + evolving worlds pool
- [Axis 可组合能力库（Grounded RSI）](../entities/axis-composable-capability-library.md) — 真机 rollout 共训后继策略的产业实验摘要
- [NeoHorse-1（2609.08183）](../entities/paper-neohorse-1.md) — 文本 agent routing harness 上的 evaluation–selection–update 原型（权重开源，训练 flywheel 未公开）
- [RSI-Anything（2610.13912）](../entities/paper-rsi-anything.md) — 世界模型预测参与候选筛选、任务反馈更新及组件兼容检查的跨任务闭环
- [DuplexAgent-RSI（2610.11299）](../entities/paper-duplexagent-rsi.md) — 全双工语音协作的模块化 harness 改进闭环

## 参考来源

- [Toward Self-Improving Robotic Agents：综述全文与计数归档](../../sources/papers/toward_self_improving_robotic_agents_preprints_202610_3088.md)

- [RSI Survey 论文归档（arXiv:2607.07663）](../../sources/papers/rsi_survey_arxiv_2607_07663.md)
- [The Last AI Built by Humans 论文归档（arXiv:2609.11873）](../../sources/papers/last_ai_built_by_humans_2609_11873.md)
- [Theseus Lab 项目页归档](../../sources/sites/last-ai-built-by-humans-rsi.md)
- [官方 Awesome RSI 清单归档](../../sources/repos/theseus-labs-awesome-rsi.md)
- [Datawhale RSI 科普综述（2026-09-19）](../../sources/blogs/wechat_datawhale_rsi_survey_2026-09-19.md)
- [When AI builds itself（Anthropic Institute 归档）](../../sources/sites/anthropic-recursive-self-improvement.md)
- [AI Auto-Research 综述策展](../../sources/papers/ai_auto_research_survey_2605_18661.md)
- [Awesome RSI 仓库归档](../../sources/repos/awesome-rsi.md)
- [Awesome RSI 站点归档](../../sources/sites/awesome-rsi-github-io.md)
- [RSI-Anything 技术报告归档](../../sources/papers/rsi_anything_arxiv_2610_13912.md)
- [DuplexAgent-RSI 论文归档（arXiv:2610.11299）](../../sources/papers/duplexagent_rsi_arxiv_2610_11299.md)

## 推荐继续阅读

- 原文：<https://www.anthropic.com/institute/recursive-self-improvement>
- METR 任务时程（文内主公开锚点）
- Kong et al., *AI for Auto-Research* — [arXiv:2605.18661](https://arxiv.org/abs/2605.18661)
- Chen et al., *Recursive Self-Improvement in AI* — [arXiv:2607.07663](https://arxiv.org/abs/2607.07663) · [语料仓库](https://github.com/deepgrounding/recursive-self-improvement)
- [Awesome RSI Methods 页](https://prism-shadow.github.io/awesome-rsi/#methods) — 按 artifact 筛选 agent 自进化文献

## 视觉智能体：区分适配、资源留存与更新器改进

[Vision in the Era of Agents](../entities/paper-vision-era-agents-rsi.md) 把任务内修订设为 L1，固定更新器带来的模型/框架资源留存设为 L2，把后轮实际使用修订后的更新器定义为 L3。这里的 L3 不要求元改写程序自身变化，亦不证明递归加速；因果判断需要匹配经验、计算预算和留出验证。
