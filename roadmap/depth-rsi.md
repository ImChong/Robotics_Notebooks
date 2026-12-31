# 递归自我改进（RSI）

**首屏导读**：

- **为谁**：想让研发闭环自己变强、并用到机器人上的人。
- **路径**　Stage 0 判别边界 → Stage 3 确定评测 → 按改进对象选读记忆、权重或工作流 → Stage 5 研究过程与治理。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；与[具身数据纵深](depth-embodied-data.md)构成"改数据 / 改改进机制本身"的姊妹路线。

## 按目标选读

<a id="study-guide"></a>

- **起步**　准备一条可复跑基线和独立判分器。读[递归自我改进](../wiki/concepts/recursive-self-improvement.md)，先区分本轮任务得分与下一轮改进能力。
- **任务选读**　按[评测协议](#lab-d09)锁定调试、筛选与盲测三份清单。只改记忆读 Stage 1，只改流程读 Stage 4。T2 检查候选选择记录，一旦用盲测反馈筛选候选，就废弃此次评测并另留盲测集。
- **研究复现**　参考 [ReMe](../wiki/entities/paper-reme-procedural-memory.md)，从固定经验库改为按使用成效淘汰经验。固定模型、检索预算和起始库，在同一批新布局上，失败重复率是否降低？
- **带回主线**　给 [M12](motion-control.md#module-m12) 交冻结版本、逐任务配对结果与回退原因，单列受益任务和退化任务。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>判别边界<br/><em>四层标准 · artifact 维度</em>"]
  S1["<b>Stage 1</b><br/>持久改进<br/><em>记忆 · 技能库 · 可回退</em>"]
  S2["<b>Stage 2</b><br/>权重级有界闭环<br/><em>自生成数据 · 真机自进化</em>"]
  S3["<b>Stage 3</b><br/>打分器与验证锚<br/><em>AI 持红笔 · reset/verify</em>"]
  S4["<b>Stage 4</b><br/>harness 进化<br/><em>提示 · 工具 · 工作流</em>"]
  S5["<b>Stage 5</b><br/>研究过程与 ignition<br/><em>选题 · 证据分级 · 治理</em>"]

  S0 --> S3
  S3 --> S1 --> S5
  S3 --> S2 --> S5
  S3 --> S4 --> S5
  S3 --> S5

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5 stage
```

## 这条路径怎么用

- 目标读者是已经在用 coding agent 改训练脚本 / 改控制程序、开始想"能不能让这条闭环自己转起来"的人——主战场是研发流程本身，机器人侧的落点是真机策略与控制程序的自改进
- RSI 问的不是"AI 能不能帮我造更好的 AI"，而是 **改进后的系统是否更会完成下一次改进**；它不替代数据供给（那是 [具身数据纵深](depth-embodied-data.md)），也不替代部署期上下文适应（那是 [ICL 纵深](depth-icl.md)）
- **先读 Stage 0 再读论文**：2026 年"自进化""agent 自我改进""研发提速"同时指记忆留存、权重更新、harness 搜索与研究执行四类完全不同的东西，不先钉死四层标准与 artifact 维度，新闻与论文会被混成一锅
- 本路线的核心方法多在 agent / LLM 侧，机器人侧证据稀疏且多为闭源自报——**每个阶段都要求做一次证据分级**，这是本方向最容易翻车的地方
- 每个阶段都有前置知识、核心问题、推荐做什么、推荐读什么、学完输出什么

**和主路线的关系：**
- 本路线挂在主路线 L7（出口层：工程化与研发效率）之外的元层面：它改的是"你怎么做机器人研究"，不是某个控制器
- 起点是 EURISKO（Lenat，1983）这一支"程序自己改启发式"的前史；真正可用的一层从 2023 年之后的 agent 自进化工作开始
- 机器人侧强依赖 [具身模型测评纵深](depth-embodied-eval.md)（没有可信评测就没有 accept 门）与 [Sim2Real 纵深](depth-sim2real.md)（仿真里的自进化增益能不能落真机）

**具身案例补充：** [WorldScape R²SI](../wiki/entities/manifold-worldscape-r2si.md) 报道展示内层执行 Agent 与外层改进 Agent 的 Skill / WSP 更新闭环；RoboDojo 排名和实验数字尚无独立核实，详见实体页。

<a id="lab-d09"></a>

### 先定评测，再让系统改一处

读完 Stage 0，先到 Stage 3 写验收规则，再按改进对象选一行。用 [M12 取放](motion-control.md#module-m12)的抓空和放偏做调试样例。所有版本都由独立的物体状态判定任务是否完成，保留原版供回退。

| 允许改动 | 固定项与配对指标 |
|---|---|
| 记忆或技能库 · Stage 1 | 冻结权重，同一布局分别启用、清空记忆，比较成功率和试错次数 |
| 权重 · Stage 2 | 固定执行程序和训练预算，在新布局测收益，在旧任务测遗忘 |
| 打分器 · Stage 3 | 固定一批含失败的轨迹，对照独立标签，分别数误报完成和漏报完成 |
| 提示或工具流程 · Stage 4 | 冻结模型、权限与重试上限，统计完成率、工具调用次数和耗时 |
| 改进流程本身 · Stage 5 | 给两版改进器相同的起始策略、新问题和计算预算，比较下一轮产生的策略相对起点的增益 |

按[源轨迹](depth-embodied-data.md#lab-d34)和场景分组，预先锁定三份互斥清单。**调试集**可读失败日志。**筛选集**只向搜索过程返回预定指标，限制查询次数，按预先写定的主指标、成本上限和安全否决项决定接受或回退。**盲测集**由独立评测方保管，选定候选并冻结代码、参数和规则后，与原版配对测一次。若据此再修改，下一次结论需另取新盲测集。

**T2 验收**　交可复跑的版本选择记录，注入一次同源跨组和一次超预算候选，分别验证拒绝与回退。**T3** 再在仿真中扰动目标位置，按[配对报告](depth-embodied-eval.md#lab-d27)交盲测结果和失败回放。若筛选分提高而盲测退化，保留原版，检查搜索次数与任务分布。单次净收益无法证明递归加速。

---

## Stage 0 判别边界：四层标准与 artifact 维度

**先把"改的是什么（artifact）"与"到了哪一层（1–4）"钉成两个正交坐标，再读论文，否则 Reflexion 的记忆、STaR 的权重与 DGM 的 harness 会被一起标成 RSI。**

### 前置知识
- 会用一个 coding agent 跑完整任务（读代码 → 改 → 跑测试 → 提交）
- 对 RL / 模仿学习的训练–评测循环有使用级直觉

### 核心问题
- **四层标准**：① 持久改进（变好是否留下）→ ② 有界 RSI（固定边界内 propose–eval–accept 多轮）→ ③ ignition（新版本是否更会改进）→ ④ 稳健可控（增益可迁移、可审计）；文内 2026 判断是 1–2 有较直接证据、3 尚无充分公开证据、4 远未解决
- **artifact 维度**：被改的是 **记忆 / 权重 / 打分器 / harness / 研究过程** 中的哪一个——这决定了增益能不能迁移（harness 分涨 ≠ 底座变强）
- **会自我改进 ≠ 会自我加速**：OpenAI RSI Index（GPT-5.6 Sol 57.9%）衡量"参与改进 AI"的研发能力，不是 ignition 证明
- 常见混读：把"研发提速""自生成数据训练""agent 自进化"直接读成 RSI 已实现

### 推荐做什么
- 把手上收藏的 8–10 篇"self-improving / 自进化"工作填进 **artifact × 层级** 两维表，标注它改了什么、accept 由谁把门
- 对自己的场景写一句话：我想自动化的是 **执行** 还是 **判断**？——想自动化判断的，先回到 Stage 0 重读四道门

### 推荐读什么
- [Physical2RSI 综述（arXiv:2610.29677）](../wiki/entities/paper-physical-ai-rsi-survey.md) — 四级证据区分、物理 R1/R2 两轮因果试验与冻结修复知识；所审阅真机研究尚未隔离递归收益。
- [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md) — 本路线的判别底座：四层表、五次推进与 2026 信号读法
- [递归自改进（宏观）](../wiki/concepts/recursive-self-improvement.md) — Anthropic 的完整 RSI 定义、内部生产率数字与三情景；含"具身跟随"假设
- [RSI 全谱系 survey（arXiv:2607.07663）](../wiki/entities/paper-rsi-survey-2607-07663.md) — 1,250 篇文献的 **改进对象 × 闭环程度** 两轴 taxonomy，把有界 self-refinement 与开放式 RSI 切开；语料与脚本已开源
- [Awesome RSI](../wiki/entities/awesome-rsi.md) — 50+ 方法 / 29 基准按 **artifact × mode** 策展，是查证归类的索引入口
- [AI Auto-Research](../wiki/concepts/ai-auto-research.md) — 研究全生命周期自动化：与 RSI 相邻但不同的问题设定
- [十篇 RSI 论文阅读索引](../wiki/overview/rsi-ten-papers-2026.md) — 对照每项的改进对象、验证信号和可留存产物；每篇保留唯一详情节点
- [具身智能分级 LoEI](../wiki/entities/paper-levels-of-embodied-intelligence.md) — 用冻结更新的匹配对照和跨班次未见任务，区分固定能力、可留存自练与学习程序改进
- [Vision in the Era of Agents](../wiki/entities/paper-vision-era-agents-rsi.md) — 按经验改变当前工作流、持久资源还是更新器，核对视觉智能体进化的不同证据
- [Envisioning Agentic Robotics（§6.2.4）](../wiki/entities/paper-envisioning-agentic-robotics.md) — 从机器人真实物理经验区分即时适配、跨任务保留增益和改进程序本身的 RSI；强调 held-out 无回归验证
- [Limit of RLVR：模型到底学会了新推理吗？](../wiki/entities/paper-limit-of-rlvr.md) — 用 pass@1 与大 k 可解题覆盖拆解“权重后训练变强”的证据；**仅有 LLM 二元 RLVR 研究证据**，是评估 RSI 能力边界的反例读物
- [The Last AI Built by Humans（五级改进自治 + HCI）](../wiki/entities/paper-last-ai-built-by-humans-rsi.md) — arXiv:2609.11873，用 Headroom-Closed Index 判定系统是否从执行改进走向递归元改进（概念框架）

### 学完输出什么
- 一张 artifact × 层级对照表，新论文拿来能一句话归格
- 一段能讲给同事听的区分：我们在做的是第几层、accept 的门在谁手里

---

## Stage 1 持久改进：让改进留下来（记忆与技能库）

**第一层的全部要求只有一条：这次变好必须能留到下一次；单次 CoT 更好但不落盘，不算改进。**

### 前置知识
- Stage 0 的对象分类与 Stage 3 的筛选规则
- 会写 agent 的工具调用与外部状态存储（文件 / 向量库 / 技能库任一）

### 核心问题
- **记忆级自改进**：Reflexion 把失败反思写成跨任务情景记忆（HumanEval pass@1 91%），但 **参数不变**——移除记忆即回原形，这是它的能力边界
- **技能库是机器人侧的对应物**：ASPIRE 把验证修复过的控制程序蒸馏进可扩展技能库，后续任务以 in-context 技能加速适应，经验以 **代码** 而不是权重的形式留存
- **可回退性**：程序 / 记忆级改进天然可 diff、可回滚，这是它相对权重级闭环的最大工程优势
- **失败的留存比成功更值钱**：能被复用的是"什么后果不好"，而不是一条成功轨迹

### 推荐做什么
- 给自己的 agent 加一层最小持久层：把每次 propose–eval 的结果（含失败原因）落盘，跑 10 轮看第 10 轮是否明显优于第 1 轮
- 机器人侧做一次技能库实验：把一个调通的控制程序参数化存起来，换一个近邻任务，统计 token 与试错次数是否下降

### 推荐读什么

- [GenericAgent](../wiki/entities/paper-genericagent.md) — 分层记忆与可执行 SOP 复用，报告重复任务 token 降幅，未更新底座权重。
- [ASPIRE](../wiki/methods/aspire.md) — 逐原语多模态 trace + 进化搜索 + 技能库蒸馏；LIBERO-Pro / Robosuite / BEHAVIOR-1K 上超 CaP-Agent0 与 VLA 基线
- [SIMON](../wiki/entities/paper-simon-agentic-humanoid.md) — 将人形全身参考的物理执行失败写成经验证的经验与参数化技能，在新会话清空场景记录后测首试迁移。
- [WBC-Agent](../wiki/entities/paper-wbc-agent.md) — 在固定全身控制器之上扩大程序技能库，按独立成功判据与依赖回归门筛选持久改进。
- [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md) 第一次推进— Reflexion 谱系与"参数不变"的边界
- [karpathy/autoresearch](../wiki/entities/karpathy-autoresearch.md) — 三文件最小闭环：固定预算 + 固定 metric 的 keep/discard，人类迭代 program.md 作为可读技能层
- [数据飞轮](../wiki/concepts/data-flywheel.md) — 经验留存的数据侧同构机制
- [SEEK](../wiki/entities/paper-seek.md) — 固定多模态模型，持久积累执行动作及其效果以改进程序策略。
- [ReMe：动态程序性记忆](../wiki/entities/paper-reme-procedural-memory.md) — 成功/失败轨迹提炼经验，按场景检索并按使用成效淘汰；仅外部记忆级改进，论文无机器人真机评测
- [STRATA：三层结构化经验图](../wiki/entities/paper-strata-experience-graphs.md) — 成功/失败经验归纳、压力式遗忘与反向任务负迁移；只改变外部经验，不改变权重
- [Kytheros Strata MCP 记忆](../wiki/entities/kytheros-strata-mcp-memory.md) — 质量门控的跨会话技术决策和故障复用
- [Jeremy Kamber Strata Memory](../wiki/entities/jeremykamber-strata-tiered-memory.md) — 按时间/访问频率将记忆在热/温/冷层间迁移，学习规则式维护与可恢复归档

### 学完输出什么
- 一条跑得起来的 propose–eval–persist 最小闭环（可回滚、有日志）
- 一句话答辩：我的改进存在哪里、怎么回退、删掉它系统会退回什么水平

---

## Stage 2 权重级有界闭环：自生成数据与真机自进化

**从这一层开始改的是参数：系统自己造数据、自己更新权重，但边界（任务分布、评估器、安全限）仍由人冻结。**

### 前置知识
- Stage 0 的对象分类与 Stage 3 的筛选规则。需要复用技能库时再补 Stage 1。
- 训过一个 BC / VLA 策略或做过一次 RL 后训练（[模仿学习纵深](depth-imitation-learning.md) 或 [RL 运动控制纵深](depth-rl-locomotion.md) 中段水平）

### 核心问题
- **自生成数据 → 权重**（STaR / SPIN 谱系）：目标分布与过滤规则仍是人定的，所以它是 **有界 RSI** 而不是开放式
- **模型坍缩风险**：自训练数据分布收窄会让能力静默退化，必须有外部数据或外部锚定期校验
- **机器人侧的有界权重闭环**：Motus2 把策略 / 仿真器 / 评估器收进同一套共享参数，用 DiffusionNFT + Best-of-N 闭"想象后果 → 打分 → 改策略"；MBRL + Planning 在 Put Phone / Multi-Finger 上把宏平均从 **65% → 75%**，但 simulator / evaluator 在 MBRL 阶段是 **冻结** 的
- **车队级持续改进**：LWD 用 DIVL + QAM 把部署中的成功 / 失败 / 人为干预轨迹变成单一 generalist VLA 的 offline-to-online 后训练——这是"部署不是训练终点"的真机版本
- **别把这一层读成递归加速**：闭环能净正地转几圈 ≠ 下一圈因为上一圈而转得更快

### 推荐做什么
- 在自己的任务上跑一次有界闭环：固定评估器与任务集，让 agent 只改训练配置，记录 **每轮增益** 曲线而不是只看终值
- 在筛选集的旧任务上检查第 N 轮是否出现自评分上涨、独立评分下降。按[三份清单](#lab-d09)保留最终盲测。

### 推荐读什么
- [AuroRUA](../wiki/entities/paper-aurorua.md) — 从失败根因回滚仿真快照，审核引导采样后去提示监督微调；权重级有界改进，仿真评测源码公开，完整训练与真机资源仍待发布。
- [WISER-RL](../wiki/entities/paper-wiser-rl.md) — 单条人工示范启动，借助冻结外部模型补采，再把经验写入可独立执行的策略；注意人工复位和外部模型预算。
- [LWD](../wiki/methods/lwd.md) — 车队级 offline-to-online：异构部署经验 → 单一通用策略持续改进
- [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md) 第二次推进— STaR / SPIN 与"目标分布仍人类"的边界
- [具身规模法则](../wiki/concepts/embodied-scaling-laws.md) · [Bitter Lesson](../wiki/concepts/bitter-lesson.md) — 规模与结构之争的背景读法
- [SPIN：Self-Play Fine-Tuning](../wiki/entities/paper-spin-self-play-fine-tuning.md) — ICML 2024 的语言模型有界权重迭代基线：旧模型生成负例、SFT 参考数据作外部锚、SPINTrainer 对比优化；非机器人自博弈实验
- [Terminal-RSI](../wiki/entities/paper-terminal-rsi.md) — Stage 2 终端权重迭代对照：重写验收轨迹与继承价值模型交替，严格完成与过程分开看；不是机器人评测。
- [TT-RSI](../wiki/entities/paper-tt-rsi-2611-30965.md) — Stage 2 语言模型对照：相邻解答经冻结教师蒸馏，比较无标签适配、未见题迁移与纠错/破坏率，无真机结论。
- [Motus2](../wiki/entities/paper-motus2.md) — 真机权重级有界闭环。论文的 84% 是五任务宏平均，MBRL+Planning 的 75% 来自 Put Phone 和 Multi-Finger 两任务。2026-12-21 复核，[官方仓](https://github.com/shengshu-ai/Motus2) 已公开视频预训练、视频–动作预训练、监督微调与记忆模块代码，并提供 [Stage 1 视频预训练权重](https://huggingface.co/motus-robotics/Motus2_stage1)。Stage 2 权重仍列为待发布，复现论文的真机闭环还需核对后续模型和环境。
- [WeightCode：可执行权重程序与留出验证](../wiki/entities/paper-weightcode.md) — 冻结 LLM 生成可迁移参数编辑并进行受限候选筛选；作为**权重改造与验证方法的对照**，论文并未证明递归自我改进或机器人真机能力。
- [Cortex：把上下文巩固进参数](../wiki/entities/paper-cortex-parametric-memory.md) — FFN 参数记忆、前瞻查询与 CR/RR 测评的对照材料；论文主要研究文本 LLM，**不是**机器人真机自改进或完整 RSI 闭环
- [AOPSI：仿真辅助滚动采集改进世界动作模型](../wiki/entities/paper-aopsi.md) — 在策略执行失败的仿真场景中用可访问场景状态诊断并辅助重试，再用成功轨迹更新 WAM 权重；注意区分仿真特权辅助与开放真机自改进边界

### 学完输出什么
- 一份有界闭环实验记录：边界定义（谁冻结了什么）+ 每轮增益 + 坍缩检查结论
- 能说清自己的闭环停在第几轮、为什么不再涨

---

## Stage 3 打分器与验证锚：谁来判"这次改进算数"

**RSI 的成败几乎全在 accept 那一步：系统既当改进者又当评判者时，指标一定漂移。**

### 前置知识
- Stage 0 的对象分类和一条能稳定复跑的基线
- 对评测协议、held-out 划分、reward hacking 有基本警觉（[具身模型测评纵深](depth-embodied-eval.md) Stage 0–2 水平更佳）

### 核心问题
- **AI 持红笔的谱系**：CAI（人写原则、AI 对照打分）→ Self-Rewarding → Meta-Rewarding；共同问题是 **评委与回答者共盲区**，Meta-Rewarding 后期还会退化
- **外部锚必须不可被改**：隐藏测试集、编译器、证明器、真实传感器——EURISKO 改"功劳簿"、Meta-Rewarding 高分偏见都是锚被内化的后果
- **机器人侧的锚是物理**：没有自动 **reset / verify**，真机上根本凑不出 propose–eval–accept 的 eval；ENPIRE 的 EN 环节（自动 reset/verify 环境）是这条线的入场券，AutoEnvBench 与 MRU/MTU 给出机队 scaling 指标
- **公开分 / 隐藏分要分离**：只报公开分的自进化结果，默认按"可能过拟合题库"读
- **真机的 eval 很贵**：rollout 预算与并行机队决定了闭环转速，这是工程题不是算法题

### 推荐做什么
- 给自己的闭环写死 accept 规则：用什么集合、多少 seed、阈值多少、谁有否决权——写不出来就说明还不到第二层
- 在调试集与筛选集跑 5 轮，记录两条曲线。即使只返回总分，反复用于选版本的集合也归入筛选集。
- 真机侧：挑一个任务把 reset 与 verify 完全自动化，统计一次 eval 的墙钟与人工介入次数

### 推荐读什么

- [RSI-Index](../wiki/entities/paper-rsi-index.md) — 104长时程任务、隔离验证和难度加权复合分，区分最终产物得分、可比较初末增益与下一轮保持；不能拿榜单分数直接证明递归进化。
- [AstraBrain-Agent](../wiki/entities/paper-astrabrain-agent.md) — 在线交互环境的时间戳和输出租约、显式终态回执及角色回归；递归改进与三轴盲测尚为计划，不能据此声称已完成 RSI。
- [Skill2Env](../wiki/entities/paper-skill2env.md) — 将 Agent Skills 转为可执行 Harbor 环境，采用 Oracle 满分/NOP 零分及结果与行为双评价；终端实验不能直接当真机验收。
- [RESET](../wiki/entities/paper-reset-2611-31894.md) — 将单次示范用于可重置环境、只读终态条件与场景核查；对照几何检查漏报和 G1 真机差距。
- [BennuFork](../wiki/entities/paper-bennufork.md) — 用预注册、交错的成对评测筛选分支，区分公开布局自测与隐藏榜单。
- [Skeptic](../wiki/entities/paper-skeptic.md) — 以执行日志验证故障原因与候选技能，区别诊断得分和实际任务通过。
- [Agent 驱动的混沌压测与修复闭环](../wiki/methods/agent-driven-chaos-testing-loop.md) — Claude Docs 上线前的 staging 压测→遥测→修复→重测案例；关注不变量、人类审批与生产证据，**不是权重级 RSI**。
- [Self-Rewarding Language Models（自奖励语言模型）](../wiki/entities/paper-self-rewarding-language-models.md) — ICML 2024，M1→M3 用自身评分构造偏好对并迭代 DPO；用于辨别“自评也变强”的证据与缺乏独立验证锚的风险
- [Meta-Rewarding Language Models：元评委训练](../wiki/entities/paper-meta-rewarding-language-models.md) — EMNLP 2025：同一模型 Actor/Judge/Meta-Judge 生成回答与判断双偏好对；AlpacaEval 2 LC 胜率提高，但 Judge 高分饱和与位置偏差使后两轮停用元评委偏好训练，提示外部验证锚不可省
- [ENPIRE](../wiki/methods/enpire.md) — EN–PI–R–E 闭环：自动 reset/verify、多范式策略改进、并行 rollout；灵巧任务报告约 99% pass@8
- [真机策略 autoresearch harness 指南](../wiki/queries/real-robot-policy-autoresearch-harness.md) — 环境侧、范式选型、rollout 预算与机队 scaling 的实操选型
- [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md)「四道门」小节— 验证器锚、分布外、递归增益、能力–控制同步
- [RSI 全谱系 survey](../wiki/entities/paper-rsi-survey-2607-07663.md) — 把 self-evaluation 单列为第四技术类：evaluator 设计空间是全场共同天花板
- [具身模型测评纵深](depth-embodied-eval.md) — 未见集划分与过程指标的展开版
- [Robot Daily Exam：机器人连续工作与自我改进评测](../wiki/entities/paper-robot-daily-exam.md) — 在持续变化的仿真工作场所连续运行十天，分项检验记忆保留、反馈学习与技能复用

### 学完输出什么
- 一份 accept 协议文档（集合 / seed / 阈值 / 否决权），可直接贴进项目 README
- 一张调试分与筛选分曲线，另附冻结版本的独立盲测结果

---

## Stage 4 harness 进化：改提示、工具与工作流

**2026 年最活跃也最容易被高估的一层：harness 比权重便宜得多，但 harness 分涨不等于底座变强。**

### 前置知识
- Stage 3 内容
- 手写过 agent 的提示 / 工具 / 工作流编排，知道改一处会牵动哪些

### 核心问题
- **harness 是一等对象**：提示、工具、工作流、权限与运行时编排可以被程序化搜索——OPRO / ADAS / AFlow / Self-Harness / DGM / AgentX 这条线（DGM 在 SWE-bench Verified 报告 20% → 50%）
- **把 harness 变成可继承配置**：RSI-Harness 用 12 组件 inherit-by-default 的 Genome patch 层承载这件事，MetaRSI-v1 进一步在同一 loop kernel 上调度 **Data-RSI / Harness-RSI / Model-RSI** 三算子
- **门控是必需品**：HarnessBank 用语义 Harness Gene Bank + 门控筛选在冻结模型下做可信自进化（七基准 Test Pass@1 +5.1%–15.4%）——没有门控，harness 搜索就是题库过拟合
- **先省再 scale**：SoL-Pi 经 152 → 4 的 auto-research 环筛出四条效率扩展，EdgeBench 约保留 94% 分数而 token / 成本显著下降——"efficiency for efficiency"是把闭环转得更久的前提
- **迁移性检查**：进化出来的 harness 换一个任务分布、换一个底座模型还成立吗？不成立就只是局部最优配置
- **继承可解释的改进经验**：[SIM / CRSI](../wiki/entities/paper-self-improvement-memory-crsi.md) 除演化后的 harness 外保留根因、修改理由、预测与实测、评测上下文；跨模型同起点 Workspace 10 轮 84.75 vs 73.42，编程十组配对平均 +2.36，但不涉及模型权重更新或真机自改进。
- **正则化搜索轨迹**：[RRSI](../wiki/entities/paper-rrsi-2609-24972.md) 同时约束 proposal 与 selection：编辑预算退火、历史去重探索、泄漏 critic、噪声门槛、token 成本规则与无效组件剪枝；检查收益是否迁移到 held-out 基准

### 推荐做什么
- 固定权重，只搜索工作流。预留 10 轮筛选预算，记录每次接受或拒绝的分数与成本（token 和墙钟时间）。
- 冻结选中的工作流，再在盲测中分开报告同分布布局与跨任务迁移，检查分布变化和抽样误差。
- 机器人侧：把"改控制程序"当 harness 搜索做一遍，对照 ASPIRE 的进化搜索设定

### 推荐读什么
- [Litchi World](../wiki/entities/paper-litchi-world.md) — 将物理机制、测量、独立验收器和版本记录纳入可扩展仿真 harness；作者当前仅早期硬件试验，非权重级 RSI。
- [Agent-first 软件工厂与 Harness Engineering](../wiki/concepts/agentic-software-factory-harness.md) — 梳理任务→CI→评审→预览 QA→回滚闭环及其向机器人栈迁移的可验证条件
- [MiniMax Code（含 Bunny 协调器）](../wiki/entities/paper-minimax-code.md) — 将 Harness 效率拆为 Token、人类注意力与能力复用三层，附软压缩回查与 M4+Flash 主从分工对照（`arXiv:2612.13801`，非递归自改进实验）
- [MetaRSI-v1 / RSI-Harness](../wiki/entities/paper-metarsi-v1.md) — Data / Harness / Model 三算子与两轴优化器，无外部 teacher 验证；Harness-RSI 官方实现为 RSI-Harness（Genome 配置层 + GEE）
- [HarnessBank](../wiki/entities/paper-harnessbank.md) — 冻结模型下的语义归档与门控式 harness 自进化
- [Robota-RSI](../wiki/entities/paper-robota-rsi.md) — 共享工具先预训练再整合为技能；看直接复用、按任务后训练与真机演示的证据差异。
- [SoL-Pi](../wiki/entities/sol-pi.md) — auto-research 环筛效率扩展；先把 harness 做省再谈 scale
- [RoboEvo²](../wiki/entities/paper-roboevo2-2611-34675.md) — 一起演化上层训练与执行 harness 和下层策略，作为只改提示或仅写入记忆的对照。
- [Agnes Harness 系统与 RSI 技术报告](../wiki/entities/paper-agnes-harness-rsi-technical-report.md) — 账本主权、双系统及仅配置级 Playbook RSI；sealed twin-simulation 和人工门控，不可当真机证据。
- [Agnes Sys1 1.0 决策模型技术报告](../wiki/entities/paper-agnes-sys1-decision-model-technical-report.md) — 区分结构化决策概率与待验证的 TTT 计划，不把它当权重级 RSI 的已测成果。
- [Boris Cherny 年初 13 条实践](../wiki/entities/article-boris-cherny-claude-code-workflow-2026-01.md) → [年末 12 条实践](../wiki/entities/article-boris-cherny-claude-code-workflow-2026-12.md) — 人工多会话协调到云端项目编排、例行维护与端到端验收的个人经验对照；不是递归改进模型的实验。
- [Claude Code 动态多 Agent 工作流](../wiki/methods/claude-code-dynamic-workflows.md) — `agent()`、`parallel()`、`pipeline()` 组成面向特定任务的 harness；注意它是**按任务动态构建工作流**，并非自证可持续改进。
- [Darwin Gödel Machine（DGM）](../wiki/entities/paper-darwin-godel-machine.md) — 冻结基础模型外层的自修改编码 Agent；开放式档案保留过渡分支，区分 50 题和全量 Polyglot 成绩
- [Huxley-Gödel Machine（HGM）](../wiki/entities/paper-huxley-godel-machine.md) — 区分当前任务分与产生更强后代的谱系潜力，按单节点证据分配评测（连接 DGM 与 MGM 的谱系中间环）
- [Mendel Gödel Machine（MGM）](../wiki/entities/paper-mendel-godel-machine.md) — 在 HGM 上新增同节点多任务与跨谱系同题的比较证据指导自修改；编程 Agent 实验，不是真机自进化
- [MemRSI](../wiki/entities/paper-memrsi.md) — 多模态记忆策略与训练框架的递归共演化：按失败日志提出调整并继续训练，在固定读出协议下联合筛选新版本（`Litong-Liu/MemRSI` 已开源）
- [Hyperagents（DGM-H）](../wiki/entities/paper-hyperagents.md) — 将任务 Agent 与元级改进者放入同一可编辑程序；Genesis Go2 奖励设计属于仿真实验，不等于真机策略自修改
- [SIM：Self-Improvement Memory / 持续递归自改进记忆](../wiki/entities/paper-self-improvement-memory-crsi.md) — 对改进根因、编辑预测和评测结果做跨模型/跨数据集延续；含独立编程配对和单次 Workspace 对照，警惕迁移退化与内存成本。
- [AIDE²：AI 研究智能体递归自改进](../wiki/entities/paper-aide2-recursive-self-improvement-ai-research-agents.md) — 在固定预算与隐藏评分下迭代改写 harness；独立 benchmark 迁移与 prompt 压缩，不代表底座权重提升。
- [Thinker-RSI（v4）](../wiki/entities/paper-thinker-rsi.md) — 冻结评测批次的 HMR 与分量/闭环双门控的 VLA/WAM 更新；RoboDojo 两项布局留出12/20→18/20，真机 C1 混合控制3/50→22/50、完整搬篮扫拢2/10，不能把开发迭代成本下降当作开放式递归改进。
- [Motubrain 2.0 技术报告](../wiki/entities/paper-motubrain-2.md) — 冻结 WAM 与规划 VLM，按真机日志修改工具、技能和指令；受控十任务 31/71→45/71，同表核对耗时与 token 代价。
- [HandRSI：具身感知的 Harness + 权重联合 RSI](../wiki/entities/paper-handrsi-recursive-self-improvement-hand-pose.md) — 从 ACE-Ego-Hand 到十指标门控、选择性蒸馏、重验证及 20.7–41.1 FPS 分层；注意初轮人工干预和 HOI4D 退化
- [RRSI](../wiki/entities/paper-rrsi-2609-24972.md) — 通过 proposal 与 selection 正则化，降低 harness 搜索对演化基准的过拟合
- [EvoTrias / FAST-Evolve](../wiki/entities/paper-evotrias.md) — 将跨轮搜索调度（治理）、编码智能体候选构造（提案）与受保护独立评测（判定）分离，避免提案者操控适应度评分；主实验在指定数学任务预算下较 CORAL-4 平均 token 成本约降 64%，未测机器人策略或真机（`openJiuwen-ai/FAST-Evolve` Apache-2.0 已开源）。
- [Awesome RSI Methods 页](https://prism-shadow.github.io/awesome-rsi/#methods)（外链）— 按 artifact 筛选同类工作
- [COAP（Embodied Turing Machines）](../wiki/entities/paper-coap-embodied-turing-machines.md) — 机器人策略写成显式维护环境状态的可读程序，coding agent 仅离线迭代代码、运行时不调用 VLM/VLA
- [CoEvoDAgger：自改进智能体 DAgger 框架](../wiki/entities/paper-coevodagger.md) — 以可还原探索树试验多个局部修复，将失败轨迹转化为迭代策略与流程改进
- [GigaEvo-Robotics：从失败回合到可复用长程技能](../wiki/entities/paper-gigaevo-robotics.md) — 编码智能体修改可执行闭环控制器，并按成对回合比较、行为多样性与可复用证据筛选保留版本
- [RALLY：用对抗与协作改进机器人执行框架](../wiki/entities/paper-rally.md) — 第二个智能体读控制程序与轨迹并生成易失败场景，由原执行框架迭代修订代码

### 学完输出什么
- 一条带门控与成本栏的 harness 进化流水线
- 一张迁移性表：同分布增益 vs 跨分布增益，用它决定这套 harness 要不要进生产

---

## Stage 5 研究过程、ignition 门槛与治理

**最后一层把训练材料、环境与研究执行都交出去；而"下一圈是否因为上一圈更快"至今没有充分公开证据。**

### 前置知识
- Stage 0、Stage 3 与一次完整的改进记录。按对象选读 Stage 1、2 或 4。

### 核心问题
- **第五次推进的对象是研究过程本身**：SEAL（自造训练材料）、WebEvolver（自造环境）、Motus2（真机闭环）、各 lab 的研发 Agent——研究方向与采纳权仍在人手里
- **ignition 怎么测**：任务分数涨 ≠ 更会设计改进；AI4AI-Bench 在"触及核心学习算法"这一项只有 **0.250/1.0**，AIDE² 自报 Level 1 但 **未过 ignition test**
- **失败模式是系统性的**：AutoResearchEval 归纳 45 类科研 Agent 失败，共同缺陷是稳定的 **元认知循环**（核对证据、回退、质疑路径）
- **人侧瓶颈在选题与品味**：Anthropic 的论述里，Claude 在 **目标给定** 时已能匹配或超过熟练人类执行实验，弱的是"选什么问题、信哪张图、何时停"；加速未覆盖的部分会变成新的 Amdahl 瓶颈（如人审代码）
- **具身跟随是预期不是定律**：递归智能若出现，机器人被预期跟随，但接触力、延迟、安全认证与社会时钟不跟随——见 [LLM 控制接口](../wiki/concepts/llm-robotics-control-interfaces.md) 的物理瓶颈
- **证据分级是本方向的基本功**：RSI Index、AIDE²、内部生产率数字多为厂商自报或预印本，只当方向信号

### 推荐做什么
- 把手上 5 条"RSI 进展"新闻逐条标注为 **可复现 / 闭源自报 / 假设性解释**，并写明各自的外部锚是什么
- 给自己的项目写一页"人保留什么"：选题、评测协议、安全限与否决权分别归谁——这页比任何闭环代码都重要
- 若做机器人：把 [真机 autoresearch harness 指南](../wiki/queries/real-robot-policy-autoresearch-harness.md) 的选型表填完，确认自己缺的是环境、评估还是改进范式

### 推荐读什么
- [Katelyn Lesse：多 Agent 系统的四类工程挑战](../wiki/entities/article-katelyn-lesse-agent-engineering-challenges.md) — 从持久任务、身份、权限、隔离与外部停机审查治理条件；个人工程观点而非 RSI 实验。
- [递归自改进（宏观）](../wiki/concepts/recursive-self-improvement.md) — 三情景、Amdahl 瓶颈与"怎么读内部数字"对照表
- [AI Auto-Research](../wiki/concepts/ai-auto-research.md) — 人机共治、分层验证与跨阶段溯源
- [From AGI to ASI](../wiki/entities/paper-from-agi-to-asi.md) — DeepMind 的四条能力路径与六类瓶颈；与 RSI 机制勿混读
- [A Society of AI Scientists（2026-11）](../wiki/entities/paper-society-of-ai-scientists.md) — 35 个实验室、936 个科研 Agent 的观察性社区研究：公开纠错、负结果、可执行审稿和新颖性瓶颈；**不是 ignition 或机器人实验成功的证据**。
- [OpenAI Research acceleration: The jagged frontier（2026-11）](../wiki/entities/openai-research-acceleration-jagged-frontier.md) — 观察性输入/过程/产出测量：2–4 小时任务零干预成功率 23%→46%，但 79% 训练监控与 25% 推理服务栈编码显示能力边界；活动数据不是完全 RSI 的因果证据。
- [AIDE²（arXiv:2609.26457v1）](../wiki/entities/paper-aide2-recursive-self-improvement-ai-research-agents.md) — 七次被接受的元层 harness 改写、四项 held-out 检验；3×50 步 ignition 对照结果不显著，尚不能声称递归加速。
- [Motubrain 2.0 官方公开动态](../wiki/entities/motubrain-2-live.md) — 11-13 失败后调试**代码**再测、11-14 RSI highlights；仅展示过程，不能当权重级持久改进的外部验证
- [Datawhale RSI 科普综述（2026-09-19）](https://mp.weixin.qq.com/s/rlfTKyWhALsNONhAwGih1A) — 五次推进叙事与 2026 夏信号
- [When AI builds itself（Anthropic Institute）](https://www.anthropic.com/institute/recursive-self-improvement) — 宏观论述原文
- [软件奇点（Software Singularity）](../wiki/concepts/software-singularity.md) — Boris Cherny（2026-12）从“摩擦下降”阐述产品构建快于规划与路线图坍缩；**注意原文明确区分产品开发加速与模型研究加速**，不能当作完全 RSI 或 ignition 证据

### 学完输出什么
- 一份带证据等级标注的 RSI 现状简报，能直接用于团队决策
- 一句话答辩：我的系统在第几层、改的是哪个 artifact、外部锚是什么、人保留了哪些门

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 四层标准与 artifact 维度 | [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md) |
| Stage 1 | 改进怎么留下来 | [ASPIRE](../wiki/methods/aspire.md) · [karpathy/autoresearch](../wiki/entities/karpathy-autoresearch.md) |
| Stage 2 | 权重级有界闭环 | [Motus2](../wiki/entities/paper-motus2.md) · [LWD](../wiki/methods/lwd.md) |
| Stage 3 | 打分器与验证锚 | [ENPIRE](../wiki/methods/enpire.md) · [真机 autoresearch harness](../wiki/queries/real-robot-policy-autoresearch-harness.md) |
| Stage 4 | harness 进化与门控 | [MetaRSI-v1](../wiki/entities/paper-metarsi-v1.md) · [HarnessBank](../wiki/entities/paper-harnessbank.md) · [RRSI](../wiki/entities/paper-rrsi-2609-24972.md) |
| Stage 5 | ignition 门槛与治理 | [递归自改进](../wiki/concepts/recursive-self-improvement.md) · [AI Auto-Research](../wiki/concepts/ai-auto-research.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [具身测评](depth-embodied-eval.md) — 未见集划分与过程指标，是验证器锚的展开
  - [具身数据](depth-embodied-data.md) — 飞轮与配比是数据侧的自改进同构
  - [VLA](depth-vla.md) — 真机策略自改进闭环最常见的改进对象
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — 机器人侧执行框架、物理 Verifier 与真机策略/Harness 有界自改进的落地载体
  - [ICL](depth-icl.md) — 权重不动的另一条改进路径，用来对照 RSI 边界

## 参考来源

- [RSI 四层标准与五次边界推进](../wiki/queries/rsi-four-tier-five-pushes.md) — 四层判据与五次推进叙事轴
- [RSI 全谱系 survey（arXiv:2607.07663）](../wiki/entities/paper-rsi-survey-2607-07663.md) — 两轴 taxonomy 与验证层级
- [递归自改进（概念页）](../wiki/concepts/recursive-self-improvement.md) — 宏观论述、内部数字读法与三情景
- [这是一篇把"RSI"讲明白的科普级综述！](https://mp.weixin.qq.com/s/rlfTKyWhALsNONhAwGih1A) — Datawhale RSI 科普综述（赵志民）
- [When AI builds itself](https://www.anthropic.com/institute/recursive-self-improvement) — When AI builds itself（Anthropic Institute）
- [AI for Auto-Research: Roadmap & User Guide（综述预印本）](https://arxiv.org/abs/2605.18661) — AI for Auto-Research 综述
- [Awesome RSI](https://github.com/Prism-Shadow/awesome-rsi) — agent 层 RSI 文献索引
