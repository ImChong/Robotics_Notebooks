# 具身模型测评（Embodied Evaluation）

**首屏导读**：

- **为谁**：训完具身模型，想知道怎么"测 / 证明它"的人。
- **路径**：Stage 0–6 · 评测目的与边界 → 按对象选支路（认知 / 世界模型 / 任务策略 / 运控）→ 按需 sim↔real 校准 → 工程化与榜单治理。
- **纵深路线**：[运动控制主路线](motion-control.md)的一条分支；[BFM](depth-bfm.md) / [VLA](depth-vla.md) / [WAM](depth-wam.md) 三条建模路线的共用验收环节。

## 按目标选读

<a id="study-guide"></a>

- **起步**　取两版可配对的回合记录，先读[基准选型](../wiki/queries/embodied-eval-benchmark-selection-loop.md)。用同一初态对照才能分清版本差异与场景难度。
- **任务选读**　在 CPU 上复算[配对报告](#lab-d27)（T2）。操作选 Stage 3，运控选 Stage 4。保留失败对，按布局或起点分组，检查把重复帧当独立样本会怎样影响区间估计。
- **研究复现**　从最终成功率扩展到过程指标。参照[操作基准审计](../wiki/entities/paper-manipulation-benchmark-audit.md)，冻结布局、时限与重试预算，按任务保留相同的独立布局数，换一套未见指令表述，两个版本的排名还稳定吗？
- **带回主线**　交给 [M12](motion-control.md#module-m12) 分任务的配对差、置信区间和误报清单，跨设备结论另做 Stage 5。

## 路线一览

```mermaid
flowchart LR
  S0["<b>Stage 0</b><br/>评测目的与四层边界<br/><em>能力本身 vs 易测代理</em>"]
  S1["<b>Stage 1</b><br/>① 认知评测<br/><em>MLLM 作 embodied brain</em>"]
  S2["<b>Stage 2</b><br/>② 世界模型保真度<br/><em>动作忠实 ≠ 视觉逼真</em>"]
  S3["<b>Stage 3</b><br/>③ 策略成功率<br/><em>结果 · 过程 · 成功判据</em>"]
  S4["<b>Stage 4</b><br/>运控模型测评<br/><em>跟踪精度 · 步态能耗 · 真机验收</em>"]
  S5["<b>Stage 5</b><br/>④ sim↔real 校准<br/><em>排名相关性 · 统计置信</em>"]
  S6["<b>Stage 6</b><br/>评测工程化与治理<br/><em>基建 · 榜单 · 飞轮</em>"]

  S0 --> S1
  S0 --> S2
  S0 --> S3 --> S5
  S0 --> S4 --> S5
  S1 --> S6
  S2 --> S6
  S3 --> S6
  S4 --> S6
  S5 --> S6

  classDef stage fill:#142a3a,stroke:#e67e22,stroke-width:2px,color:#fff
  class S0,S1,S2,S3,S4,S5,S6 stage
```

## 这条路径怎么用

- 目标读者是**已经能训出（或已选定）一个具身模型**、接下来要给它出具可信结论的人——做技术选型、发版决策、论文实验设计、内部 benchmark 建设都在这条路线上
- 被测对象既包括**任务侧的操作/VLA 策略**（Stage 1–3），也包括**运控侧的 locomotion / whole-body tracking / MPC-WBC 控制器**（Stage 4）——两者指标体系不同，不要互相套用
- 这条路线解决的是 **"分数到底测的是能力本身，还是能力的易测代理"**：它不教你怎么把模型训好（那是 [BFM](depth-bfm.md) / [VLA](depth-vla.md) / [WAM](depth-wam.md) / [模仿学习](depth-imitation-learning.md) 的主题），只教你怎么证明/证伪它真的好
- 只有仿真环境也可以从 [Stage 0 的配对报告](#lab-d27)开始，用已有回放分别练习操作与运控的统计。
- **按被测对象选支路**：Stage 1–4 分别服务认知、世界模型、任务策略、运控控制器，并非串行必修；需要外推真机时增加 Stage 5，所有分支都可直接进入 Stage 6 的协议与工程化检查。

**和主路线的关系：**
- 本路线是主路线 L5（RL 与模仿学习）之后、L6（sim2real 部署）与 L7（出口）之间的**验收层**：训练路线负责"做出来"，本路线负责"证明它成立"
- 与 [Sim2Real 纵深](depth-sim2real.md) 共享同一物理根因但落点不同——Sim2Real 问"策略在真机上还能不能跑"，本路线 Stage 5 问"仿真给出的**排名**在真机上还成不成立"
- 与 [Real2Sim 纵深](depth-real2sim.md) 在评测资产上衔接：Real2Sim 产出可评测的场景/episode 孪生，本路线负责判断这些孪生上的分数能否外推
- Stage 4 直接服务主路线 L2–L5 与 [RL 运动控制纵深](depth-rl-locomotion.md) / [传统模型控制纵深](depth-classical-control.md) / [BFM 纵深](depth-bfm.md)：它们负责把控制器训出来，Stage 4 负责给它出验收数字

---

## Stage 0 评测目的与四层闭环边界

**先钉死"这一层测的是能力本身还是易测代理"，再挑基准，否则整条评测链会停在某个漂亮的上层分数上。**

### 前置知识
- 掌握[主线 M00](motion-control.md#module-m00)的复跑与记录方法，有可复跑的控制器、策略或带初态和结果的实验日志
- 对成功率、QA 正确率、视频质量指标各自的语义有基本直觉

### 核心问题
- 为什么"跑一个成功率"不构成完整评测：认知、世界模型保真、策略成功率、sim↔real 校准各测什么、边界在哪
- 四条跨层误判分别长什么样：认知评分高 ≠ 可下发动作、视频逼真 ≠ 策略收益、仿真成功率 ≠ 真机成功率、基准饱和 ≠ 场景就绪
- 可复现性与真实代表性为何在评测里天然对立，不存在"又干净又代表真机"的免费评测

### 推荐做什么
- 读完 [评测基准选型闭环 Query](../wiki/queries/embodied-eval-benchmark-selection-loop.md) 的 TL;DR 表，把自己当前项目的评测方案逐行对照，标出停在哪一层
- 写一页"我要回答的评测问题"：给谁看（自己迭代 / 对外发版 / 论文投稿）、能承受多少真机 rollout 成本、可接受多大的外推风险

### 推荐读什么
- [具身评测基准选型闭环（知识链汇总）](../wiki/overview/hub-embodied-eval-benchmark.md) — 本路线的枢纽页
- [Query：具身大模型评测基准选型闭环](../wiki/queries/embodied-eval-benchmark-selection-loop.md) — 四层决策树与逐层误判速查
- [仿真评测可复现性 ↔ 真实代表性取舍](../wiki/concepts/sim-vs-real-eval-gap.md) — 这条 gap 的物理根因
- [Query：具身大模型家族分类学闭环](../wiki/queries/embodied-fm-taxonomy-loop.md) — 姊妹链：先选模型家族，再回本路线做验收
- [具身智能模型评测：从感知到执行](../wiki/entities/paper-embodied-eval-perception-execution.md) — 从静态筛查到仿真和真机验收；对照实验厘清静态分数可代理哪些动作误差。
- [具身评测六份原文入口](../wiki/methods/embodied-agent-benchmarking.md#六篇原文的互补读法) — 将真机零样本、审计、过程安全、世界模型效用和仿真校准分开。
- [OpenAI 机器人团队重组：通用模型与专用策略的证据审计](../wiki/entities/openai-robotics-reorganization-aiwang-2026.md) — Stage 0 反例：一次团队调整与 RoboLab 仿真分数不能证明专用 VLA/WAM 必然消失；先核对时延、成本和真机协议。
- [Chris Paxton：机器人学习走到头了吗？](../wiki/entities/article-paxton-is-robot-learning-over.md) — 以 20 步串联成功率（约 81.8%）、Dyna-1 99.4% 长时跑测与 `time to a useful policy` 说明高成功率区间的独立评测与统计检验成本；区分一手事实、动态榜单快照与观点判断。
- [Bloomberg Primer：人形机器人热度与真实落地差距](../wiki/entities/bloomberg-primer-humanoid-hype-reality-2026.md) — 把视频演示、遥操作、数据缺口与 GXO 仓库试点的错误/人工介入拆成可验收证据

### 学完输出什么
- 一张"我的评测链停在第几层、还缺哪一层"的自检表
- 能一句话说清每层指标在什么条件下会骗人

<a id="lab-d27"></a>

### 操作与运控共用的配对报告

先写清要比较的两个版本 A 和 B、允许读取的观测、独立抽样单位和终止规则。按相同初态、指令、扰动与时限配对，每个回合记一行，保留随机种子、重复编号、有效时长、终止原因及原始记录路径。任何一侧提前失败都要保留该对。

| 支路 | 独立单位与重复 | 结果与边界 |
|---|---|---|
| Stage 3 操作 | 按任务分组，独立抽取场景布局。每个布局重复相同次数，重试属于原回合。 | 用目标物体是否进入指定区域并被释放判定成功。分别报首次成功、有限重试后成功、超时与误报。 |
| Stage 4 运控 | 按动作族分组，独立抽取初态与扰动组合。同一起点的多条指令保留在同一组。 | 报全程完成率、跌倒率、跟踪误差及停止原因。保留失败前有效时段，不能把每个控制周期当成独立回合。 |

**复算练习。** 在仓库根目录运行 `python3 examples/roadmap/run.py`。从[共用样例](../examples/roadmap/README.md)的 `runs/roadmap/summary.json` 中在每种工况下按种子配对，以解析反馈为基线，分别计算 BC 和 PPO 的通过率差。用 `tasks.json` 核对取放与重试事件。同一初态的正常、延迟与修复记录彼此相关，固定脚本的故障用例只用于排错，不能当成独立抽样的场景。

**小样本算例（手算数据）。** 假设 4 个独立场景各重复 2 次，A 的成功次数依次为 `1, 0, 2, 1`，B 为 `2, 2, 1, 1`。各场景成功率之差 B−A 为 `0.5, 1, −0.5, 0`，等权平均提高 25 个百分点。按场景有放回地抽 4 次，每次保留场景内全部配对。枚举全部 256 种有序抽法，取均值分布的第 2.5 与 97.5 百分位。

```python
from itertools import product
from math import ceil

delta = [0.5, 1, -0.5, 0]
means = sorted(sum(row) / 4 for row in product(delta, repeat=4))
print([means[ceil(p * len(means)) - 1] for p in (0.025, 0.975)])
```

这个配对自助法的 95% 百分位区间为 **−25 到 +75 个百分点**。区间跨过零，且只有 4 个独立场景，不能据此断言 B 更好。更多场景可改用随机重采样，记录抽样次数和种子。若要比较训练方法，还须独立重复训练，按训练种子报告波动。只有一对固定权重时，区间仅描述测试场景的变化。

---

## Stage 1 ① 具身大脑 / MLLM 认知评测：先证"大脑"合格

**这是四层里最便宜、最可复现的一层，代价是它测的是认知代理，不是动作能力。**

### 前置知识
- Stage 0 内容
- 了解双系统范式（System 2 高层认知 + System 1 低层执行）与 MLLM 的基本能力边界

### 核心问题
- 高层认知具体拆成哪些维度：意图理解 → 场景感知 → 规划与泛化 → affordance 细化 → 失败诊断
- "被动看图"与"观察者即行动者"的空间智能差在哪：主动感知–行动闭环为什么必须单独考
- 认知分与下游成功率的相关性为什么**需要专门验证**，而不能默认成立

### 推荐做什么
- 在 [RoboBench](../wiki/entities/robo-bench.md) 的五维 14 能力表上，标出自己模型最可能崩的两维，先只跑那两维省算力
- 拿一组 QA 失败样本做归因：是感知没看见、是规划不可行、还是能说对但下发不出可执行动作

### 推荐读什么

- [NuInstruct](../wiki/entities/paper-nuinstruct.md) 与 [DriveMM](../wiki/entities/paper-drivemm.md) — 驾驶多视角/时序问答及跨数据集统一理解，分别核对场景与QA切分、离线认知指标和车端闭环行动能力。

- [AIRIS](../wiki/entities/paper-airis.md) — 在第一视角视频流中测社交理解与恰当的主动判断，不等同于机器人执行。
- [ROAM-Bench](../wiki/entities/paper-roam-bench.md) — 在可交互空间里检验主动找证据和验证答案，不与固定视角知识问答混算。
- [ACE-Brain-0.7](../wiki/entities/paper-ace-brain-0-7.md) — 用时序配对和帧输入对照验证预测是否随执行状态变化，分开读任务分解、下一子任务与失败定位指标。
- [Envisioning Agentic Robotics（智能体机器人架构与路线）](../wiki/entities/paper-envisioning-agentic-robotics.md) — 把 S2 模型能力与 harness/技能/实时执行分开测；衔接后续 Stage 3 的物理结果验收。
- [RoboBench](../wiki/entities/robo-bench.md) — 五维 14 能力 25 任务 6092 QA；规划维用 MLLM-as-world-simulator 检验物理/视觉可行性，用8骨干迁移实验审计认知与下游控制的关系：CALVIN感知相关显著，LIBERO-Long affordance 仅呈非显著正趋势
- [ESI-Bench](../wiki/entities/esi-bench.md) — OmniGibson 上 10 类 29 子类 3081 题，要求主动闭合感知–行动环，暴露 MLLM 的行动盲与元认知缺口
- [Daily-Omni](../wiki/entities/paper-daily-omni.md) — 日常音视频跨模态时序对齐（684 视频 / 1197 MCQA），补"环境声与画面是否对齐理解"这一维
- [OVBench / VideoChat-Online](../wiki/entities/paper-ovbench-videochat-online.md) — 在线视频的历史、当前、未来时空理解及 PMB 多尺度记忆评测，非机器人执行成功率
- [S-EMBER](../wiki/entities/paper-s-ember.md) — 流式第一视角记忆问答：因果截断加证据时间定位，区分回答正确性与记忆溯源
- [EgoProbe](../wiki/entities/paper-egoprobe.md) — 第一视角流式长期记忆与相关事件干扰，分离粗粒度识别和指定事件细节。
- [MMHU](../wiki/entities/paper-mmhu.md) — 驾驶场景人本 Behavior VQA，相邻域对照

### 学完输出什么
- 一份认知维度分解报告：哪一维是瓶颈、哪一维已饱和
- 能说明认知评分与下游成功率的关系需要在指定模型、任务和协议下验证，不能把 QA 分数当作所有策略的必要条件

---

## Stage 2 ② 世界模型预测保真度评测：视觉逼真 ≠ 动作忠实

**只有当团队真的用世界模型做前瞻或当评估器时才必须走这一层；用不忠实的 WM 去评策略会双重放大误差。**

### 前置知识
- Stage 0 内容；Stage 1 仅在同时评测高层认知时选读
- [WAM 纵深](depth-wam.md) Stage 0–1 水平（知道世界模型在策略栈里扮演什么角色）

### 核心问题
- 保真度到底测几轴：场景守恒 / 末端轨迹一致 / 语义逻辑对齐，与画质指标（PSNR、FVD）的关系
- 为什么"专家回放上好看"不等于"off-expert 动作仍被忠实执行"——策略改进时遇到的正是后者的分布
- 什么时候该换基准：开放域多场景相机可控、交互干预与长程持久，各有专用榜，不要互相代替

### 推荐做什么
- 用 [EWMBench](../wiki/entities/ewmbench.md) 的三轴对自己的 WM 打一次分，再单独看一条**长时序**样本，判断是短时逼真还是长程忠实
- 造一组 off-expert 动作序列喂进 WM，检查视觉是否仍有效、末端是否跟随指令

### 推荐读什么

- [世界模型导论](../wiki/entities/introduction-to-world-models.md) — 第 13 章 L0–L7 证据阶梯，先区分视觉工件质量与动作干预、评估、优化效用。

- [WorldAA](../wiki/entities/paper-worldaa.md) — 比较生成、交互与策略结果时，分开看任务覆盖、同协议成绩和长程成功衰减。
- [WorldAAKit](../wiki/entities/worldaakit.md) — 兼容协议匹配和评分证据归档；用 mock 检查接线，不把自检作真实性验证。

- [WBench-Long](../wiki/entities/paper-wbench-long.md) — 用动作反演与回访验证长时空间一致性，不把画面延续当记忆保真。
- [EWMBench](../wiki/entities/ewmbench.md) — Agibot-World 子集统一初始化后三轴打分，数据与评测代码开源
- [GigaWorld-1 策略评估](../wiki/entities/paper-gigaworld-1-policy-evaluation.md) — WMBench + 7 类视频 WM、4 种动作编码、32.4 万+ rollout；核心结论是**长时序动作忠实 rollout 比短时视觉逼真更决定评估质量**
- [WorldEcho / WorldSync](../wiki/entities/paper-worldecho-worldsync.md) — 视觉门控 + \(\mathrm{SE}(3)\) NDTW 专测 off-expert 动作跟随
- [WorldScore](../wiki/entities/paper-worldscore.md) — 开放域 3D/4D/视频多场景世界生成的 Ctrl/Quality/Dynamics 统一榜（相邻轴，**不要**用来代替操纵保真）
- [机器人世界模型的细粒度物理合理性评测](../wiki/entities/paper-worldphy.md)：对首帧与指令生成的机器人视频，分项预测物理和指令遵从分数及理由。
- [WorldTrace / LoopBench](../wiki/entities/paper-worldtrace-addressable-memory-video-world-models.md) — Stage 2 的**长程场景回访一致性**分支：返回旧位置时测 DINOv2/LPIPS 并单列缓存额外显存与延迟；不把视觉记忆改善视为动作忠实或物理仿真成功。
- [WorldTruth：评测机器人世界模型能否保留操作失败](../wiki/entities/paper-worldtruth.md) — 检验世界模型是否在失败场景中伪造“看似成功”的视频，把画面质量、动作一致性与失败事件保真分开打分。
- [Modo 混合仿真与策略排序保真度评测](../wiki/entities/modo-sim.md) — 在同一 Push-T 任务上对比 MuJoCo 与学习式世界模型对 12 个策略的排名保真度，区分闭环排名、真值动作回放误差与成功覆盖率。
- [HarnessEval-W](../wiki/entities/paper-harnesseval-w.md) — 交互式世界模型 agentic 评测：干预/持久证据树，Intentional 排序与人类 ρ=0.93
- [Uranus](../wiki/entities/paper-uranus.md) — 动作条件多视角视频模拟器：外部策略给 qpos、模型自回归预测视觉后果，用于具身策略闭环评估
- [SC3-Eval](../wiki/entities/paper-sc3-eval.md) — 反向用法：把自一致视频生成本身当真机 VLA 策略评估器，闭环 Pearson 0.929
- [如何评测具身世界模型（综述式追问）](../wiki/entities/paper-sa-2606-15032-how-should-world-models-be-evaluated-for-embodie.md)

### 学完输出什么
- 一份"世界侧指标 vs 策略侧指标"双清单，明确哪些指标只是画质代理
- 能判断自己的 WM 该不该被信任成评估器

---

## Stage 3 ③ 策略成功率评测：结果指标、过程指标与成功判据

- [TOWER](../wiki/entities/paper-tower.md)：配对真机/仿真 Jenga 双臂评测，TSR、LHPR、ODR；校准不代表同权重零样本迁移。

**这一层最像"最终答案"，也最容易被均值、魔法抓取和跨榜比较骗过去。本阶段说的是任务侧（操作 / VLA / 长时序任务链）；运控模型的指标体系见下面的 Stage 4。**

### 前置知识
- Stage 0 内容（Stage 1–2 可按需跳过）
- 跑过至少一个仿真任务套件的完整 rollout 流程

### 核心问题
- 结果指标（任务成功率）为何掩盖长尾失败模式；过程指标（进度曲线 / 中间状态）补什么、又可能与真实收益脱钩在哪
- **成功判据本身**是不是对的：轨迹相似 vs 目标等价，哪个才是"模仿成功"
- 接触/软体/延迟敏感任务为什么必须额外报安全或时序维度，只报 Goal 会掩盖过压与超时
- 跨基准直接比榜为什么不成立：任务集、观测接口、重置协议、成功判据都不同源

### 推荐做什么
- 先选一个与目标形态匹配的套件跑基线：桌面操作走 [LIBERO](../wiki/entities/libero-benchmark.md) / [CALVIN](../wiki/entities/calvin-benchmark.md)（长时序任务链、错误累积），传统视觉操作走 [RLBench](../wiki/entities/rlbench.md)，四足敏捷走 [Barkour](../wiki/entities/paper-barkour-quadruped-agility-benchmark.md)
- 在已有 rollout 上加挂一次过程评测（不用重跑策略），对比 SR 排名与进度曲线排名是否一致
- 把失败 rollout 按模式聚类（抓取失败 / 子任务切换失败 / 超时 / 过压），而不是只报一个均值

### 推荐读什么

- [Talk2Switch / SHINE](../wiki/entities/paper-talk2switch.md)：同一中断状态不同修订合同，分开评估新目标与过程约束（缺附录，暂为草稿）。

- [RUA-Arena](../wiki/entities/paper-rua-arena.md) — 固定基座与预算、冻结 harness 后配对比较六轴 OOD；分开终态成功、过程有效性与墙钟效率。
- [EmbodiGrade](../wiki/entities/paper-embodigrade.md) — 固定预算对照 10 个泛化维度；分看零样本工作场景仿真、少样本真机和成功但扣安全分的情况。
- [RoLT](../wiki/entities/paper-rolt.md) — 用同骨干、训练数据与双时刻输入的 OFT 对照评估动作表示，分别报告仿真成功率和块间等待；RoboTwin 的 clean 与 random 分列。
- [RoboDojo](../wiki/entities/robodojo.md) — 统一 sim-and-real 评测：42 仿真五维任务 + 18 真机任务，Isaac 异构并行 + RealEval 云真机；Agent Track 单 seed 四维（不含 Open）与回合内闭环／跨回合迭代区分；认证须按规则披露评测产物。
- [ZDTaichu5.1-4B](../wiki/entities/zdtaichu-5-1-4b.md) — 分开复核 VLA 技能与直接末端模式、两套 RoboDojo 报表，以及清单分母与有效结果分母。
- [HERON-WorldRUA](../wiki/entities/heron-worldrua.md)：Agent Track 个案，比较排除 Open 的分数／成功率及等待时钟。
- [RoboLab-120（NVIDIA）](../wiki/entities/robolab.md) — 120 项桌面通用操作任务，聚焦真机训练策略零样本仿真评测、成功率/子任务得分/执行事件与语言、视觉扰动；与 RoboDojo 的 sim+real 协议互补。
- [RoboColosseum](../wiki/entities/paper-robocolosseum.md) — 跨 124 站点的真实机器人开放配对评测 + 同示范预算微调赛道，按本体报告 DCR / SR / PS 与不确定性，避免把单次真机成功率当通用能力；另有 [25K 公开轨迹](../sources/datasets/robocolosseum-25k.md)可复查成功、失败与人工进度，不能当作成功示范。
- [RoboChallenge Zero](../wiki/entities/paper-robochallenge-zero.md) — 按月增换真机操作任务，严格零样本复测固定系统版本；首发 11 个 Agent、6 任务 330 次执行，需将完整成功率、部分进度和效率分开解释
- [Poke & Wiggle 第 1 章：PAW-GEN-10](../wiki/entities/paw-reality-check.md) · [第 3 章：代码技能 vs 端到端](../wiki/entities/paw-agentic-robotics-fable.md) — Stage 3 同布局真机配对，分别核对成功、恢复、耗时与练习预算。
- [BEHAVIOR Humanoid](../wiki/entities/paper-behavior-humanoid.md) — 50项有序阶段任务，实际论文评测30项，分离过程进度、完成率、留出扰动和真机迁移。
- [2026 BEHAVIOR Challenge](../wiki/entities/behavior-challenge-2026.md) — 100 项长程家务任务的赛事协议：主排名 Q-score 是末状态 BDDL 谓词部分完成度，不等于 full-task success；同时核对 RGB-D+proprio 观测限制与公开/隐藏实例划分
- [机器人操作基准审计](../wiki/entities/paper-manipulation-benchmark-audit.md) — 检查语言捷径、统计显著性、测试条件过拟合与训练数据来源，作为解释 LIBERO/CALVIN 等高分的对照读物
- [RoboInF：操作指令保真度](../wiki/entities/paper-roboinf.md) — 同场景更换指令，比较任务达成与全部过程约束联合通过；清晰和随机外观用同一批案例。
- [XSteer：策略可引导性](../wiki/entities/paper-xsteer.md) — 配对原任务与改动任务，分别测分步指令或视觉标记、跨布局示范和重试历史有没有真正改变行为。
- [Robots’ Last Exam：长程职业流程仿真评测](../wiki/entities/robots-last-exam.md) — 分开测单步与整链交付，比较两类执行约束，验收交付物、相关过程和稳定性。
- [Embodied First Exam 失败分析](../wiki/entities/embodied-first-exam.md) — **Stage 3 过程指标实例**：用配对模式、阶段图和独立判据分开观察权限、重试、时序与失败归因；提示消融与策略榜单不使用同一分母。
- [Benchmarking Physical Agency (WorldLeague)](../wiki/entities/paper-worldleague.md) — 以轨迹目标项与完整物理条件评测，区分问答、动作完成及最终目标。
- [agentrobocritic](../wiki/entities/paper-agentrobocritic.md) — 从回合成功率深入局部意图、动作失败和恢复诊断。
- [从人类接管学习失败恢复](../wiki/entities/paper-failpoint-x.md)：用同一个策略生成失败并初始化后训练，固定留出的失败状态起点比较人类接管学习。
- [2026 顶会论文：通用能力五条技术路径](../wiki/comparisons/robotics-2026-awards-five-capability-paths.md) — 区分单步成功、完整任务完成、失败恢复与部署节拍，按现场瓶颈选型。
- [RoboEval 冠军方案](../wiki/entities/paper-roboeval-solution.md) — 从阶段成功、过程质量到 RDS 奖励，区分作者独立测试、公布种子和主办方复评。
- [Mind2Act World：认知、物理执行与组合能力诊断](../wiki/entities/paper-mind2act-world.md) — Stage 3 分层诊断：30 项操作任务的 Mind／Act／Mind2Act 三视角、物理谓词成功判据、事件阶段失败卡；核对 Agent 与端到端策略不同预算，并避免把仿真暂停推理误读成真机实时能力。
- [GM-100（The Great March 100）](../wiki/entities/paper-gm-100.md) — RHOS AI 100 项真实双臂长尾细粒度任务；用 SR/PSR 拆解完整成功与子目标进度，注意 Cobot Magic 100 项与 Xtrainer 前 10 项的本体/协议差别。
- [首届蚂蚁灵波具身大模型挑战赛（2026）](../wiki/entities/robbyant-embodied-ai-challenge-2026.md) — Stage 3 的标准化 50 任务赛事案例：统一 LingBot-VLA 2.0，仅 clean 训练、clean/randomized 双设置测试；线下真机决赛与仿真成绩分开记账。
- [RoboPRO](../wiki/entities/paper-robopro-2611-26971.md) — 80 项双臂任务，按危险接触区分 SR、CR 与 HSR，系统检查障碍密度及视觉、语言、物体扰动。
- [LADDER](../wiki/entities/paper-ladder-long-horizon-benchmark.md) — 同场景内子目标 1–10 级长程压力测试；分开记录完整成功与部分进度，并区分按回合聚合的论文总分和三套件等权榜单。与按四难度级校准的 ManiLadder 不同。
- [ManiLadder](../wiki/entities/paper-maniladder-manipulation-benchmark.md) — Stage 3 将 112 项操作任务按四难度级及任务族校准，用 AL@50 暴露平均成功率无法体现的能力短板（[官方代码](https://github.com/HeegerGao/ManiLadder-Benchmark) MIT 开源，依赖 `genesis-maniladder` CUDA 分支，与 HF 数据/模型均已公开，复测须对齐 50 回合与峰值口径）
- [RoboWild（XLANG Lab）](../wiki/entities/paper-robowild.md) — Stage 3 的 VLM-工具调用长程操作压力测试：38 个复杂仿真场景、341 个任务–本体组合，区分 ReAct 加权成功率与抓取/接触恢复和安全副作用；官方论文 PDF 尚待读，非真机成绩。
- [Spotter](../wiki/entities/paper-spotter.md) — 从执行轨迹中自动发现物理关键阶段与评测验证信号（`zqc3117/Spotter` 已开源训练与评测脚本）。
- [Harness VLA](../wiki/entities/paper-harness-vla.md) · [StarVLA-α](../wiki/entities/paper-starvla-alpha.md) — 分别核对记忆条件、任务覆盖与聚合权重，以及单基准/联合训练、成功率/进度分的区别。
- [PRM-as-a-Judge](../wiki/entities/paper-prm-as-a-judge.md) — 把 rollout 视频打成进度曲线做过程评测（OPD / FNS / DRR / SQS），在 RoboDojo 上**打乱了 SR 排名**
- [NimCritic：动作感知长程进度建模](../wiki/entities/paper-nimcritic.md) — 对操作中的有效推进/失败尝试/破坏回撤显式记账；结合 VLM 物体分段和视频-进度联合 critic 产生曲线与完成判断，适合 Stage 3 的过程评分与 rollout 筛选
- [Imitator Game](../wiki/entities/paper-imitator-game.md) — L0–L3 意图级模仿基准：成功判据改为**目标等价而非轨迹相似**，L3 功能替代崩溃、未见任务零样本 <13%
- [SoftVTBench](../wiki/entities/paper-softvtbench.md) — 可变形视触觉任务同时报 Goal Success 与 Safety Success，只看 Goal 会掩盖过压
- [SafeManip：过程时序安全属性评测](../wiki/entities/paper-safemanip.md) — 在仿真操作轨迹中验证每次被触发的过程安全义务，补齐「只看终态成功」的安全盲区
- [LIBERO-VPro](../wiki/entities/paper-libero-vpro.md) — 在执行时扰动视觉证据（缺失、延迟、多视角矛盾、场景变化），做 LIBERO 上的闭环视觉鲁棒性基准。
- [RoboDojo-Mirror：镜面反射干扰对照基准](../wiki/entities/paper-robodojo-mirror.md) — 固定目标与评分接口，用有镜面与非反射挡板对照排除视觉感知失效与直接碰撞混淆
- [DTU-Bench](../wiki/entities/paper-dtu-bench.md) — 同场景中途改目标；把更新递送、短期满足、终态和副作用分别计分。
- [X-Harness](../wiki/entities/paper-x-harness.md) — 大规模模拟试验比较 harness 配置；复核配对条件、筛选和复测，而非只看汇总峰值。
- [Pi-RUA](../wiki/entities/pi-rua.md) — 用同一份实验配置对照机器人智能体运行时，分别记录按基准等权和按回合等权的成功率。
- [PackLab](../wiki/entities/paper-packlab.md) — 把仿真平台、专用多模态模型和分难度评测连在一起，让模型随箱内状态更新选择物体与落点。
- [ReflexVLA / ReflexBench](../wiki/entities/paper-reflexvla.md) — 延迟感知的动态任务评测
- [DexBench](../wiki/entities/dexbench.md) — 工业灵巧规格（OSC 六轴 / 18 任务），主张 breakdown curve 而非单一 SR；注意其评测仓仍标 coming soon，是**规格页而非可跑仿真榜**
- [HUMANO](../wiki/entities/paper-humano-benchmark.md) — 100 项人形移动操作大规模基准，统一 64D SONIC 接口测 ID / 七类 OOD / 长程组合与 G1 真机迁移（`Symbiosis-Robotics/HUMANO` 已开源）
- [LocoMan](../wiki/entities/paper-locoman-humanoid-benchmark.md) — 121 项仿真 G1 全身移动操作任务与 14,510 条演示基准
- [LocoManiLab：人形移动操作全栈基准](../wiki/entities/paper-locomanilab.md) — 234 项任务区分已见、未见任务和未见场景；固定 SONIC 比较 12 种策略，另在共享任务上对照 5 种全身控制器与相应策略组合。
- [BiGym 2.0：人形家务统一评测](../wiki/entities/paper-bigym2-humanoid-household-benchmark.md) — 20 项 MuJoCo G1 家务任务，统一全身控制器和观测，比较学习策略与编程智能体；论文主对照覆盖 9 项，不能当成 20 项榜单。10 月首发，11 月 11 日修订。
- [Humanoid World：实景重建的人形移动操作基准](../wiki/entities/paper-humanoid-world.md) — 50 个实景重建、100 项任务，拆分基础交互、灵巧操作与长程组合，区分同场景、跨场景和仿真到真机评测。
- [HumanoidDojo：长程全身协调评测](../wiki/entities/paper-humanoiddojo.md) — 主套件 40 项按阶段打分，分开记录部分进度和整任务成功；另设灵巧手、触觉及 4 项非配对真机任务。官方代码与数据入口此次未能匿名访问。
- [Query：人形 Loco-Manip Benchmark 选型指南](../wiki/queries/humanoid-loco-manipulation-benchmark-selection.md) — 五视角对比十个人形移动操作基准与 G1 Sim2Sim 复现门槛
- [BAVO-Bench](../wiki/entities/paper-bavo-bench.md) — 操作过程中插入外部遮挡的主动视觉基准，分离相机运动可见性增益与任务成功（`HCPLab-SYSU/BAVO-Bench` 已开源）
- [Tacinf / Taco](../wiki/entities/paper-tacinf.md) — 配对 Sim2Real 触觉力评测基准，区分任务成功、目标力与测量力（`xiangixn/Taco` 已开源）
- [ManiSkill-HAB](../wiki/entities/paper-notebook-maniskill-hab-a-benchmark-for-low-level-manipula.md) · [Mimicking-Bench](../wiki/entities/paper-notebook-mimicking-bench-a-benchmark-for-generalizable-hu.md) — 低层操作 / 人形模仿套件
- [VLA SOTA Leaderboard](../wiki/entities/vla-sota-leaderboard.md) — 桌面 VLA 相对位次的外部索引（分数摘自论文，注意协议差异）
- [Robotics Solve 标准](../wiki/concepts/robotics-solve-standard.md) · [Sunday Memo 家庭 Beta](../wiki/entities/sunday-memo-home-beta.md) — Performance × Scope × Adaptation cost 三元组声明审计框架，以及真实家庭试点的任务时长非遥操作占比（99.8%）与规则叠衣成功率（99.1%）口径区分
- [玉衡（Yuheng）：通用进度建模](../wiki/entities/paper-yuheng.md) — 以单条成功示范关键帧为可调进度量尺，仅凭查询画面做上下文学习式进度估计
- [TouchMeter：物理交互事件监督的机器人奖励模型](../wiki/entities/paper-touchmeter.md) — 用触觉变化与夹爪事件补齐中间进度监督，减少将机械臂空移动误判为任务进展（arXiv:2612.17163）
- [MIRACLE：跨机体无动作示范模仿评测](../wiki/entities/paper-miracle-imitation-benchmark.md) — 评测本体形态变化下从无动作示范学习模仿策略的跨本体泛化能力
- [DemoShift-Bench：非精选示范下的机器人 ICL 评测](../wiki/entities/paper-demoshift-bench.md) — 在真实手部示范后改变视角或执行要求，检验上下文策略是否既选对任务又满足新约束
- [Robot Daily Exam：机器人连续工作与自我改进评测](../wiki/entities/paper-robot-daily-exam.md) — 在持续变化的仿真工作场所连续运行十天，分项测记忆、反馈学习与技能复用

### 学完输出什么
- 把[配对报告](#lab-d27)交回 [M12](motion-control.md#module-m12)。逐任务列出独立布局数、每个布局的重复次数、失败模式、成功率差与区间。只有一个场景时提交逐回合记录，标明无法估计跨场景不确定性。
- 一句话说清自己用的成功判据是什么、它会漏掉哪类"其实没做成"

---

## Stage 4 运控模型测评：跟踪精度、步态质量与真机验收

**运控模型不是"任务做没做成"，而是"跟得准不准、走得稳不稳、敢不敢上真机"——指标体系与 Stage 3 完全不同，套用会得出错误结论。**

### 前置知识
- Stage 0 内容（Stage 1–3 可按需跳过）
- 评测 RL 步态策略前，完成 [RL 运动控制纵深](depth-rl-locomotion.md) Stage 2 的训练与留出仿真评估。评测模型控制器时，按对象参考 [传统模型控制纵深](depth-classical-control.md) Stage 3（MPC）或 Stage 4（TSID / WBC）。

### 核心问题
- **只报 MPJPE 为什么会骗人**：MPJPE 通常只在**已执行片段**上取平均，早早触发终止的 rollout 反而误差更小——必须与 Succ（终止准则下的跑完比例）联报，否则"更准"可能只是"死得更早"
- **比的是 tracker 还是后处理**：不同工作的参考表示、rollout 记账、终止准则、指标实现各不相同，不钉死这四项就没有可比性
- **跟踪类 vs 命令跟随类**：whole-body tracking 看参考误差与人类偏好；velocity-command locomotion 看命令跟踪误差、CoT、地形通过率、摔倒频率
- **model-based 控制器另有评测轴**：求解耗时与实时率、约束违反与可行性、增益/模型误差下的鲁棒裕度——这些在纯 RL 指标表里完全不出现
- **不分难度层就没法"比 SOTA"**：同一均值可能来自完全不同的动作难度分布
- **奖励项 ≠ 评测指标**：能耗惩罚、抖动惩罚是训练信号，直接拿来当验收指标会自证其说

### 推荐做什么
- 跟踪类：先把**参考表示 / rollout 记账 / 终止准则 / 指标实现**四项统一，再横评 tracker；主表按动作族（或难度档）分报，不要只给一个总分
- locomotion 类：照 [locomotion 任务页的评价指标清单](../wiki/tasks/locomotion.md) 出表——速度、CoT、地形适应、摔倒频率、命令跟踪误差、硬件安全裕度（力矩/电流/温升/冲击峰值）
- 按 **仿真 → 半实物 → 真机** 三段分层验收：仿真看成功率与能耗，半实物看延迟与电流，真机看温升、冲击与长时间稳定性
- 把失败 rollout 按机制归档（摔倒、打滑、膝盖反关节、脚底震荡），它们比平均 reward 更能指导下一轮改动

### 推荐读什么
- [运控模型评测指标](../wiki/concepts/motion-control-policy-evaluation-metrics.md) — **本阶段的概念主页**：四组指标（跟踪误差 / 命令跟随 / model-based 求解 / 硬件部署）、可比性四项对齐、难度分层与三段验收的完整定义
- [HumanTracker](../wiki/entities/paper-humantracker.md) — 153 h / 25K 四族光学基准 + 偏好对齐指标 HumanScore；把 GMT / TWIST2 / SONIC / Humanoid-GPT 的参考表示、rollout 记账、终止准则与指标实现钉死后再对照；族均衡对齐率 90.83%，评测代码与 HumanScore 权重已开、数据集待发布
- [Motion Difficulty Score / MD-AMASS](../wiki/entities/paper-notebook-benchmarking-humanoid-imitation-learning-with-mo.md) — 用刚体动力学给出与策略无关的动作难度分，配 MID（最大可模仿难度）与 DSJE（按难度分层的关节误差），把"比 SOTA"变成"每个难度档分别比"
- [HumanoidBench](../wiki/entities/humanoid-bench.md) — 统一 MuJoCo 下 15 项全身操作 + 12 项运动任务，附 Dreamer / SAC / PPO / TD-MPC2 基线，用于检验算法能否同时扛住高维身体控制与任务交互
- [Movens-Live](../wiki/entities/paper-movens-live.md) — 在动作中途插入改令，结合 jerk、跌倒率和最终指令命中率评测转场，并将真机演示与基准分开读。
- [OlympicBench：G1 体育任务运控基准](../wiki/entities/olympicbench.md) — 按种子、有效尝试和控制表现评测编码智能体提交的 MuJoCo 控制器；v1.3.0 实现有 19 项，公开榜单为初版 13 项，不混用成绩或外推真机。
- [TrackerLab](../wiki/entities/trackerlab.md) — 多本体 / 多动作数据 / 多跟踪配置共享实验接口，把参考表示、奖励与机器人模型的影响**分开**比较；换本体后突然退化时先用它排除环境差异
- [WBI-Arena（原 ThorArena）](../wiki/entities/paper-wbi-arena.md) — 双模物理交互基准：600 条同步人类运动—力回放（mjlab，FATS）+ 10,080 回合分级物理难度闭环评测（Isaac Lab，7 策略 × 2 WBC），揭示打乱力时序虚高 FATS、回放排名不保证外推至闭环（如 0.25/1 kg 摆箱全 7 策略均在 SONIC 上更高）与接触→运动瓶颈；套件待公开、纯仿真（arXiv:2607.06052v2）
- [Barkour](../wiki/entities/paper-barkour-quadruped-agility-benchmark.md) — 四足敏捷课把多障碍序列 + 计时扣分压成 0–1 敏捷分，便于对比"专长切换 vs Transformer 通才"与 sim2real 管线
- [Mimicking-Bench](../wiki/entities/paper-notebook-mimicking-bench-a-benchmark-for-generalizable-hu.md) — 人形模仿的泛化性评测套件
- [Locomotion 任务页 · 评价指标与工程落地检查](../wiki/tasks/locomotion.md) · [全身跟踪管线](../wiki/concepts/whole-body-tracking-pipeline.md)
- [人形策略奖励函数](../wiki/concepts/humanoid-policy-reward-functions.md) — 读它是为了**区分**训练奖励项与验收指标，不要互相顶替
- [Query：人形动作跟踪方法选型](../wiki/queries/humanoid-motion-tracking-method-selection.md) — 选型侧的姊妹页

### 学完输出什么
- 把[配对报告](#lab-d27)交回 [M05](motion-control.md#module-m05) 或 [M07](motion-control.md#module-m07)。按动作族列独立初态数、重复次数、独立训练次数、完成率差与区间、误差和适用的敏捷或偏好指标。
- 按[分级验收](depth-sim2real.md#lab-d23)区分仿真、台架与整机的失败记录。只有仿真时可交 T3 报告，列出尚待实测的指标。

---

## Stage 5 ④ sim↔real 评测 gap 校准：排名还成不成立

**这一层最贵也最不可省：它决定前面所有层的分数能不能拿来做发版决策。**

### 前置知识
- Stage 3 或 Stage 4 内容（看被测对象是操作策略还是运控模型）
- 有真机（或云真机）可跑，哪怕样本量很小

### 核心问题
- 评测 gap 与策略迁移 gap 的区别：前者只要求 sim↔real **排名相关**，绝对成功率偏高可以接受
- 排名相关性什么时候会悄悄失效：训练管线与评测共享同一仿真分布（评测集泄漏）、基准被刷到饱和、分布漂移
- 真机样本贵到跑不动统计显著时怎么办：用仿真库做先验、换 anytime-valid 区间而不是硬凑 n

### 推荐做什么
- 挑 3–5 个 checkpoint 同时跑仿真与真机，算一次排名相关性（Spearman / Pearson），这比刷绝对分更有信息量
- 审一遍训练数据与评测场景的重叠度，明确列出哪些资产/布局是共享的
- 真机样本不足时，用下注式方法给出区间而不是点估计

### 推荐读什么
- [仿真 vs 真机评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md) — 可复现性 ↔ 代表性代价表与缩小 gap 的三条工程路线
- [仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md) — 把评测当可扩展闭环基建，把迭代速度从墙钟瓶颈换成算力瓶颈的前提条件
- [Bet4Sim2Real](../wiki/entities/paper-bet4sim2real.md) — 仿真库逐次下注换 anytime-valid 真机性能证书，平均收窄 51.6%；G1/NIST/Go2 回放已开源
- [RoboLab-120（NVIDIA）](../wiki/entities/robolab.md) — arXiv v4 报告跨策略仿真与 RoboArena 真机排名 Spearman ρ=0.94；它是聚合排名相关，不意味着逐任务或绝对 SR 的可迁移性。
- [RoboDojo](../wiki/entities/robodojo.md) 的 RealEval 云真机— 标准化真机侧的一种现成答案
- [SIMPLE：人形全身移动操作仿真基准](../wiki/entities/paper-loco-manip-161-075-simple.md) — Stage 5 的人形策略 sim↔real 对照；须区分论文 v2 的 16 项与官网的 60 项口径，并核对有限任务的真机迁移证据。
- [LocoManiLab：人形移动操作的仿真与真机对照](../wiki/entities/paper-locomanilab.md) — 三项匹配任务上，三种策略的平均排名在两域一致；场景是近似对应，且传送带任务成功判据不同，不能用仿真成功率直接估算真机通过率。
- [Humanoid World：按任务难度验证实机迁移](../wiki/entities/paper-humanoid-world.md) — G1 的基础交互有零样本真机验证；论文中的长程任务需少量真机示范微调，不能作为长程零样本成功或仿真／真机排名校准证据。
- [World Models as Unit Tests：代码世界模型做控制程序回归测试](../wiki/entities/world-models-as-unit-tests.md) — 34 个程序的模型内成功率与原模拟器相关 r=0.974，但绝对成功率偏乐观，**尚无物理真机 sim↔real 校准**；作为 Stage 5 的反例边界读。
- [Sim-to-Real 迁移下的策略评测](../wiki/entities/paper-sa-2508-11117-robot-policy-evaluation-for-sim-to-real-transfer.md) · [高斯重建做 real-to-sim 策略评测](../wiki/entities/paper-sa-2511-04665-real-to-sim-robot-policy-evaluation-with-gaussia.md)
- [PhAIL：第一性原理连续真机策略评测](../wiki/entities/paper-phail.md) — 面向真机策略的连续评测协议与统计可靠性设计
- [PrototypeBench：可复现场景、自动换景与过程理解真机评测](../wiki/entities/paper-prototypebench.md) — 区分 PBench-VLA 策略执行与 PBench-VLM 过程理解，以自动换景降低真机复测方差
- [VLA-HIL：嵌入式 VLA 硬件感知闭环评测](../wiki/entities/paper-vla-hil.md) — 在真实 Jetson Orin NX 与 Isaac Sim 闭环配对记录延迟、成功率、能耗、完成时间与 jerk
- [Sim2Real 纵深](depth-sim2real.md) · [Real2Sim 纵深](depth-real2sim.md) — 迁移侧与资产侧的展开版

### 学完输出什么
- 一条带**排名相关性证据**的结论，而不是"仿真里 92%"
- 一份评测集泄漏自查清单

---

## Stage 6 评测工程化、榜单治理与进阶方向

### 前置知识
- 完成 Stage 1–4 中与被测对象对应的分支；结论涉及真机时再完成 Stage 5

**方向 A：评测基建与集成成本**
- N 个策略 × M 个环境的集成爆炸怎么收敛成 O(N+M)；统一策略–环境契约与依赖隔离 serving 长什么样
- 关键词：[XPolicyLab](../wiki/entities/xpolicylab.md)（同一 adapter 服务 RoboTwin / RoboDojo-sim / RoboDojo-real）、[仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md)、[AgiBot 仿真训练与评测分类](../wiki/overview/agibot-release-category-02-sim-training-eval.md)
- [Yunzhu Li：下一项机器人任务的成本](../wiki/entities/article-yunzhu-li-cost-of-next-task.md) — Stage 6 工程验收观点：固定成功率、产出与风险阈值，再比较到达阈值的开发和运行成本；区分说明性目标与真实部署。
- [Poke & Wiggle 第 2 章：Agent 真机复现](../wiki/entities/paw-agent-native-cern.md) — Stage 6 按原始主张锁住基线语义，并用同布局复测与人工复核判断差异。
- [Obscura](../wiki/entities/obscura-browser.md) — Stage 6 的网页端测试工具例子：单独核对评测站的 DOM、渲染及会话隔离，不与机器人评测后端混为一谈。
- [RoboScope Kit：统一 Policy 接口与评测进程池](../wiki/entities/paper-roboscope-kit.md) — 对比 XPolicyLab 的侧重：保持原生 benchmark 规则，针对 K/g 独立调度、动作块边界渲染、并发搜索和总耗时审计；选型时分清同硬件提速与多卡增益

**方向 B：榜单治理与可复现性**

- [Embodied Olympics](../wiki/entities/paper-embodied-olympics.md) — 从轮式足球开放排名看赛制版本、配对程序池与正式计分的分工，并用固定对手复赛核验程序改动。
- verified 上榜要不要强制开源训推与权重、公布评测视频；合成训练 + 仅真实评测的挑战赛协议怎么设计
- 关键词：[RoboDojo](../wiki/entities/robodojo.md) 公益榜规则、[RoboSynChallenge](../wiki/entities/paper-robosynchallenge.md)（合成 state-action 训练 / 仅真机评测）、[VLA SOTA Leaderboard](../wiki/entities/vla-sota-leaderboard.md)
- [RoboElo：具身操作跨基准元分析](../wiki/entities/paper-roboelo-embodied-ai-progress.md) — 用共同策略校准四个仿真榜单，区分榜单饱和、逐任务难度与跨本体外推边界。

**方向 C：评测即后训练信号（评测–训练飞轮）**
- 把评测结论回灌训练：失败模式 → 数据补采 → 再评测；世界模型评估器与后训练如何耦合
- 关键词：[动作后果分类 04 · 评估与后训练](../wiki/overview/wm-action-consequence-category-04-eval-posttrain.md)、[具身世界模型六路线 · 评估路线](../wiki/overview/embodied-wm-route-evaluation.md)、[WAM 纵深](depth-wam.md) Stage 5 方向 C

**方向 D：专用域评测**
- 跨本体开放评测（[EmbodiVerse](../wiki/entities/paper-embodiverse.md) — 143 种机器人形态、1,000 项实景来源仿真任务及部署扰动，`MirroS-Lab/EmbodiVerse` 已开源）、开放世界实景仿真与确定性物理状态评分（[RobotArena∞ 360](../wiki/entities/paper-robotarena-infinity-360.md)）、编码智能体 Real2Sim 资产评测（[RoboSimReady](../wiki/entities/paper-robosimready.md)）、灵巧手物交互闭环重定向评测（[DexRetargetBench](../wiki/entities/dexretargetbench.md) — `DexRetargetBench/h2r-bench` Apache-2.0 已开源）、跨本体生成评测（[H2R-Bench](../wiki/entities/paper-h2r-bench.md)）、人机协作物理一致性（[Physics-Consistent HRC Benchmark](../wiki/entities/paper-physics-consistent-hrc-benchmark.md)）、双臂遥操作（[TeleopBench](../wiki/entities/paper-notebook-teleopbench-a-simulator-centric-benchmark-for-du.md)）
- 仿真与基准的整体谱系见 [论文笔记分类 11 · 仿真与基准](../wiki/overview/paper-notebook-category-11-simulation-benchmark.md)

---

## 快速入口汇总

| 阶段 | 核心问题 | 知识页入口 |
|------|---------|-----------|
| Stage 0 | 四层边界与代理指标陷阱 | [具身评测基准选型闭环](../wiki/overview/hub-embodied-eval-benchmark.md) |
| Stage 1 | MLLM 认知评测 | [RoboBench](../wiki/entities/robo-bench.md) |
| Stage 2 | 世界模型保真度 | [EWMBench](../wiki/entities/ewmbench.md) |
| Stage 3 | 任务侧策略成功率与过程判据 | [RoboDojo](../wiki/entities/robodojo.md) |
| Stage 4 | 运控模型跟踪精度与真机验收 | [运控模型评测指标](../wiki/concepts/motion-control-policy-evaluation-metrics.md) |
| Stage 5 | sim↔real 校准 | [仿真 vs 真机评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md) |
| Stage 6 | 评测基建与榜单治理 | [XPolicyLab](../wiki/entities/xpolicylab.md) |

## 和其他页面的关系

- 完整成长路线参考：[主路线：运动控制 → 物理智能全栈成长路线](motion-control.md)
- 相关纵深路线（按主题邻近，完整目录见 [路线总览](motion-control.md#depth-optional-index)）：
  - [Sim2Real](depth-sim2real.md) — 评测 gap 与真机部署对照
  - [机器人建模与数字孪生](depth-robot-modeling-digital-twin.md) — 本路线所依赖的标定仿真底座与孪生体自身 V&V 验证流程
  - [具身数据](depth-embodied-data.md) — 飞轮的验收侧
  - [VLA](depth-vla.md) — 认知/操作成功率评测的主要对象
  - [RL 运动控制](depth-rl-locomotion.md) — 运控指标与跟踪评测
  - [模型架构](depth-model-architecture.md) — 架构改动要靠分层评测证伪，别只看单一成功率
  - [智能体机器人（Agentic Robotics）](depth-agentic-robotics.md) — 模型 vs Harness 独立归因、Paused vs Live 实时掉分与 VA 基准（VABAR）评测场景展开
  - [RSI（递归自我改进）](depth-rsi.md) — 评测基准与不可作弊回归是自改进系统上线前的止损闸门

## 参考来源

- [具身评测基准选型闭环（知识链汇总）](../wiki/overview/hub-embodied-eval-benchmark.md)
- [Query：具身大模型评测基准选型闭环](../wiki/queries/embodied-eval-benchmark-selection-loop.md)
- [仿真 vs 真机评测 gap](../wiki/concepts/sim-vs-real-eval-gap.md) · [仿真评测基础设施](../wiki/concepts/simulation-evaluation-infrastructure.md)
- [RoboBench: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models as Embodied Brain](https://robo-bench.github.io) — RoboBench，arXiv:2510.17801
- [ESI-Bench: Towards Embodied Spatial Intelligence that Closes the Perception-Action Loop](https://arxiv.org/abs/2605.18746) — ESI-Bench，arXiv:2605.18746
- [EWMBench: Evaluating Scene, Motion, and Semantic Quality in Embodied World Models](https://arxiv.org/html/2505.09694v2#S1) — EWMBench
- [RoboDojo: A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies](https://robodojo-benchmark.com/) — RoboDojo，arXiv:2607.04434
- [PRM-as-a-Judge 1.5: A Toolkit for Robot Process Assessment](https://arxiv.org/abs/2608.14284) — PRM-as-a-Judge 1.5，arXiv:2608.14284
- [The Imitator Game: Benchmarking Robot Imitative Ability Beyond Action Prediction](https://arxiv.org/abs/2608.22301) — Imitator Game，arXiv:2608.22301
- [Betting for Sim-to-Real Performance Certificates](https://arxiv.org/abs/2608.21572) — Bet4Sim2Real，arXiv:2608.21572
- [SC3-Eval: Evaluating Robot Foundation Models via Self-Consistent Video Generation](https://arxiv.org/abs/2606.18610) — SC3-Eval，arXiv:2606.18610
- [运控模型评测指标](../wiki/concepts/motion-control-policy-evaluation-metrics.md) — Stage 4 的概念沉淀页
- [HumanTracker: Towards Comprehensive and Human-Aligned Motion Tracking Benchmark](https://arxiv.org/abs/2608.13555) — HumanTracker，arXiv:2608.13555（Stage 4 跟踪评测协议与 HumanScore）
- [HumanoidBench](https://github.com/carlosferrazza/humanoid-bench) · [TrackerLab](https://github.com/Renforce-Dynamics/trackerLab) — Stage 4 运控评测套件与统一跟踪实验接口
- [Locomotion](../wiki/tasks/locomotion.md) 的「评价指标」与「工程落地检查」小节
- [BEHAVIOR 2026 官方评测规则](https://behavior.stanford.edu/challenge/evaluation.html) — 部分完成度主分、机载观测约束与固定实例协议
- [有了Isaac Lab和MuJoCo，为什么还会出现 mjlab、Newton、UniLab、Genesis？](https://mp.weixin.qq.com/s/Z9pgVa48wQKLYVRD3psnhw) — 机器人训练栈分层

- [XVINavBench](../wiki/entities/xvinavbench.md) — 真实扫描人形仿真导航；有序访问、STOP、部分进度与同版本榜单。
