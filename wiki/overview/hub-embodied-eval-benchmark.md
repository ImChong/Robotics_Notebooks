---
type: overview
tags: [hub, embodied-eval-benchmark, benchmark, evaluation, mllm, world-model, sim2real]
status: complete
updated: 2026-12-14
related:
  - ../entities/roborookie.md
  - ../entities/inspect-robots.md
  - ../entities/robocurve.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ../concepts/motion-control-policy-evaluation-metrics.md
  - ../concepts/sim-vs-real-eval-gap.md
  - ../entities/robo-bench.md
  - ../entities/esi-bench.md
  - ../entities/paper-daily-omni.md
  - ../entities/ewmbench.md
  - ../entities/paper-worldscore.md
  - ../entities/paper-worldroambench.md
  - ../entities/paper-harnesseval-w.md
  - ../entities/paper-gigaworld-1-policy-evaluation.md
  - ../entities/paper-worldecho-worldsync.md
  - ../entities/robodojo.md
  - ../entities/paper-robodojo-mirror.md
  - ../entities/paper-iclworld.md
  - ../entities/paper-robowild.md
  - ../entities/paper-mind2act-world.md
  - ../entities/paper-gm-100.md
  - ../entities/paper-coap-embodied-turing-machines.md
  - ../entities/robolab.md
  - ../entities/behavior-challenge-2026.md
  - ../entities/libero-benchmark.md
  - ../entities/robocasa.md
  - ../entities/manda-robotics-open-policy-evaluation.md
  - ../entities/paper-prm-as-a-judge.md
  - ../entities/xpolicylab.md
  - ../entities/paper-softvtbench.md
  - ../entities/paper-mmhu.md
  - ../entities/paper-omnicompass.md
  - ../entities/dexbench.md
  - ../entities/paper-hand-erc-benchmarking-dexterity.md
  - ../entities/paper-dexholdem.md
  - ../entities/paper-imitator-game.md
  - ../entities/paper-bet4sim2real.md
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../entities/paper-failbench.md
  - ../entities/paper-libero-recover.md
  - ../entities/rle-bench.md
  - ../entities/paper-karma-hand-metric.md
  - ../entities/artificial-analysis.md
  - ./frontier-models-3d-cad-robotics-survey.md
original:
  - ../../sources/papers/robobench_reading_arxiv_2510_17801_hub_eval.md
sources:
  - ../../sources/papers/robo_bench_arxiv_2510_17801.md
  - ../../sources/papers/ewmbench.md
  - ../../sources/papers/worldscore_arxiv_2504_00983.md
  - ../../sources/papers/worldroambench_arxiv_2606_31672.md
  - ../../sources/papers/harnesseval_w_arxiv_2608_16859.md
  - ../../sources/papers/esi_bench_arxiv_2605_18746.md
  - ../../sources/papers/daily_omni_arxiv_2505_17862.md
  - ../../sources/papers/robodojo_arxiv_2607_04434.md
  - ../../sources/papers/mind2act-world-arxiv-2611-26444.md
  - ../../sources/papers/coap_embodied_turing_machines_arxiv_2610_12369.md
  - ../../sources/papers/prm_as_a_judge_arxiv_2608_14284.md
  - ../../sources/papers/softvtbench_arxiv_2607_04234.md
  - ../../sources/papers/mmhu_arxiv_2507_12463.md
  - ../../sources/papers/omnicompass_arxiv_2610_18829.md
  - ../../sources/sites/omnicompass-netlify-app.md
  - ../../sources/sites/dexbench-org.md
  - ../../sources/papers/hand_erc_benchmarking_arxiv_2609_05585.md
  - ../../sources/sites/hand-erc-benchmarking.md
  - ../../sources/papers/imitator_game_arxiv_2608_22301.md
  - ../../sources/repos/the-imitator-game.md
  - ../../sources/datasets/ig-10k.md
  - ../../sources/papers/bet4sim2real_arxiv_2608_21572.md
  - ../../sources/sites/rle-bench-github-io.md
  - ../../sources/blogs/rle_bench_introducing_blog_2026-09-14.md
  - ../../sources/papers/karma_hand_metric_arxiv_2605_15548.md
  - ../../sources/repos/libero-plus.md
  - ../../sources/repos/libero-pro.md
  - ../../sources/repos/robotwin-2.md
  - ../../sources/repos/behavior-1k-challenge.md
  - ../../sources/sites/libero-pro-project.md
  - ../../sources/sites/robotwin-platform.md
  - ../../sources/sites/behavior-challenge.md
summary: "具身评测基准选型闭环知识链枢纽：把具身大脑/MLLM 认知评测 → 世界模型预测保真度评测 → 策略任务成功率评测 → sim↔real 评测 gap 校准 四层评测，从分散的评测基准实体页收拢为一条可导航的选型链，统一各层测什么、用什么代表性基准、指标的可复现性/真实代表性/过程 vs 结果/成本取舍入口。"
---

# 具身评测基准选型闭环（知识链汇总）

> **知识链定位**：本页是「MLLM 认知评测 → 世界模型预测保真度评测 → 策略任务成功率评测 → sim↔real 评测 gap 校准」四层具身评测基准的统一入口，把近期收录的 RoboBench / ESI-Bench / Daily-Omni / EWMBench / GigaWorld-1 等评测基准从分散的实体页收拢为一条可导航的选型链。它是「[具身大模型分类学选型闭环](./hub-embodied-foundation-model.md)」的评测姊妹篇——前者回答「选哪一类具身大模型」，本知识链回答「怎么评测/证明它」。

## 一句话定义

**具身评测基准选型闭环** 指按 **具身大脑/MLLM 认知评测 → 世界模型预测保真度评测 → 策略任务成功率评测 → sim↔real 评测 gap 校准** 逐层分工的评测谱系，各层共享「测什么 / 用什么代表性基准 / 指标怎么读」的方法学底座，但在可复现性、真实代表性、过程 vs 结果指标、成本上各有取舍，需按评测目的组合选型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| MLLM | Multimodal Large Language Model | 多模态大模型，作为具身大脑的认知评测对象 |
| EWM | Embodied World Model | 具身世界模型，视频生成保真度评测对象 |
| WM | World Model | 世界模型，时序预演与预测保真度 |
| VLA | Vision-Language-Action | 视觉-语言-动作策略，成功率评测对象 |
| WMES | World Model Evaluation Score | GigaWorld-1 世界模型评估综合分 |
| gap | Sim-to-Real Evaluation Gap | 仿真评测结论外推真机的偏差 |

## 为什么重要

- **感知反事实：** [RoboDojo-Mirror](../entities/paper-robodojo-mirror.md) 固定任务与策略，加入镜面和几何匹配的不反光挡板，分开测量倒影混淆与实体障碍。
- **规则理解与实际执行：** [ICLWorld](../entities/paper-iclworld.md) 对照计算机任务和机器人任务，单独测规则问答与物理完成率，避免把认知得分当成闭环成功率。

- **策略成功率层案例：** [COAP](../entities/paper-coap-embodied-turing-machines.md) 在 RoboDojo 42 个双臂仿真任务上报告 70.24% 成功率；它是作者报告的仿真结果，不是官方 verified 榜单成绩，且论文未提供 COAP 可运行代码入口。

- **补一条贯通的评测选型视角**：仓库已有各评测基准的实体页，但缺「从认知到真机逐层测什么、各基准边界与取舍」的统一决策入口。
- **暴露评测层间取舍矛盾**：仿真基准易复现 vs 真机代表性、任务成功率 vs 过程/中间指标、世界模型视频质量 ≠ 下游策略收益、MLLM 认知评分 ≠ 可执行动作能力——这些矛盾只有并置在一条链上才看得清（详见事实库对应矛盾检测规则）。
- **与选型闭环同向**：选出一类具身大模型后，唯有可信评测才能证明其收益，评测选型是模型选型的验收环节。

**通用模型榜单与具身基准的边界：** [Artificial Analysis](../entities/artificial-analysis.md) 可用于比较大模型能力、推理服务速度与价格，适合具身系统的上游模型初筛；它不测机器人任务成功率、接触安全或 sim-to-real 泛化，因此应与下列具身专用评测分层使用。

## 四层评测选型闭环

| 层次 | 测什么 | 代表基准 | 站内入口 |
|------|--------|----------|----------|
| ① 认知评测 | MLLM 作为 embodied brain 的感知/规划/推理能力；另含日常 AV 时序对齐；驾驶人本 Behavior VQA 见 MMHU | RoboBench、ESI-Bench、Daily-Omni；驾驶相邻 **MMHU** | [RoboBench](../entities/robo-bench.md)、[ESI-Bench](../entities/esi-bench.md)、[Daily-Omni](../entities/paper-daily-omni.md)、[MMHU](../entities/paper-mmhu.md) |
| ② 预测保真度评测 | 世界模型视频生成的时序/轨迹/语义保真度；长视频物理/3D/交互诊断见 **WorldOlympiad**；WorldArena Track 1 测视频质量，Track 2 测功能效用；开放域多场景世界生成另见 WorldScore；长程稳定性另见 WorldRoamBench | EWMBench、GigaWorld-1 WMBench；WorldArena、WorldOlympiad、WorldScore / **WorldRoamBench** / HarnessEval-W（相邻）；WorldEcho | [EWMBench](../entities/ewmbench.md)、[WorldArena](../entities/worldarena.md)、[WorldOlympiad](../entities/worldolympiad.md)、[GigaWorld-1 策略评估](../entities/paper-gigaworld-1-policy-evaluation.md)、[WorldScore](../entities/paper-worldscore.md)、[WorldRoamBench](../entities/paper-worldroambench.md)、[HarnessEval-W](../entities/paper-harnesseval-w.md)、[WorldEcho / WorldSync](../entities/paper-worldecho-worldsync.md) |
| ③ 策略成功率评测 | 下游 VLA/策略的任务成功率与泛化 | GigaWorld-1 评估器、仿真闭环、**RoboDojo**、**RoboLab**、**RoboWild（复杂仿真场景中的 VLM-RUA）**；**开源策略横评 + 失败模式审计** 另见 **Manda 2026**；**真机优先 harness** 另见 **Inspect Robots**；接触安全另见 **SoftVTBench**；工业灵巧规格见 **DexBench**（评测仓待发布）；**多指 dexterity 四层归因**见 **HAND ERC**（DexNex 16 原子任务，规范站已公开）；真机扑克灵巧见 **DexHoldem**（报 SPSR）；成功判据本身另见 **Imitator Game**（目标等价而非轨迹相似）；**执行失败恢复** 另见 **LIBERO-Recover**（RSR，非理想初态） | [GigaWorld-1 策略评估](../entities/paper-gigaworld-1-policy-evaluation.md)、[RoboDojo](../entities/robodojo.md)、[RoboWild](../entities/paper-robowild.md)、[RoboLab](../entities/robolab.md)、[Manda 开源策略横评](../entities/manda-robotics-open-policy-evaluation.md)、[Inspect Robots](../entities/inspect-robots.md)、[SoftVTBench](../entities/paper-softvtbench.md)、[DexBench](../entities/dexbench.md)、[HAND ERC 灵巧评测综述](../entities/paper-hand-erc-benchmarking-dexterity.md)、[DexHoldem](../entities/paper-dexholdem.md)、[Imitator Game](../entities/paper-imitator-game.md)、[LIBERO-Recover](../entities/paper-libero-recover.md)、[仿真评测基建](../concepts/simulation-evaluation-infrastructure.md) |
| ④ sim↔real gap 校准 | 评测结论能否外推到真机 | real-to-sim 相关性、RoboDojo RealEval、**Robocurve 独立真机报告**、代表性代价；真机样本量不足另见 **Bet4Sim2Real**（仿真库下注换 anytime-valid 区间） | [仿真 vs 真机评测 gap](../concepts/sim-vs-real-eval-gap.md)、[RoboDojo](../entities/robodojo.md)、[Robocurve](../entities/robocurve.md)、[Bet4Sim2Real](../entities/paper-bet4sim2real.md) |
| ③′ 运控横切 | 被测对象换成 locomotion / whole-body tracking / MPC-WBC 时的指标体系：跟踪误差、命令跟随、求解实时性、硬件裕度 | HumanTracker、HumanoidBench、TrackerLab、Barkour | [运控模型评测指标](../concepts/motion-control-policy-evaluation-metrics.md)、[HumanTracker](../entities/paper-humantracker.md)、[HumanoidBench](../entities/humanoid-bench.md)、[TrackerLab](../entities/trackerlab.md) |
| ③″ agentic 工程 | **Coding agent** 能否像 RLE 一样在仿真中 **观察—实验—改代码—交付 artifact**（控机 / harness / recipe / 感知 / 机械设计） | **RLE-Bench**（Harbor + hidden test；RLE Index） | [RLE-Bench](../entities/rle-bench.md)、[ASPIRE](../methods/aspire.md)、[ENPIRE](../methods/enpire.md) |
| ③‴ 手型 kinematic | **URDF 阶段** rolling-pinch **平移/旋转/seed** 下界（无控制器） | **KaRMA**（KaRMA-T/R/S；16 手榜） | [KaRMA](../entities/paper-karma-hand-metric.md)、[HAND ERC](../entities/paper-hand-erc-benchmarking-dexterity.md)、[All Hands Up](../entities/all-hands-up.md) |
| 端到端 | 四层如何逐层选型取舍 | 选型决策树 | [评测基准选型闭环 Query](../queries/embodied-eval-benchmark-selection-loop.md) |

**真实机器人长尾操纵评测：** [GM-100（The Great March 100）](../entities/paper-gm-100.md) 从人–物交互原语设计 100 项细粒度双臂任务，联合报告 SR 与 PSR；Cobot Magic 为 100 项、Xtrainer 为前 10 项，真机结果应与仿真榜分开比较。

## 仿真操纵基准：按任务分布选，不按总分硬排

这些基准覆盖不同任务和环境分布，成功率不能直接横向比较。先选择与目标能力相符的评测，再对齐机器人、观察/动作接口、任务子集和版本。

| 基准 | 主要测量对象 | 适合回答的问题 | 站内来源 |
|------|--------------|----------------|----------|
| **LIBERO / LIBERO-Plus / LIBERO-PRO** | 语言条件桌面操作、知识迁移与分布变化 | 策略是否记住轨迹；对视角、布局、物体、状态和指令扰动是否稳健 | [LIBERO 主实体](../entities/libero-benchmark.md)、[Plus](../../sources/repos/libero-plus.md)、[PRO](../../sources/repos/libero-pro.md) |
| **RoboCasa365** | 厨房家庭操作、多任务与复合任务泛化 | 策略能否在多布局厨房完成日常任务 | [RoboCasa 实体](../entities/robocasa.md)、[项目归档](../../sources/repos/robocasa.md) |
| **RoboTwin 2.0** | 双臂协作操作、合成数据与域随机化 | 合成数据和随机化能否提升未见场景的双臂操作鲁棒性 | [项目归档](../../sources/repos/robotwin-2.md) |
| **BEHAVIOR-1K / 2026 Challenge** | 家庭尺度长时程任务、导航与物体状态变化 | 策略能否跨房间执行家务并满足终态条件；Q-score 的部分目标完成度与完整成功率需分开报告 | [2026 Challenge 实体](../entities/behavior-challenge-2026.md)、[挑战源码归档](../../sources/repos/behavior-1k-challenge.md) |
| **RoboLab-120** | 高保真仿真中的通用操纵策略 | 真机数据策略在仿真新任务上的表现如何 | [RoboLab 实体](../entities/robolab.md) |
| **RoboRookie** | 未知数量隐藏目标的主动搜索、收集及自主停止 | 智能体会不会在尚有目标时误停，或在空回合仍持续搜索 | [RoboRookie 实体](../entities/roborookie.md) |

**选型提示：** LIBERO 扰动扩展适合检查记忆依赖；RoboTwin 聚焦双臂与合成数据，RoboCasa 聚焦厨房分布，BEHAVIOR 聚焦长时程家务，RoboLab 关注真机训练策略在高保真仿真中的表现。它们互补，不能用单一平均成功率构成统一排名。

## 核心原理

四层分工的方法学底座（以下 RoboBench 细节出自一手论文通读归档 [robobench_reading_arxiv_2510_17801_hub_eval](../../sources/papers/robobench_reading_arxiv_2510_17801_hub_eval.md)，其余层的结论以各实体页为准）：

- **按执行流水线切分能力**：RoboBench 把 MLLM 具身大脑拆成意图理解 → 感知 → 规划 → affordance → 失败诊断五维（14 能力、25 任务、6092 QA），本页 ① 层的认知评测即此思路；各维度分数可单独归因，而非只看最终成功率。
- **开放式规划用结构化裁判而非文本相似度**：长程规划以 DAG 编码偏序，分 NodeCorrectness（skill/object/param 精确匹配）与 TaskCompletion（MLLM 世界模拟 rollout 判关键物体状态里程碑），与人评 r = 0.83，高于 LLM 直接打分基线的 0.73。
- **代理指标要回到下游校验**：RoboBench 把认知分与 VLM→VLA 在 CALVIN / LIBERO-10 上的成功率做相关，CALVIN 与 object/scene 感知 r 约 0.83–0.88，LIBERO 与 affordance r = 0.677（p = 0.065，未达常规显著，仅 8 个模型）；说明「哪项能力有预测力」随下游基准而变。这正是本 hub 强调跨层代理指标须校准的依据。
- **评测器自身要做鲁棒性检验**：跨评审模型 / prompt 的一致性（ICC）、标注噪声扰动、纯文本基线（排除语言先验）是同类 MLLM-as-judge 基准应有的配套（推断：可迁移到 ② 层的世界模型裁判）。

## 评测选型的关键取舍

- **认知—动作组合不能靠单项分数替代：** [Mind2Act World](../entities/paper-mind2act-world.md) 使用 10 个 Mind、10 个 Act 与 10 个 Mind2Act 任务分开测记忆推理、精细接触与“执行→核验反馈→修复决策”，让失败按阶段定位；仅适用于当前双臂仿真及其固定工具/预算协议。

- **高处长时程维护**：[Fiatlux](../entities/paper-fiatlux.md)提供 G1 攀梯换灯的十二子任务门控。部分进度不是成功率；八项遥操作可达与四项攀爬欠验证须分别报告，子任务独立重置也不能证明完整串联成功。

- **可复现性 vs 真实代表性**：仿真基准在吞吐/可控/可复现上占优，代价是牺牲真实接触、感知噪声与长尾分布的代表性；评测结论能否外推真机取决于 real-to-sim 相关性。
- **过程指标 vs 结果指标**：任务成功率（结果）直观但掩盖长尾失败模式；过程/中间指标可归因但可能与真实收益脱钩。
- **代理指标 ≠ 下游收益**：世界模型视频质量高 ≠ 下游策略收益高、MLLM 认知评分高 ≠ 可执行动作能力强，跨层用代理指标要警惕。
- **单任务过拟合 vs 跨任务泛化**：基准饱和 ≠ 真实场景就绪，评测集泄漏与分布漂移会致虚高。

## 架构与路线图

```mermaid
flowchart TD
    L1["1. 认知评测 (MLLM 大脑: RoboBench / ESI-Bench / Daily-Omni / MMHU)"]
    L2["2. 预测保真度评测 (EWM: EWMBench / WorldArena / WorldOlympiad / GigaWorld-1 / WorldScore)"]
    L3["3. 策略成功率评测 (RoboDojo / RoboLab / LIBERO / RoboCasa / RoboTwin / BEHAVIOR / GM-100 / Inspect Robots)"]
    L4["4. sim-real gap 校准 (RealEval / Robocurve / Bet4Sim2Real)"]
    Cross["横切评测: 运控指标 (HumanTracker/HumanoidBench) · agentic 工程 (RLE-Bench) · 手型运动学 (KaRMA)"]

    L1 -->|"相关性不等同动作可执行"| L2
    L2 -->|"视频质量不等同策略收益"| L3
    L3 -->|"仿真易复现 vs 真机代表性"| L4
    L3 --- Cross
```

## 与其他知识链的关系

- **[具身大模型分类学选型闭环](./hub-embodied-foundation-model.md)**：模型选型的家族谱系，本知识链为其验收环节。
- **[仿真到现实（Sim2Real）](./hub-sim2real.md)**：④ 层 sim↔real gap 校准与 sim2real 迁移共享同一物理根因。

## 工程实践

- **选型顺序（推断，综合本页四层表）**：先按评测目的定层（选骨干 → ①；选世界模型 → ②；选策略 → ③；声称可外推真机 → ④），再在层内选与机器人形态、观察/动作接口、任务分布对齐的基准，最后核对版本与子集；跨基准成功率不做硬排名。
- **选 VLM 骨干**：可用 ① 层中与下游基准相关的维度做初筛（RoboBench 显示 CALVIN 类长程任务偏重感知、LIBERO 类偏重 affordance），但只是相关性证据，最终仍须下游微调验证。
- **读榜注意**：核对评测器是否为 LLM 裁判及其一致性报告、真机 vs 仿真数据来源、是否有纯文本 / 随机基线、闭源模型版本是否可复现。
- **落地入口**：具体选型决策树见 [评测基准选型闭环 Query](../queries/embodied-eval-benchmark-selection-loop.md)；仿真评测工程见 [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)。

## 局限

- 本页是枢纽，只做分层导航，各基准的数值与结论以实体页及其原文为准；不同基准的分数口径不同，不能横向比较。
- 认知评测（①）分数不等于可执行动作能力：RoboBench 自身报告执行层失败诊断即使是人类也仅约 47，且与下游 VLA 的相关性随基准变化、样本量小（8 个模型），仅为趋势证据。
- MLLM-as-judge 类评测依赖裁判模型与 prompt；RoboBench 报告 node 层 ICC 0.948 但 composite 层较低（约 0.85–0.90），标注删除会抬高完成度分。
- 评测榜单易随模型迭代与数据泄漏而饱和；本页收录的 2026 年新基准多为单一论文来源，尚缺独立复现。
- 本页未覆盖所有具身评测基准，收录以仓库已 ingest 条目为限。

## 实时动态操作补充

- [RUABench](../entities/paper-ruabench.md)：用冻结布局对照离线与多档实时运行，分开评估完成度与推理时延造成的损失。

## 关联页面

- [AIRIS](../entities/paper-airis.md) — 在第一视角视频流中测社交理解与恰当的主动判断，不等同于机器人执行。
- [ROAM-Bench](../entities/paper-roam-bench.md) — 在可交互空间里检验主动找证据和验证答案，不与固定视角知识问答混算。
- [WorldReforge](../entities/paper-worldreforge.md) — 用仿真失败轨迹校准动作条件未来预测，区分视频观感、可见点运动与动作响应。
- [Real2SimLab](../entities/paper-real2simlab.md) — 以可执行仿真程序为共通交付物，连接数据重建、冻结重跑和原生评分。

- [具身大模型评测基准选型闭环 Query](../queries/embodied-eval-benchmark-selection-loop.md)
- [FailBench](../entities/paper-failbench.md) — VLM 失败裁判跨源基准；接触装配 balanced accuracy ≤0.60（③ 层相邻）
- [LIBERO-Recover](../entities/paper-libero-recover.md) — 从真实执行失败态测 RSR；标准 LIBERO 排名不能预测恢复力（③ 层相邻）
- [RLE-Bench](../entities/rle-bench.md) — coding agent 全栈 RLE 资格考：九任务四工作流 + Harbor hidden test（③″ agentic 工程）
- [Embodied First Exam](../entities/embodied-first-exam.md) — coding agent 在冻结机器人任务场景中的编程—运行—验证考核（Harbor 运行）
- [KaRMA](../entities/paper-karma-hand-metric.md) — URDF-only rolling-pinch 运动学指标 KaRMA-T/R/S（③‴ 手型 kinematic 预筛）
- [运控模型评测指标](../concepts/motion-control-policy-evaluation-metrics.md) — 运控模型（locomotion / WBT / MPC-WBC）侧的指标体系，与 ③ 层任务成功率互补
- [仿真 vs 真机评测 gap](../concepts/sim-vs-real-eval-gap.md)
- [RoboBench](../entities/robo-bench.md)
- [ESI-Bench](../entities/esi-bench.md)
- [Daily-Omni](../entities/paper-daily-omni.md) — 日常音视频跨模态时序对齐（① 层）
- [EWMBench](../entities/ewmbench.md)
- [WorldArena](../entities/worldarena.md) — Track 1 视频质量与 Track 2 功能效用评测
- [WorldOlympiad](../entities/worldolympiad.md) — 物理、几何与长程交互诊断
- [WorldScore](../entities/paper-worldscore.md) — 开放域 3D/4D/视频多场景世界生成统一榜（② 层相邻，非操纵轴）
- [WorldRoamBench](../entities/paper-worldroambench.md) — 交互世界模型长程稳定性（Action/Vision/Physics/Memory 四维；② 层）
- [HarnessEval-W](../entities/paper-harnesseval-w.md) — 交互式世界模型 agentic 评测（干预/持久证据树；② 层相邻，非操纵轴）
- [WorldEcho / WorldSync](../entities/paper-worldecho-worldsync.md) — off-expert 动作跟随（视觉门控 + \(\mathrm{SE}(3)\) NDTW；② 层）
- [GigaWorld-1 策略评估](../entities/paper-gigaworld-1-policy-evaluation.md)
- [RoboDojo](../entities/robodojo.md)
- [COAP：具身图灵机与代码策略](../entities/paper-coap-embodied-turing-machines.md) — 显式代码策略；RoboDojo 42 项双臂仿真报告 70.24%，不代表真机结果。
- [前沿模型 × 3D/CAD/机器人 Living Survey（MIT CDFG）](./frontier-models-3d-cad-robotics-survey.md) — 345 帖 horizon scan：harness 归因、RoboDojo progress、演示 vs 可复现代码 Tier
- [RoboLab](../entities/robolab.md) — 120 任务高保真 sim 榜
- [Manda 开源策略横评](../entities/manda-robotics-open-policy-evaluation.md) — RoboLab-120 五策略 6k episode 行为审计（2026-09）
- [Inspect Robots](../entities/inspect-robots.md) — 真机优先 EvalLog + Rerun harness（③ 层；MIT）
- [Robocurve](../entities/robocurve.md) — 独立 physical AI 能力报告（④ 层 adjacent）
- [PRM-as-a-Judge](../entities/paper-prm-as-a-judge.md) — 过程评测 OPD（③ 层，可挂已有 rollout）
- [SoftVTBench](../entities/paper-softvtbench.md) — 可变形视触觉 Goal/Safety Success（③ 层过程安全）
- [HAND ERC 灵巧评测综述](../entities/paper-hand-erc-benchmarking-dexterity.md) — 多指 dexterity 四层 benchmark + DexNex 16 原子任务（arXiv:2609.05585）
- [DexBench](../entities/dexbench.md) — 工业灵巧规格（OSC / 18 任务）；规范已公开，Arena 仍标 coming soon
- [DexHoldem](../entities/paper-dexholdem.md) — ③ 层真机扑克灵巧：SPSR ≠ TCR；策略仓与数据已开源
- [Imitator Game](../entities/paper-imitator-game.md) — L0–L3 意图级模仿基准（③ 层成功判据：目标等价而非轨迹相似）
- [Bet4Sim2Real](../entities/paper-bet4sim2real.md) — 仿真库下注换 anytime-valid 真机性能证书（④ 层，真机样本贵时收窄区间）
- [MMHU](../entities/paper-mmhu.md) — 驾驶场景人体行为多模态基准（① 层相邻）
- [OmniCompass](../entities/paper-omnicompass.md) — 视频时空 grounding 与 VL / AV 理解基准（① 层上游评测）
- [XPolicyLab](../entities/xpolicylab.md)
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md)
- [AST（arXiv:2611.14111）](../entities/paper-ast-task-information.md) — 以任务信息获取进展与无效重复摩擦度量运行过程，不等于单一完成率指标
- [LEASH / RoboRisk（arXiv:2611.14115）](../entities/paper-leash.md) — 用任务/动作/提交三级语义安全检查配合五类闭环风险评测，仍非形式化安全证明
- [Safe Depth（arXiv:2611.13769）](../entities/paper-safe-depth.md) — 对单目深度偏差、不确定性和 Nav2 导航碰撞率进行仿真对照，真实部署还缺里程计与域迁移验证

## 参考来源

- [GM-100 论文全文通读归档](../../sources/papers/gm100_arxiv_2601_11421.md) — 长尾任务设计及 SR/PSR 评测

- [RoboBench 通读归档](../../sources/papers/robobench_reading_arxiv_2510_17801_hub_eval.md) — 一手论文通读（五维、世界模拟器评测、与 VLA 相关性）

- [Fiatlux 论文归档](../../sources/papers/fiatlux_arxiv_2609_38216.md) — 攀爬、易碎物与长时程任务评分

- [RoboBench 论文](../../sources/papers/robo_bench_arxiv_2510_17801.md) — MLLM 具身大脑五维评测
- [EWMBench 论文](../../sources/papers/ewmbench.md) — 具身世界模型视频生成评测
- [WorldScore 论文](../../sources/papers/worldscore_arxiv_2504_00983.md) — 多场景相机可控世界生成统一评测
- [WorldRoamBench 论文](../../sources/papers/worldroambench_arxiv_2606_31672.md) — 交互世界模型长程稳定性基准
- [HarnessEval-W 论文](../../sources/papers/harnesseval_w_arxiv_2608_16859.md) — 交互式世界模型 agentic 评测
- [ESI-Bench 论文](../../sources/papers/esi_bench_arxiv_2605_18746.md) — 具身空间智能评测
- [Daily-Omni 论文](../../sources/papers/daily_omni_arxiv_2505_17862.md) — 日常 AV 跨模态时序对齐
- [RoboDojo 论文](../../sources/papers/robodojo_arxiv_2607_04434.md) — 统一 sim-and-real 通用操纵评测
- [PRM-as-a-Judge 论文](../../sources/papers/prm_as_a_judge_arxiv_2608_14284.md) — 过程评测 OPD
- [SoftVTBench 论文](../../sources/papers/softvtbench_arxiv_2607_04234.md) — 可变形视触觉 Goal/Safety Success
- [MMHU 论文](../../sources/papers/mmhu_arxiv_2507_12463.md) — 驾驶人本 Behavior VQA / 运动评测
- [OmniCompass 论文](../../sources/papers/omnicompass_arxiv_2610_18829.md) — 视频时空 grounding / AV 理解评测
- [OmniCompass 项目页](../../sources/sites/omnicompass-netlify-app.md) — 代码与数据入口核查
- [Imitator Game 论文](../../sources/papers/imitator_game_arxiv_2608_22301.md) — L0–L3 意图级模仿评测协议
- [Bet4Sim2Real 论文](../../sources/papers/bet4sim2real_arxiv_2608_21572.md) — 下注式 anytime-valid 真机性能证书
- 本页归纳自 [评测基准选型闭环 Query](../queries/embodied-eval-benchmark-selection-loop.md) 及各评测基准实体/概念页

## 继续阅读

- 选型决策：[具身大模型评测基准选型闭环 Query](../queries/embodied-eval-benchmark-selection-loop.md)
- gap 校准：[仿真 vs 真机评测 gap](../concepts/sim-vs-real-eval-gap.md)、[Sim2Real 枢纽](./hub-sim2real.md)
- 认知层一手论文：[RoboBench](../entities/robo-bench.md) 及其归档 [通读笔记](../../sources/papers/robobench_reading_arxiv_2510_17801_hub_eval.md)
- 模型选型侧：[具身大模型分类学选型闭环](./hub-embodied-foundation-model.md)

