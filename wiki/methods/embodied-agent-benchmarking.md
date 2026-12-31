---
type: method
tags: [robotics, evaluation, benchmark]
status: complete
updated: 2026-12-31
summary: "固定任务与预算做可复现回归，或用配对盲测比较开放式真机表现；两类评测分别报告成功、进度与失效。"
sources:
  - ../../sources/papers/roboarena_arxiv_2506_18123.md
original:
  - ../../sources/papers/roboarena_arxiv_2506_18123.md
related:
  - ../entities/article-yunzhu-li-cost-of-next-task.md
  - ../entities/paper-talk2switch.md
  - ../entities/paper-egoprobe.md
  - ../entities/xvinavbench.md
  - ../entities/paper-wam-vs-vla-controlled.md
  - ../entities/paper-spatial-coding-first-exam.md
  - ../entities/paper-embodigrade.md
  - ../entities/paper-amind.md
  - ../entities/paper-slap-semantic-latents.md
  - ../entities/paper-robotouch.md
  - ../entities/paper-reset-vla-failure-detection.md
  - ../entities/paper-roborsibench.md
  - ../entities/roborookie.md
  - ../entities/robodeploy-0.md
  - ../concepts/ai-agent-evaluation.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ../queries/embodied-eval-benchmark-selection-loop.md
  - ./roboarena.md
---

# Embodied Agent Benchmarking · 具身智能体评测方法

## 一句话定义

将任务、环境、交互接口和预算写成可复核的协议，再用轨迹证据衡量智能体是否完成物理目标，而不只看它是否给出了正确的计划。

## 英文缩写速查

| 缩写 | 英文全称 | 说明 |
|---|---|---|
| API | Application Programming Interface | 评测环境暴露的观测、动作及复位接口 |
| BT | Bradley–Terry | 用配对偏好推断相对能力的统计模型，本页不指行为树 |
| CI | Confidence Interval | 根据重复样本估计指标的不确定性 |

## 为什么重要

同一模型换了摄像头、动作分频、超时限制或人工接管条件，即可能得到不同结果。把这些差异与模型一起报告，才能区分模型能力、环境变化和评测流程变化。固定集合适合稳定回归；只用一个固定集合又容易遗漏真实环境长尾。

## 核心机制

| 设计 | 适用场景 | 必须保留的证据 |
|---|---|---|
| 固定任务与复位 | 版本回归、单因素消融 | 任务与场景版本、同一初始条件/种子、共同的终止判据 |
| 同场景匿名 A/B | 比较可在相同本体运行的通用策略 | 成对复位、超时、匿名分派、每路进度、偏好与轨迹 |
| 仿真或日志回放 | 快速筛选和定位接口故障 | 环境版本、扰动范围或回放限制；不能据此宣称真机闭环可靠 |

```mermaid
flowchart LR
  goal["定义目标、成功条件与风险边界"] --> freeze["固定接口、预算和复位规则"]
  freeze --> mode{"回答哪类问题"}
  mode -->|"版本回归"| fixed["固定任务集合与种子"]
  mode -->|"开放场景比较"| paired["匿名 A/B、对子内复位"]
  fixed --> traces["记录轨迹、超时与接管"]
  paired --> traces
  traces --> metrics["分层报告、比较与复核失败"]
```

[RoboArena](./roboarena.md) 的实例是 DROID 真机操作：中央服务器分配匿名策略对，同一评测员让两路策略顺序运行并尽量匹配初始条件，随后提交进度、主观偏好、解释及轨迹。论文的全局排序依赖跨任务聚合；配对偏好和绝对任务成功率是不同输出。

## 主要技术路线

- **固定任务复测：** 用同一组复位和种子检验版本回归。
- **开放场景配对：** 用匿名策略对检验同场景相对能力，保留偏好及独立成功证据。
- **分阶段筛选：** 从日志或仿真定位接口问题，再对关键结果做真机复核。

## 工程实践

1. 在运行前定好任务版本、初始摆位、公平的观测条件、动作表示与控制频率；同步记录模型、环境和策略端点版本。
2. 定义完成、部分完成、超时、危险终止、传感故障与人为接管的归类，并明确分母。接管后的成功不等同于自主成功。
3. 先按任务、本体及场景报告样本量与成功率，再给聚合数；同一场景的多次运行有关联时，保留成对结果，用场景或试验对为单位估计不确定性。
4. 保存首帧、指令、时间戳、动作、终止原因和复核用记录；明确哪个环节有权停机。将开放盲测与固定回归并行使用，不让单一排名替代诊断。

## 局限与风险

RoboArena 的实证覆盖单一 DROID 类配置及其策略池；不能直接推广为异构本体、动态任务或导航的同尺度排行。对子内复位也不是完全相同的物理状态；开放评测还要检查评测员、任务分布和偏好标注变化。此页为方法导航，不是独立评测实现，未重新运行原论文真机实验。

## 六篇原文的互补读法

先分清指标和层级，再用多协议交叉验证。以下各项分别链接独立的全文节点：

- [具身智能模型评测：从感知到执行](../entities/paper-embodied-eval-perception-execution.md)：用静态、仿真、真机分层，静态关键帧对照不等于闭环实证。
- [WorldArena](../entities/worldarena.md)：先校视频质量，再看它是否帮助数据、仿真评测或规划。
- [SIMPLER](../entities/paper-simplerenv-real2sim-eval.md)：以真机配对校准仿真策略排名。
- [机器人操作基准审计](../entities/paper-manipulation-benchmark-audit.md)：检查语言捷径、复测波动与数据来源。
- [SafeManip](../entities/paper-safemanip.md)：记录规则触发和持续暴露，而非只看终态成功。
- [RoboChallenge Zero](../entities/paper-robochallenge-zero.md)：报告版本、真机成功、部分进度与执行代价。

## 关联页面

- [The Cost of the Next Task](../entities/article-yunzhu-li-cost-of-next-task.md) — 固定交付门槛之后比较达标的总墙钟、人时和资源成本；未达阈值的路线同样记录。

- [Talk2Switch / SHINE](../entities/paper-talk2switch.md)：非复位任务修订、版本化状态及过程约束评测。

- [WEDex](../entities/paper-wedex.md) — 4305真实试验、重复成功率和配对消融统计。
- [Spatial Coding First Exam](../entities/paper-spatial-coding-first-exam.md)：120真实场景几何/语义/外观盲评与单独动作执行指标。

- [Embodied Studio](../entities/paper-embodied-studio.md) — 固定版本任务包与独立评分；仿真暂停期间不测真实动态延迟。

- [MOSAIC：后给指令的机器人操作评测](../entities/paper-mosaic-late-bound-manipulation.md)：检索错和执行错常被同一个成功率掩盖，这个协议让两者能被分别度量。


- [RoboRookie](../entities/roborookie.md)：未知目标数量下，将找回比例和自主停止后的完整成功率分开记录。
- [RoboDeploy-0](../entities/robodeploy-0.md)：五项工业工作流的同步仿真、异步仿真与双臂真机对照；按任务记录差异与节拍。

- [PhAIL](../entities/paper-phail.md)：用共享真机工位、任务及参考策略，对不同轮次的试验进行难度和场次校准。
- [MIRACLE](../entities/paper-miracle-imitation-benchmark.md)：将不含专家动作的同一组示范提供给不同机器人，检查从观察学到的技能是否能跨机体和初始状态工作。


- [Embodied Olympics](../entities/paper-embodied-olympics.md)：正式赛果与固定对手复赛分开，防止把对手退步算成自己的更新收益。

- [具身 AI 高效可信执行综述](../entities/paper-efficient-trustworthy-embodied-execution.md)：比较相同保障约束下的时延、资源和完整任务结果，不把单算子加速当作吞吐提升。

- [评测机器人世界模型能否保留操作失败](../entities/paper-worldtruth.md)
- [人形机器人全身控制的体育任务基准](../entities/olympicbench.md)

- [无问智科 InfiniSim](../entities/infinisim-wuwen-ai.md)：按需生成仿真压力场景，并区分任务成功、执行质量和人工干预。

- [Pi-RUA](../entities/pi-rua.md)：把模型、任务、工具协议和运行时版本分别固定，再做同协议对照，保留可复核轨迹。

- [EmbodiVerse](../entities/paper-embodiverse.md)：将跨本体适应、故障扰动与任务评测分开，公开 100 项基础任务，不把它当成完整研究基准。

- [RoboLiveMem](../entities/paper-robolivemem.md)：配对暂停、持续和可见对照，区分动作晚于变化、使用过时观测和跟丢不可见目标。

- [RoboEscape](../entities/paper-roboescape.md) 用程序判据和物理执行验证多房间逃脱任务；定位瓶颈时应区分整关逃脱、局部进度和不可逆失败。

- [RoboElo](../entities/paper-roboelo-embodied-ai-progress.md)：用共同策略在四个仿真榜单间联结逐任务尺度；与同场景盲测不同，它复用已有试验并验证留出基准的预测误差。

- [PAW-GEN-10 真机评测](../entities/paw-reality-check.md)：同布局复位对比策略，分开记录终态、首子任务和保护停机。
- [具身智能评测与基准总览](../overview/hub-embodied-eval-benchmark.md)
- [具身评测选择闭环](../queries/embodied-eval-benchmark-selection-loop.md)
- [AI Agent 评测](../concepts/ai-agent-evaluation.md)
- [RoboArena：真机配对评测实例](./roboarena.md)
- [DTU-Bench](../entities/paper-dtu-bench.md)：从同一物理中间状态对照旧/新指令，拆开中途切换、短期达标与终态。

## 近期评测样例

- [EmbodiGrade](../entities/paper-embodigrade.md)：在单变量成对布局上测泛化，把工作场景的零样本仿真和少样本真机分开，并检验开环误差能否预测闭环排名。

- [Embodied-SafeWorld](../entities/paper-embodied-safeworld.md)：对照安全与危险任务，区分生成结果与仿真后果。
- [RoboQuiz 1.0](../entities/paper-roboquiz-1.md) 与 [e2RUA](../entities/paper-e2rua.md)：同场景对照探针、预测与执行，实机单独统计。

## 参考来源

- [RoboArena 论文全文核对归档](../../sources/papers/roboarena_arxiv_2506_18123.md)

## 推荐继续阅读

- [RoboArena v2 正文、实验与附录](https://arxiv.org/html/2506.18123v2)

## 新增研究入口

- [机器人连续工作与自我改进评测](../entities/paper-robot-daily-exam.md)：让同一机器人智能体在一个持续变化的仿真工作场所连续工作十天，检验记忆、反馈学习和技能复用。
- [开放世界机器人仿真与智能体评分](../entities/paper-robotarena-infinity-360.md)：让实景照片成为可交互仿真任务，并用确定性物理状态评分刻画中间进展。

## 延伸实验：记忆、观测故障与自主改进

- [AMiND](../entities/paper-amind.md)：PDF 摘要、方法和实验片段
- [SLAP](../entities/paper-slap-semantic-latents.md)：正文第 3–5 节及附录片段
- [RoboTouch](../entities/paper-robotouch.md)：正文第 3–4 节、评测指标及作者仓库 README
- [ReSET](../entities/paper-reset-vla-failure-detection.md)：正文第 3–4 节及跨任务阈值校准片段
- [RoboRSIBench](../entities/paper-roborsibench.md)：正文第 3–5 节和任务协议片段

## 近期研究与实现

- [ARC-AGI-3D：抽象目标下的三维具身执行评测](../entities/paper-arc-agi-3d.md)：用同一个场景起点和验收谓词对照具体指令与抽象指令，再将高层动作和原生控制单独评估。
- [COOK-E：长时程厨房中的人机协作评测](../entities/paper-cook-e.md)：在厨房里同时检验机器人有没有完成任务，以及它有没有让人更忙、等得更久。

- [EgoProbe](../entities/paper-egoprobe.md)：固定提问时刻、对比真实相关事件干扰，分离长程保留与精确事件细节回忆；严格流式和离线前缀分别报告。
- [XVINavBench](../entities/xvinavbench.md)：固定人形底层运控与RGB观测的真实扫描仿真导航，分离高层策略、区域到达、有效STOP与部分进度评分。
- [WAM Beats VLA](../entities/paper-wam-vs-vla-controlled.md)：匹配专家设计和数据下消融视频监督，比较推理是否显式生成未来、视觉扰动与延迟。
