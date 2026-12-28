---
type: entity
project_id: rua-forget
tags: [paper, robot-use-agent, memory, manipulation, failure-recovery, vision-language-model]
status: complete
updated: 2026-12-28
arxiv: "2612.41181"
summary: "用共享物理前缀上的 2×2 反事实审计区分掉落后过时对话与有效抓取记忆，以冻结视觉探针相对锚点监测、运动内中断和选择性清除对话恢复执行。"
original: ../../sources/papers/rua-forget-arxiv-2612-41181.md
sources:
  - ../../sources/papers/rua-forget-arxiv-2612-41181.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
  - ./paper-fast-rua.md
  - ./paper-captain.md
  - ./paper-interventional-memory-evaluation-vla.md
  - ./paper-remm-revisable-embodied-memory.md
---

# When Should Robot-Use Agents Forget?｜机器人智能体何时应该遗忘

[论文原文](https://arxiv.org/abs/2612.41181v1)，Yi Zhang、Linseng Zhang、Xiqiao Xiong、Xiang Fan、Hongwei Du（哈工大深圳、中科大，2026-12-24）。本文是对话记忆的因果审计与外挂恢复控制器，不是新的端到端机器人动作模型。

## 一句话定义

当物体已经掉落、历史却仍记为抓住时，让独立视觉探针监测当前画面相对确认抓取锚点的变化，及时中断动作并清除过时对话；正常抓取仍保持历史。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RUA | Robot-Use Agent | 基于多轮视觉、语言与工具执行的机器人智能体 |
| AP | Anchor Preemption | 基于抓取参考画面的运动抢占与选择性对话遗忘 |
| GRPO | Group Relative Policy Optimization | 文中专门 4B-RL 策略的在线后训练方法 |
| TPR / FPR | True Positive Rate / False Positive Rate | 离线检测抓取掉落的召回率 / 完整抓取误报率 |
| ITT | Intention-to-Treat | 所有候选依原分配计分，包括不合格、未注入掉落的实际结果 |

## 为什么重要

对话中的「已抓住」不仅是事实记录，也在引导下一步动作。历史正确时它省去重观测和重规划；物理状态变化后，过期历史会让机器人继续搬运空夹爪，甚至把空夹爪送到旧目标。多保存或全部清除上下文都可能损失成功率，必须区分**已完成的任务进度**与**需要重新校验的物理信念**。仿真实验显示，模型规模增加也不自动消除该问题。

## 核心机制

### 1. 四格反事实审计

从成功抓取的共同前缀形成「真实掉落/保持抓取 × 保留/清除历史」四个分支。每个物理分支内保留相同的仿真快照、双视角新图、遥测、持久 Python 状态、剩余步数与解码计划；只有历史对话不同。使用任务级聚类的配对统计，而非把所有转移当独立试验。

令终局成功为 0/1，条件清除收益 $\Delta_d=100 E[Y_{drop,clear}-Y_{drop,retain}]$、$\Delta_i=100 E[Y_{intact,clear}-Y_{intact,retain}]$。掉落比例 p 下的聚合效应是 $p\Delta_d+(1-p)\Delta_i$；交互效应 $\tau=\Delta_d-\Delta_i$。移动物理掉落实验两种收益方向相反（+44.3pp / −42.0pp），等权聚合约 +1.15pp，95% CI 跨零。不能因聚合近零就认定记忆不重要，也不能从正交互单独推出两个条件效应异号。

### 2. 独立视觉探针与选择性遗忘

抓取确认时缓存双视角锚点 $x_a$ 与 frozen vision 的空夹爪 logit $z(x_a)$。运动中计算当前 $z(x_t)$；仅当差值 $z(x_t)-z(x_a)>\theta$ 且当前 $z(x_t)>\tau_f$ 才触发。以锚点为基线降低不同物体和视角的分数偏移；floor 排除极低锚点产生的虚假大差值。

专门 4B-RL 策略以冻结视觉塔的 Fast-RUA 4B-SFT 初始化，并用 GRPO 在动态重定位场景训练；在线视觉探针是另行拟合的 L2 logistic regression（23,040 维特征），运行时两者均冻结。`θ=7.0489`、`τ_f=-9.6244`；默认 AP 另有公共遥测辅助路径，Pure-Visual AP 去掉这些路径，只以视觉公式授权清除。这里的零样本迁移指复用已经拟合的探针和阈值，非无需任何训练。

## 流程总览

```mermaid
flowchart TD
  A["确认抓住并缓存双视角锚点"] --> B["交给策略执行运动"]
  B --> C["每12个控制步检查冻结视觉"]
  C --> D{"相对分数与当前分数均过阈值?"}
  D -- "否" --> B
  D -- "是" --> E["中断运动, 刷新双视角"]
  E --> F["清除旧对话, 保留系统任务提示和活Python状态"]
  F --> G["重新观察, 抓取与放置"]
  G --> H["终局评测"]
```

## 工程实践

- 论文 Alg.2 的 Action Ledger 基于前一轮确认抓取和公开遥测维护承诺与锚点；用 AST 检查非 dry-run 的释放调用，运动途中轮询，清除后丢弃尚未执行的当前 Python 单元后续语句。保留任务提示、系统提示、持久 Python 工作区和剩余控制步，不是删除所有数据或回滚真实动作。
- 12 控制步轮询，最多12次检查（turn-boundary 最多4次），每回合最多清除1次。H20 warm 探针单次21.5ms（DIRECT-HOLD 140.7ms），没有生成 token；不是相机到执行器往返时延，也不是电机伺服频率。
- 建议复现顺序：先锁定同一前缀及随机种子做 2×2 对照；再评估冻结探针的相对锚点误报召回曲线；最后分别比较仅监测、仅停运动、不清对话、回合边界清除和运动内清除，并记录恢复耗时、未触发失败、误清除损害及释放后退出条件。
- 真机实现需设置可验证的停止边界，确认在途命令确已撤销、抓持状态与新观测同步，且安全约束和不可逆操作日志不得随对话被丢弃。本论文未完成此验证。

| 实现可获得性 | 核验结论 |
|---|---|
| 论文指定代码 | [审计工具 yikise/RUA-Forget](https://github.com/yikise/RUA-Forget)，2026-12-28 GitHub 页面、API 与 raw README 均返回404；论文称可在 CPU 上复算统计，但目前不能确认其实际发布内容。 |
| 源码运行时序图 | **不适用**：没有可获取的官方实现或入口；上图仅来自论文 Fig.3/Alg.2。 |
| 权重、训练探针样本和完整轨迹 | 未取得可核验发布资产。 |

## 实验与评测

全部为作者报告，LIBERO 四个子集、robosuite/MuJoCo 仿真。专门 4B-RL 测试 states40–42（S43/S44），共240候选中选140个合格前缀；另用盲测 states43–45，非同一训练/调参样本。

| 条件 | 保留/仅监测 | 清除/AP | 结果边界 |
|---|---:|---:|---|
| 标准 4B-RL 掉落（2×2，140） | 8/140 5.7% | 87/140 62.1% | +56.4pp |
| 标准 4B-RL 完整（同140） | 120/140 85.7% | 62/140 44.3% | −41.4pp |
| 移动物理离线掉落（131） | 24/131 18.3% | 82/131 62.6% | +44.3pp |
| 移动物理离线完整（131） | 113/131 86.3% | 58/131 44.3% | −42.0pp |
| 默认 AP Scheduled（140） | 17/140 12.1% | 90/140 64.3% | halt-only 21/140；不是掉落实际成功注入子集 |
| 默认 AP 共同 Applied（131） | 12/131 9.2% | 85/131 64.9% | 仅实际注入掉落、各匹配控制器共同子集 |
| 默认 AP pooled controls（300） | 239/300 79.7% | 238/300 79.3% | 24次控制清除，其中3次由成功转失败、2次挽救 |
| Pure-Visual AP pooled controls（最初300） | 239/300 79.7% | 238/300 79.3% | 11次清除，相对 Pure-Visual strict single-frame 34次约少2/3 |

机制诊断：

- 同样的双视角帧，4B-RL 二分类掉落召回在无历史时95.7%，原历史时0%；原历史下仍有90%成对排序正确，说明视觉证据可用、判断边界却被历史偏移。相对锚点在移动掉落离线样本得到90.8% TPR、0/131 intact FP。
- 4B-RL 强制立即、15、30、45步后清除的恢复率为62.1%、60.0%、39.3%、23.6%；补回30步之后恢复60.7%，说明空载动作耗尽预算是主要代价之一。
- 默认 AP 在共同 Applied 131 个掉落均检测到，127/131 在15步内；平均检测延迟11.5控制步，turn-boundary 37.6。虽均检测到，46次仍失败，35/46 重新建立 holding=True 但未在预算内完成。
- 随机轮询相位物理掉落下 Applied 117：26.5%→60.7%；独立盲测 Scheduled142：10.6%→58.5%，所有240候选 ITT drop 37.1%→63.8%。
## 与其他恢复设置对比

停运动和清除过时历史分别作用于执行和上下文。读干预结果时要对齐掉落是否实际发生、剩余控制预算，以及完好对照中误清除带来的代价。

- 冻结 Pure-Visual AP 跨模型：27B-RL 14/64→48/64（21.9%→75.0%），完整60/64不变；CaPtain-4B 60/89→72/89（67.4%→80.9%），完整77/89→78/89，5次完整清除未观察到有害结果。该 CAPTAIN-4B 在线迁移使用 states0–3（在其训练池内），与官方 held-out states11–16 的离线2×2分开。

## 结论

**过期历史应当依据当前物理证据选择性失效，不能把「不断清上下文」当成可靠的通用恢复策略。**

- 先做相同前缀的分条件反事实审计，再汇报总体指标和扰动混合权重。
- 简单让策略「再看一眼」或给 EMPTY 提示不等于消除过期计划，需分别验证观察、动作、结果。
- 独立于对话的视觉锚点可减少反复监测的误清除；离线0误报不保证在线零损失。
- 停运动与清历史是不同干预；仿真中 halt-only 的恢复弱，执行中及时清除保住剩余预算。
- 不要把重新闭合夹爪等同恢复任务；多子目标进度与可修改的物理信念分开存储。
- 真实控制需要单独测得可撤销的运动边界、传感与执行延迟，并保留安全与不可逆记录；本文仅仿真，无真机验收。

## 局限与风险

专门 probe 的标定依赖抓取标注、hard negatives 及当前相机视角；每回合一次清除和检查上限可能限制连续掉落。前瞻候选存在明确筛选（140/240），不能把合格前缀的恢复率当所有原始任务的成功率。不同家族恢复依赖动作惯性，CaPtain 完整清除代价较小；整体没有保证每一任务都提升。未验证动态复杂真机、重复失效、快速传感噪声及执行中停止安全；公开链接当前404，无独立复现。

## 关联页面

- [Agentic Manipulation Policies](../methods/agentic-manipulation-policies.md)、[Robot Agent Harness](../methods/robot-agent-harness.md)：对话与工具状态由执行框架管理。
- [Agent 规划与反馈](../methods/agent-planning-feedback.md)、[Manipulation](../tasks/manipulation.md)：从计划、观测到失效后恢复。
- [Fast-RUA](paper-fast-rua.md)、[CaPtain](paper-captain.md)：比较的原始策略及执行框架。
- [Interventional Memory Evaluation](paper-interventional-memory-evaluation-vla.md)、[REMM](paper-remm-revisable-embodied-memory.md)：分条件记忆干预与可修订任务状态。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md)：Stage 3 核验、记忆与安全恢复。

## 参考来源

- [原文全篇核读与证据索引](../../sources/papers/rua-forget-arxiv-2612-41181.md)

## 推荐继续阅读

- [arXiv 原文](https://arxiv.org/abs/2612.41181v1)
- [Fast-RUA 原文](https://arxiv.org/abs/2612.06021)
- [REMM 原文](https://arxiv.org/abs/2610.12710)
