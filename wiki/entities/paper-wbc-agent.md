---
type: entity
project_id: wbc-agent
arxiv: "2612.32725"
project: https://wbc-agent.github.io/
tags: [paper, humanoid, agentic-robotics, whole-body-control, skill-library, sim2real, unitree-g1, usc]
status: complete
updated: 2026-12-24
summary: "WBC-Agent 让智能体编写并回归验证可执行技能，通过固定 ScaleBFM 的身体目标掩码控制快环；1,372 agent-hours 累积 188 项技能，60 个 WBC-Bench 任务仿真 161/240，G1 真机六类演示；实现尚未发布。"
related:
  - ./paper-scaling-bfm-humanoid.md
  - ./paper-wb-rsi.md
  - ./atlas-agentic-harness.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../tasks/loco-manipulation.md
  - ../concepts/whole-body-control.md
  - ../concepts/recursive-self-improvement.md
sources:
  - ../../sources/papers/wbc-agent-arxiv-2612-32725.md
  - ../../sources/sites/wbc-agent.md
  - ../../sources/repos/wbc-agent.md
original:
  - ../../sources/papers/wbc-agent-arxiv-2612-32725.md
---

# WBC-Agent：自我改进智能体与人形全身控制 | Scaling Self-Improving Agents for Humanoid Whole-Body Control

## 一句话定义

让慢速编码智能体探索、设计并验证可复用的全身技能程序，程序每个控制步指定少量身体部位目标，冻结的 ScaleBFM 完成实时全身协调；通过仿真反馈迭代感知接口后，将技能迁移到 Unitree G1。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| WBC | Whole-Body Control | 根据选定身体部位目标协调整个身体 |
| BFM | Behavior Foundation Model | 冻结的预训练行为控制策略 |
| ACT | Action Chunking with Transformers | 将技能程序产生的示范蒸馏为视觉运动策略 |
| FK | Forward Kinematics | 由关节测量计算手等部位位姿 |
| LLM | Large Language Model | 生成、改写和调用程序，不逐控制步执行关节控制 |

## 核心信息

| 项目 | 内容 |
|---|---|
| 作者 | Siheng Zhao、Toan Nguyen（共同一作）、Ting-Hsuan Chen、Louison Lu、Daniel Seita、Yue Wang（共同指导） |
| 机构 | 南加州大学（University of Southern California） |
| 原文 | [arXiv:2612.32725v1](https://arxiv.org/abs/2612.32725v1)，2026-12-20 |
| 项目 | [WBC-Agent](https://wbc-agent.github.io/) · [官方展示仓](https://github.com/sihengz02/WBC-Agent)（实际代码待发布） |
| 本体/仿真 | Unitree G1；MuJoCo 物理仿真与 Isaac Sim 渲染，共用场景几何 |
| 基础策略 | 冻结 ScaleBFM，身体 link mask + 根相对目标位姿 + 本体/动作历史 |
| LLM | Claude Opus 5.5（探索/开发）；GPT-6.1 Sol（接地/执行） |

## 为什么重要

直接让 LLM 指定整身动作会承担高速平衡和高维运动规划的双重负担；给它可调用的程序和选定身体部位的目标接口，才能把局部任务知识与通用运动协调明确分工。冻结基座上改的是程序与技能库，而不是每轮重新训练控制器；可用回归门阻止跨技能的破坏性更新。这里的程序积累不等同于智能体改进机制本身的强递归。

## 流程总览

```mermaid
flowchart TD
  lib["技能库：接口、程序、性能、已知失败"] --> explore["Exploration Agent：提出目标、场景、判据"]
  explore --> dev["Skill Development Agent：编写与修订"]
  dev --> prog["技能程序：身体 link mask + 位姿目标"]
  prog --> bfm["冻结 ScaleBFM：本体和动作历史"]
  bfm --> sim["MuJoCo 物理仿真"]
  sim --> fb["判据、状态日志、关键帧"]
  fb --> dev
  prog --> gate["独立复跑 + 依赖回归门"]
  gate --> lib
  lib --> gr["Grounding Agent： sensor 观测替代特权状态"]
  gr --> exe["Execution Agent：语言任务调用技能"]
  exe --> run["已接地程序 + 可选外部策略"]
  run --> fix["冻结低层控制器与机器人闭环"]
  lib --> demos["特权程序仿真示范"]
  demos --> act["每技能一个 ACT 学生"]
```

图依据原文式 (1)–(3)、图 2 与 III-C；部署支路和蒸馏支路为不同方法，非必须串联。

## 核心机制

### 1. 快慢分工与目标接口

论文式 (1)：$(\mathcal B_t,\mathcal G_t)=p(o_{\le t},g;\mathcal L),\quad a_t=\pi_\mathrm{BFM}(h_t,\mathcal B_t,\mathcal G_t)$。p 是可执行程序；观测历史、语言/任务目标和技能库输入后，在当前时刻指定所需的 link 及预览窗口位姿；后者根相对编码，前者以 link-wise mask 表达。冻结策略结合机器人反馈和动作历史，输出关节目标。未被指定的其他身体部位由已有全身能力协调。

例如地面拾瓶：程序可指定手腕靠近瓶、随后 pelvis 上升，执行器仍需处理足部与平衡。这里高层小量位姿目标和低层全身关节目标不是一个张量。论文没有列 WBC-Agent 的具体控制周期、输入索引维度或电机 PD 频率；官网地面拾瓶高度曲线样例标为 50 Hz 采样，不能外推真机控制频率，也不能从 ScaleBFM 另篇论文直接移植。

### 2. 自我改进的程序对象与验收门

- Exploration Agent 从技能库和失败条件生成任务三元组 $(g_n,\mathcal E_n,C_n)$：目标、仿真环境和二值验收函数；也可寻找外部任务线索。
- Skill Development Agent 生成候选，再由通过情况、子判据、每步状态/跟踪日志及关键帧归因，更新身体目标、阶段转移或已有技能调用。
- 独立验证后入库；改动共享代码时，按依赖分析重跑受影响回归；通过数不可下降。
- 噪声、延迟、动力学变化和扰动测试提供诊断线索；原文并不要求所有压力测试通过才允许入库。必须区分已获技能和已测鲁棒域。

### 3. 两条感知部署路径

| 路径 | 输入 / 输出 | 设计边界 |
|---|---|---|
| Agentic Grounding | 特权程序 + 传感器接口 → 接地程序 | 反复仿真评估，允许变更查询、目标和阶段逻辑；共享感知接口也可让部分程序原样运行 |
| Program-to-Policy Distillation | 特权程序 rollouts → RGB/本体/关节动作示范 → 每技能 ACT 学生 | ResNet-18 ImageNet 预训练编码器、1 秒动作块、temporal ensembling；每技能 1,000 条仿真示范 |
| Execution Agent | 语言请求与当前观测 → 参数化技能调用或终止 | 可组合库程序和外部 VLA/WAM，不要求 LLM 逐步给关节目标 |

抽屉接地示例：视觉+双目估计把手位姿和开度，FK 计算手位姿，仿真数据训练的特定模型估接触；同一 Fast-FoundationStereo 在仿真和真机都处理双目图，减少原生 vs 渲染深度的差别。程序蒸馏的学生直接输出关节动作，不是本文已验证的通用 VLA 后训练。

## 实验与评测

WBC-Bench 共 100 个任务、36 个长时程，平均约五种场景变体；探索不显式获得其任务配置和判据。**实际评测覆盖 60 个任务×4 种子**（论文 Table I）；1,372 agent-hours 是累计智能体使用量，不是 GPU-hours。

## 与直接 LLM 控制和其他 WBC 接口对比

| 方法/任务 | 仿真成功 | 平均 LLM 时间/回合 |
|---|---|---|
| WBC-Agent 总体 | 161/240（67.1%） | 13.0 s（平均 $0.033、3.4 规划步） |
| 移动导航 | 46/48（96%） | 9.1 s |
| 全身操作 | 45/80（56%） | 13.8 s |
| 桌面操作 | 24/40（60%） | 17.4 s |
| 关节物体 | 25/32（78%） | 6.5 s |
| 跨类组合 | 21/40（52%） | 17.1 s |
| 直接 Opus max，不暂停仿真 | 8/240（3.3%） | 61.1 s |
| 直接 Opus max，暂停仿真 | 21/240（8.8%） | 1,200 s |

从 175 到 1,372 agent-hours，基准任务从 15% 到 67%，库累积 168 单独技能和 20 长程组合（188 总计）。官网图表脚本五次评测分别成功 36/72/95/116/161（各 240），末段 LLM 时间 13.2 s 与 Table I 的 13.0 s 分别记录。对照是在相同 ScaleBFM 之上直接用 LLM 指定模式和身体目标，不是与所有现有 VLA/WAM 方法的比较。

Table II（仿真每技能每条件 64 回合）：

| 技能 | 特权 | 接地 | ACT 蒸馏 |
|---|---|---|---|
| 拾箱 | 64/64 | 64/64 | 64/64 |
| 开抽屉 | 64/64 | 61/64 | 64/64 |
| 放瓶 | 63/64 | 53/64 | 49/64 |
| 按按钮 | 64/64 | 46/64 | 21/64 |
| 平均 | 99.6% | 87.5% | 77.3% |

五技能 corner case 对照：ScaleBFM 100%/$9.1 每技能开发成本，SONIC dense 78%/$19.2、三点接口 28%/$22.4。六轮开发中无回归门累计 12 个损坏技能、有门零记录；均为特定小范围对照。主动降低视角看台阶、通过手高误差估负载、动态模式切换和相机外参自标定分别在案例中报告 50→100%、38→94%、80→99%、13→94%，不能外推为通用真机成功率。

真机 G1 展示四类单技能（地面拾瓶、推椅、开抽屉、按按钮）和两长程任务（钻过低杆后取箱交人、脚踏开桶放瓶）。红外双目在前方 1–2 m 空旷地面，双目模型的平面残差 95 分位 10–15 mm（原生深度 31 mm）；地面像素覆盖 38% 对 23–26%。是限定场景的深度检查；真机六项没有统一回合数和成功率。

## 结论

本工作的价值是把 WBC 上层自我改进的对象落实为可测试的技能代码，而非以“约 200 技能”证明机器人已经通用。

- 接口选型优先考虑部分身体的目标掩码，明确程序与冻结控制策略之间的边界。
- 把独立通过率、改变后的回归及压力诊断分开记录，技能入库并不是部署安全保证。
- 预算应区分离线 agent-hours、在线 LLM 时间、程序控制周期及驱动周期。
- 在部署时，先替换特权输入、核对坐标和遮挡，再决定保留可检查程序还是蒸馏；不能把二者成功率直接作为真机依据。
- 对真机需独立制定分步成功、超时、接触与安全接管验收；等待官方程序、权重和场景后才可精确复现作者协议。

## 源码运行时序图

**不适用。** 截至 2026-12-24，[官方仓库](https://github.com/sihengz02/WBC-Agent) 的固定提交仅 README 与 teaser 图，四个 Agent、技能库、WBC-Bench、真机代码均在未完成 Release Plan 中。没有可运行入口，不把论文架构图冒充源码调用链。见[源码归档](../../sources/repos/wbc-agent.md)。

## 工程实践与局限

- 可先基于已公开的 ScaleBFM 定义最小仿真技能接口，分别保存目标、环境、成功判据和回归种子。此为工程建议，非 WBC-Agent 代码复跑。
- 论文的基准保留规则是不明确给探索代理规范/判据，不等于已证明任务族完全互斥。较大或重物体、超可达目标及不可靠接触仍是失败来源。
- 全流程预算、各模型服务配置和实际机器人目标链路仍不完整；实现、基准、逐技能判据、蒸馏数据和权重待发布，未执行仿真或真机复现。

## 关联页面

- [ScaleBFM](./paper-scaling-bfm-humanoid.md)：WBC-Agent 实际采用的冻结全身控制基础。
- [WB-RSI](./paper-wb-rsi.md)：跨部署保存技能经验的另一条路径。
- [ATLAS](./atlas-agentic-harness.md)：以人类示范而非开放探索构造任务。
- [Robot Agent Harness](../methods/robot-agent-harness.md)：技能执行契约、日志和回归。
- [Embodied Agent Benchmarking](../methods/embodied-agent-benchmarking.md)：对齐任务集合和比较条件。
- [Loco-Manipulation](../tasks/loco-manipulation.md)：全身移动与接触任务。
- [全身控制](../concepts/whole-body-control.md)：身体目标到关节目标的协调问题。
- [递归自我改进](../concepts/recursive-self-improvement.md)：区别改外部技能库和改进机制自身。
- [智能体机器人纵深](../../roadmap/depth-agentic-robotics.md)、[RSI 纵深](../../roadmap/depth-rsi.md)、[BFM 纵深](../../roadmap/depth-bfm.md)。

## 推荐继续阅读

- [WBC-Agent 原文](https://arxiv.org/abs/2612.32725)
- [ScaleBFM](https://arxiv.org/abs/2607.15163)
- [项目页](https://wbc-agent.github.io/)

## 参考来源

- [WBC-Agent v1 原文归档](../../sources/papers/wbc-agent-arxiv-2612-32725.md)
- [项目主页核查](../../sources/sites/wbc-agent.md)
- [固定官方仓库核查](../../sources/repos/wbc-agent.md)
