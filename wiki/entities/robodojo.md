---
type: entity
tags:
- benchmark
- manipulation
- vla
- sim2real
- evaluation
- leaderboard
- open-source
- ai-mmlab-club
- isaac-lab
- paper
- awesome-world-action-models-rcl
- rcl-wam-catalog
status: complete
updated: 2026-12-12
related:
- ./physical-rsi.md
- ./paper-gpt-6-astra-embodied-policy.md
- ./robolab.md
- ./xpolicylab.md
- ../methods/vla.md
- ../tasks/manipulation.md
- ../queries/embodied-eval-benchmark-selection-loop.md
- ./paper-robochallenge-zero.md
- ../overview/hub-embodied-eval-benchmark.md
- ../overview/frontier-models-3d-cad-robotics-survey.md
- ../concepts/simulation-evaluation-infrastructure.md
- ../concepts/sim-vs-real-eval-gap.md
- ./robo-bench.md
- ./vla-sota-leaderboard.md
- ./paper-prm-as-a-judge.md
- ./xiaomi-robotics-1.md
- ./paper-robodawn.md
- ./paper-hexashell.md
- ./paper-coap-embodied-turing-machines.md
- ./simate.md
- ./isaac-gym-isaac-lab.md
- paper-rcl-wam-robot-learning-control-survey.md
- ../overview/rcl-awesome-wam-technology-map.md
- ../methods/generative-world-models.md
- ../tasks/locomotion.md
original:
- ../../sources/papers/robodojo_arxiv_2607_04434_reading_rdx7.md
- ../../sources/repos/robodojo.md
sources:
- ../../sources/papers/robodojo_arxiv_2607_04434.md
- ../../sources/papers/coap_embodied_turing_machines_arxiv_2610_12369.md
- ../../sources/sites/robodojo-benchmark.md
- ../../sources/repos/robodojo.md
- ../../sources/repos/xpolicylab.md
- ../../sources/papers/hexashell_arxiv_2610_23479.md
- ../../sources/repos/hexashell.md
- ../../sources/blogs/robodojo_open_longterm_eval_2026-07.md
- ../../sources/sites/mmlab-physical-rsi.md
- ../../sources/papers/dou_frontier_3d_modeling_robotics_mit_csail_2026.md
- ../../sources/papers/rcl_awesome_wam_2607_04434_robodojo-a-unified-sim-and-real-benchmar.md
- ../../sources/papers/rcl_awesome_wam_catalog.md
- ../../sources/repos/awesome-world-action-models-rcl.md
summary: RoboDojo（arXiv:2607.04434）：通用操纵统一 sim-and-real 评测——42 仿真五维任务 + 18 真机任务（Piper X/Piper/ARX X5）；Isaac 异构并行 + RealEval 云真机；XPolicyLab 一次集成；2026-07 开放长期公益榜，verified 上榜须开源训推与权重并公布评测视频。
project_id: robodojo
arxiv: '2607.04434'
code: https://github.com/RoboDojo-Benchmark/RoboDojo
venue: '2026'
---

# RoboDojo（统一仿真–真机通用操纵评测）

**RoboDojo**（*A Unified Sim-and-Real Benchmark for Comprehensive Evaluation of Generalist Robot Manipulation Policies*，arXiv:[2607.04434](https://arxiv.org/abs/2607.04434)，[官网](https://robodojo-benchmark.com/)，[代码](https://github.com/RoboDojo-Benchmark/RoboDojo)，[榜单](https://robodojo-benchmark.com/leaderboard)）面向 **通用机器人操纵策略（含 VLA）**，把 **可扩展仿真评测** 与 **可复现真机评测** 放在同一协议与接口下：仿真侧 **42** 任务覆盖五类能力维，真机侧 **18** 任务覆盖 **Piper X / Piper / ARX X5**；策略侧由 [XPolicyLab](./xpolicylab.md) 统一适配。2026-07 起正式开放 **长期公益线上评测与 verified 上榜**（[Eval](https://robodojo-benchmark.com/eval)）。

## 一句话定义

用 **Isaac Sim 异构并行仿真（五维 42 任务）+ RoboDojo-RealEval 标准化真机（18 任务）+ XPolicyLab 统一策略接口**，对通用操纵策略做可复现、可社区监督的 sim-and-real 综合评测与公益榜单。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| VLA | Vision-Language-Action | 视觉–语言–动作通用策略；本榜主要评测对象之一 |
| RealEval | RoboDojo Real-World Evaluation | 远程云真机评测系统（标准硬件、复位、协议、部署接口） |
| DR | Domain Randomization | 仿真任务文档中的域随机化设定 |
| EE | End-Effector | 末端执行器；策略动作常见表示空间 |
| WSA | WebSocket Adapter | XPolicyLab 默认 `protocol: ws` 策略服务协议 |
| MIT | Massachusetts Institute of Technology License | 官方评测仓根 `LICENSE` 文本（README 另有 Non-Commercial 文案，引用时以 LICENSE 为准） |

| WAM | World Action Model | 世界预测与动作生成耦合 |
| IDM | Inverse Dynamics Model | 先预测未来再反推动作 |
| WM | World Model | 环境前向预测模型 |

## 为什么重要

- **策略案例而非基准本体：** [COAP](./paper-coap-embodied-turing-machines.md) 在 RoboDojo 42 个双臂仿真任务上报告 70.24% 成功率，并称测试运行时无需模型调用；这是论文作者报告的仿真策略结果，不是 RoboDojo 官方 verified 榜单成绩，也不表示 COAP 策略代码已公开。

- **补「只 sim 或只 real」的评测断层：** 仿真吞吐高但缺物理部署压力；真机代表性强但贵且难复现。RoboDojo 强制同一策略栈跨两侧报告，对齐 [sim↔real 评测 gap](../concepts/sim-vs-real-eval-gap.md) 校准需求。
- **能力维而非换皮任务：** 五维（泛化 / 记忆 / 精度 / 长程 / 开放词汇）刻意拉开难度，暴露简单基准掩盖的失败模式。
- **工程一次集成：** [XPolicyLab](./xpolicylab.md) 把 40+ 前沿模型接到统一观测–动作契约，本地 debug → 仿真 → 真机云评测路径清晰。
- **公益治理 + 开源上榜门槛：** AI MMLab Club 与学术机构公益运行；**分数公开前**须开源训推与权重并公布视频——比「只贴数字」的社区摘录榜（如 [VLA SOTA Leaderboard](./vla-sota-leaderboard.md)）更强复现约束。
- **榜单动态（项目页叙事，2026-09-28）：** [Physical RSI 1.0](./physical-rsi.md) 在 MMLab 项目页宣称 **RoboDojo-Sim Official Overall #1**（Score **36**、SR **31%**）；**以官网 verified 条目与开源 artifact 为准**，页内分数在代码未发布前仅供选型参考。

## 核心原理

### 任务与能力维

| 侧 | 规模 | 测什么 |
|----|------|--------|
| **仿真** | **42** 任务 | **Generalization / Memory / Precision / Long-Horizon / Open**（开放词汇指令） |
| **真机** | **18** 任务 | 物理部署条件下的操纵；本体 **ARX X5、Piper、Piper X** |
| **并行** | 异构并行 | 不同任务 / 场景 / 进程在 Isaac Sim 上并发，加速反馈 |
| **资产** | 配置驱动 | 刚体、铰接、可变形物体同场景配置 |

仿真任务细目与真机任务表见官方文档：[Simulation Tasks](https://robodojo-benchmark.com/doc/sim-tasks/)、[Real Tasks](https://robodojo-benchmark.com/doc/real-tasks/)。

### 分工：RoboDojo vs XPolicyLab

| 组件 | 负责 |
|------|------|
| **RoboDojo** | 仿真客户端、任务与资产、环境配置、Docker runtime、结果产物；本 release **eval-only** |
| **XPolicyLab** | 模型依赖、checkpoint、policy server、适配器、观测/动作契约；官方上榜产物发布口 |
| **RoboDojo-RealEval** | 远程云真机：标准化硬件、场景复位、评测协议、部署接口 |

### 长期公益评测与 verified 上榜规则（2026-07 开放）

运营声明：榜单由 **AI MMLab Club（非营利）** 维护，全球学术伙伴共治，**无商业资助/赞助**。

| 阶段 | 要求 |
|------|------|
| **Private 迭代** | 可通过远程 policy server 接官方评测客户端；**不必**先开源代码/权重 |
| **Verified 公布** | ① 走官方线上评测系统；② 仿真 **三 seed** mean±std，真机覆盖三本体；③ **hidden-layout** 一致性校验（公开布局为主榜，隐藏布局防刷榜）；④ 分数公开前经 **XPolicyLab** 释放训推与部署代码、evaluated checkpoint、配置、加载推理与统一接口评测说明；⑤ **公布评测视频** |
| **非 verified** | 缺完整评测产物的结果单独标注，不算官方 verified 条目 |

入口：[Eval](https://robodojo-benchmark.com/eval) · [Protocol](https://robodojo-benchmark.com/leaderboard/protocol) · [Leaderboard](https://robodojo-benchmark.com/leaderboard)。

### 与相关基准定位

- [RoboDojo-Mirror](paper-robodojo-mirror.md) 是镜面反事实评测扩展，采用固定策略与相同目标，不应与原套件 verified 榜单合并读数。

| 基准 | 主要对象 | 与 RoboDojo |
|------|----------|-------------|
| **RoboDojo** | 通用操纵 **策略闭环成功率**（sim+real） | 本页 |
| [RoboBench](./robo-bench.md) | MLLM 作 **embodied brain** 的 QA 认知 | 上层认知代理；不替代策略成功率 |
| [VLA SOTA Leaderboard](./vla-sota-leaderboard.md) | 论文摘录多基准分数 | **不重跑**；RoboDojo 为官方重跑 + 开源门槛 |
| RoboCasa / RoboTwin 等 | 仿真操纵套件 | 可互补；RoboDojo 强调五维难度与真机 RealEval |

## 流程总览（适配 → 评测 → 上榜）

```mermaid
flowchart TB
  subgraph policy [策略侧 XPolicyLab]
    A[policy/NAME adapter]
    S[policy server ws]
    A --> S
  end

  subgraph eval [评测侧 RoboDojo]
    C[eval client / Isaac Sim]
    R[RoboDojo-RealEval 云真机]
    H[hidden-layout 校验]
    C --> H
    R --> H
  end

  subgraph pub [Verified 公布]
    X[XPolicyLab 开源训推+权重]
    V[评测视频]
    L[Leaderboard]
  end

  S <--obs/action--> C
  S <--obs/action--> R
  H -->|通过官方管线| X
  X --> V --> L
```

## 工程实践

| 维度 | 要点 |
|------|------|
| **栈** | Python 3.11 · Isaac Sim **5.1** · Isaac Lab **2.3**（README 徽章） |
| **本地评测** | 文档 Quick Evaluation；XPolicyLab `EVAL_ENV_TYPE=debug` 可先无仿真验契约 |
| **数据** | XPolicyLab 脚本可拉 RoboDojo HDF5 / LeRobot / `RoboDojo_real` 等导出 |
| **种子与布局** | 公开布局可本地复现；官方榜另做隐藏布局一致性检查 |
| **上榜路径** | 云评测通过 → XPolicyLab PR 附 checkpoint 下载脚本 → 公布视频 → verified 榜 |

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as 提交方 / CLI (scripts/robodojo.sh)
  participant Eval as run_policy_eval.sh
  participant XP as XPolicyLab Policy Server (ws)
  participant RD as TaskEnv / RobotManager / CameraManager
  participant Sim as Isaac Sim / RealEval

  User->>Eval: bash scripts/robodojo.sh eval / benchmark
  Eval->>XP: 启动策略服务端（conda env + deploy.yml）
  Eval->>RD: 启动仿真客户端（加载 task/RoboDojo/*.yaml 与 env_cfg）
  RD->>Sim: 初始化 InteractiveSceneCfg、SceneManager 与 seed
  loop episode
    Sim->>RD: CameraManager / 物理观测状态
    RD->>XP: WebSocket 发送 obs（update_obs）
    XP-->>RD: 返回 action chunk（get_action）
    RD->>Sim: ControlSeq 步进执行并监测 contact/placement
  end
  RD-->>User: 输出 _result.json（summarize / VLM rubric 汇总）
```

> 源码依据：[`RoboDojo-Benchmark/RoboDojo@a2bf7a7e`](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e) 根目录 `scripts/robodojo.sh`、`scripts/internal/run_policy_eval.sh` 与 `env/environment/task_env.py`（`TaskEnv`），策略端适配见 [`XPolicyLab`](./xpolicylab.md)；官方榜分仍须经云评测管线与 hidden layout 验证。

## 局限与风险

- **误区：本地仿真分 = verified 榜分。** 官方条目须经云评测与 hidden-layout；本地公开布局可复现但不足以单独认证。
- **误区：私有远程评测分数可直接宣传为官方榜。** 无完整开源产物的结果不算 verified。
- **许可证口径：** 根 `LICENSE` 为 **MIT**；README 仍出现 Non-Commercial 徽章/文案——引用与商用前自行核对最新 LICENSE。
- **算力与硬件门槛：** 全量 42 任务异构并行与真机三本体覆盖成本高；论文早期集成 30 策略，仓内适配持续增长，引用「多少模型」须标注核查日。
- **与认知基准不可混比：** [RoboBench](./robo-bench.md) 高分不蕴含 RoboDojo 高成功率。

## 关联页面

- [HERON-WorldRUA](heron-worldrua.md)：Agent Track 的仿真条目，分别记录过程分、成功率和规划等待。

- [HWM-0](./hwm-0.md) — 团队项目页 RoboDojo Sim 与独立 Preview 推理资产版本分开核对，不能仅凭模型名对比分数。

- [RoboChallenge Zero](./paper-robochallenge-zero.md) — 月度刷新真机操作任务、以严格零样本协议检验固定系统版本；与 RoboDojo 的 sim-and-real 评测维度互补，不能直接比较成功率

- [AA-Robotics v0.1](./aa-robotics.md) — coding-agent 驱动单臂真机的八项桌面评测；与 RoboDojo 的任务集合、硬件、评分口径不同，不可直接比数值。

- [COAP：具身图灵机与代码策略](./paper-coap-embodied-turing-machines.md) — RoboDojo 42 项双臂仿真任务上的论文报告；策略源码截至 2026-10-10 未提供公开入口。
- [HexaShell](./paper-hexashell.md) — 薄 Harness 编码 Agent；论文新布局复测 39.7%，官方项目 README 报 46.9% / 53.2，评测口径分开记录。

- [XPolicyLab](./xpolicylab.md) — 策略适配、O(N+M) 契约与上榜开源口（arXiv:2608.09892）
- [VLA](../methods/vla.md) — 通用操纵策略方法总览
- [Manipulation](../tasks/manipulation.md) — 操纵任务域
- [具身评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 本页落在策略成功率层与 sim↔real 层
- [具身评测基准知识链](../overview/hub-embodied-eval-benchmark.md) — 四层评测枢纽
- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md) — 闭环仿真评测方法论
- [仿真 vs 真机评测 gap](../concepts/sim-vs-real-eval-gap.md) — 外推校准
- [RoboBench](./robo-bench.md) — MLLM 认知评测对照
- [VLA SOTA Leaderboard](./vla-sota-leaderboard.md) — 论文摘录榜对照
- [Xiaomi-Robotics-1](./xiaomi-robotics-1.md) — 已报 RoboDojo 仿真分数的 VLA 案例
- [RoboDawn](./paper-robodawn.md) — **零 robot 训练** 的冻结 VLM agent；42 任务 1-shot **47.17%**（GPT-6 Astra）；**210** 评测轨迹可在 [robodawn.top/results](https://robodawn.top/results) 回放
- [Physical RSI 1.0](./physical-rsi.md) — Self-Harness 基线；项目页报 **2026-09-28 Overall #1**（代码待发布）
- [Simate](./simate.md) — Sipai 模型绑定 RoboDojo 评测（**进行中、分数未公开**，截至 2026-09-23）
- [PRM-as-a-Judge](./paper-prm-as-a-judge.md) — 冻结 2026-07-03 公开视频做过程评测；SR 与 OPD 排名不完全一致
- [GPT 6 Astra 具身策略评测](./paper-gpt-6-astra-embodied-policy.md) — 独立十任务子集：π0.5+GPT 混合 48% vs Direct 26%（50 对齐实例）
- [RoboLab](./robolab.md) — NVIDIA 高保真 sim 榜 RoboLab-120；真机策略零样本评测；与 RoboArena ρ=0.94
- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md) — 仿真栈底座

- 列表实体：[Awesome World-Action Models（RCL）](paper-rcl-wam-robot-learning-control-survey.md)
- 技术地图：[RCL Awesome WAM 技术地图](../overview/rcl-awesome-wam-technology-map.md)
- 方法/任务：[generative-world-models.md](../methods/generative-world-models.md)、[manipulation.md](../tasks/manipulation.md)

- [frontier-models-3d-cad-robotics-survey](../overview/frontier-models-3d-cad-robotics-survey.md)
- [awesome-world-action-models-rcl](paper-rcl-wam-robot-learning-control-survey.md)
- [locomotion](../tasks/locomotion.md)
- [agibot-go-3-preview](agibot-go-3-preview.md) — AGIBOT GO-3 Preview（榜单条目 GO-3 Nano Preview 的名次核对）
- [paper-compounding-physical-rsi](paper-compounding-physical-rsi.md) — Compounding Physical RSI（RoboDojo-Sim 42 任务上的仿真结果）

## 参考来源

- [论文摘录 robodojo_arxiv_2607_04434](../../sources/papers/robodojo_arxiv_2607_04434.md)
- [论文通读 robodojo_arxiv_2607_04434_reading_rdx7](../../sources/papers/robodojo_arxiv_2607_04434_reading_rdx7.md)
- [官网归档 robodojo-benchmark](../../sources/sites/robodojo-benchmark.md)
- [仓库归档 RoboDojo](../../sources/repos/robodojo.md)
- [仓库归档 XPolicyLab](../../sources/repos/xpolicylab.md)
- [公告：开放长期公益评测](../../sources/blogs/robodojo_open_longterm_eval_2026-07.md)

- [`sources/papers/rcl_awesome_wam_2607_04434_robodojo-a-unified-sim-and-real-benchmar.md`](../../sources/papers/rcl_awesome_wam_2607_04434_robodojo-a-unified-sim-and-real-benchmar.md) — 本条目策展摘录
- [`sources/papers/rcl_awesome_wam_catalog.md`](../../sources/papers/rcl_awesome_wam_catalog.md) — 列表总表
- [`sources/repos/awesome-world-action-models-rcl.md`](../../sources/repos/awesome-world-action-models-rcl.md)
- [`docs/PAPERS.md`](https://github.com/RCL-Robotics/Awesome-World-Action-Models/blob/main/docs/PAPERS.md) — 上游论文目录
- 论文：<https://arxiv.org/abs/2607.04434>

- [mmlab-physical-rsi](../../sources/sites/mmlab-physical-rsi.md)

- [dou_frontier_3d_modeling_robotics_mit_csail_2026](../../sources/papers/dou_frontier_3d_modeling_robotics_mit_csail_2026.md)

## 推荐继续阅读

- [机器人论文阅读笔记：RoboDojo](https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/11_Simulation_Benchmark/RoboDojo__A_Unified_Sim-and-Real_Benchmark_for_Generalist_Manipulation_Policies/RoboDojo__A_Unified_Sim-and-Real_Benchmark_for_Generalist_Manipulation_Policies.html)
- [RoboDojo Leaderboard Protocol](https://robodojo-benchmark.com/leaderboard/protocol) — 官方完整性与反刷榜全文
- [RoboDojo Documentation](https://robodojo-benchmark.com/doc/) — 安装、任务与 Quick Evaluation
- [XPolicyLab CONTRIBUTING / adapter 标准](https://github.com/XPolicyLab/XPolicyLab) — 上榜 PR 与 `demo_policy` 参考实现

- [Awesome World-Action Models (RCL) 仓库](https://github.com/rcl-robotics/Awesome-World-Action-Models)
- [原文](https://arxiv.org/abs/2607.04434)

## Awesome Agentic Robots 导航补充

- **论文入口：** [arXiv:2607.04434](https://arxiv.org/abs/2607.04434)。
- **项目或官方发布入口：** [项目页](http://robodojo-benchmark.com/)。
- **清单记录：** `survey_ax_2607_04434`；本次仅补充身份与链接，未重新通读或核验已有结论。
