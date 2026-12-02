---
type: entity
tags: [paper, benchmark, long-horizon, manipulation, orchestration, vlm-agent, simpler-env, widowx, franka, nvidia]
status: complete
updated: 2026-12-02
project_id: ladder-long-horizon-benchmark
arxiv: "2610.18053"
code: https://github.com/insait-institute/ladder
project: https://ladderrobotics.ai/research
original:
  - ../../sources/papers/ladder_arxiv_2610_18053.md
related:
  - ../concepts/simulation-evaluation-infrastructure.md
  - ../concepts/sim-vs-real-eval-gap.md
  - ../methods/hierarchical-reinforcement-learning.md
  - ../methods/vla.md
  - ./paper-maniladder-manipulation-benchmark.md
sources:
  - ../../sources/papers/ladder_arxiv_2610_18053.md
  - ../../sources/sites/ladder-project.md
  - ../../sources/repos/ladder-insait.md
summary: "LADDER（arXiv:2610.18053）在三个桌面仿真套件构建 145 项任务，按 1–10 个子目标观察长程衰减，并区分子目标进度、完整任务成功与高层编排代价；代码、Bridge 基线和评测回合公开。"
---

# LADDER：长程机器人操作基准（A Long-Horizon Robot Manipulation Benchmark）

## 一句话定义

LADDER 在相同场景和任务类别中逐级增加子目标，检验低层策略接收完整指令、接收分步子目标或由高层智能体直接编排工具时，完整成功率与部分进度如何随任务变长而变化。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| VLM | Vision-Language Model | 做任务分解、场景跟踪及子目标验证 |
| VLA | Vision-Language-Action | 该基准的学习型低层执行器类别 |
| PSP-Agent | Plan-See-Pick Agent | 作者实现的工具选择编排系统 |
| SR | Success Rate | 完成全部目标和约束的回合比例 |

## 核心信息

| 项 | 内容 |
|---|---|
| 作者 | Petko Petkov、Giuliano Albanese、Nikolay Nikolov、Luc Van Gool、Jonathan Tremblay、Danda Pani Paudel |
| 机构 | 计算机科学、人工智能与技术研究所（INSAIT）、英伟达（NVIDIA） |
| 版本 | arXiv:2610.18053v1，2026-10-13 |
| 规模 | 145 项任务、八类、1–10 子目标、每系统 2,024 个仿真回合；LADDER-Lite 是 10 项任务子集 |
| 本体 | SimplerEnv-Long 与 RobotArena-∞-Long 用 WidowX；RoboLab-Long 用 Franka。论文另选少量场景做两种真机对照 |
| 发布 | 官方代码、Bridge 基线、仿真套件、回合日志视频及离线 VLM 基准均有公开入口 |

## 为什么重要

单步抓放是必要条件，但每多一次抓放、目标切换或重试就多一次失败机会。整回合成功不知道卡在哪一步；部分进度又可能忽略顺序错误或误动排除物。LADDER 将两个指标及失效类型分别记录，适合诊断高层系统与执行器之间的接口。

## 核心原理

- **按长度分层。** 138/145 项任务是同场景、同类别短任务的增量版本。长任务保留原有子目标，增加目标物及相应容器容量；并非像素、物体数量和时间预算都相同。八类任务覆盖单目的地、多目的地、转移、中继、重访、排除、严格顺序和重复物体。
- **切换与执行拆开。** 低层基线直接收整条指令，文本编排方案逐个给策略发子目标；周期、本体感知、视觉或特权状态可触发切换或验证。工具选择方案使用几何和预定义操作原语，不复用同一学习型执行器；比较不能简单归因于高层 VLM，特权验证器也不是可部署方法。
- **分开记录。** 模拟器程序化检查各目标，只有满足全部子目标及任务约束才计整回合成功。另报子目标进度、回撤和失败原因。WidowX 每子目标 100 步（5 Hz），RoboLab-Long 每回合 900–4,950 步（15 Hz）；仿真在系统计算时暂停，步数预算不等于墙钟时间。

```mermaid
flowchart TB
  task["同场景任务系列：1 到 10 个子目标"] --> orch["直接指令、文本子目标或工具编排"]
  orch --> exec["学习型策略或操作原语"]
  exec --> sim["仿真推进并返回观测"]
  sim --> decide["按方法选择切换、检查或重试"]
  decide --> orch
  sim --> eval["独立判据：目标、顺序、排除约束"]
  eval --> logs["完整成功、部分进度与失败日志"]
```

## 源码运行时序图

基于官方固定版本的 SimplerEnv-Long 路径。该图不将另外两个仿真套件或真机运行假设成同一拓扑。

```mermaid
sequenceDiagram
  participant E as scripts/eval.sh
  participant L as vlam_simpler_bridge.sh
  participant Z as simpler_server
  participant R as run_model
  participant O as results.yaml
  E->>L: 选择任务与方法配置并启动
  L->>L: Bazel 生成启动脚本
  L->>Z: 启动仿真 ZMQ 服务
  Z-->>L: 就绪
  L->>R: 启动模型客户端并传入仿真端口
  loop 回合步数预算内
    R->>Z: 发送动作请求
    Z-->>R: 返回观测和进度反馈
  end
  R->>O: 写入评测输出
  L-->>E: 等待进程结束
  E->>O: 核对每项任务存在成功字段
```

## 实验与评测

| 方法 | 论文表 3 Overall | 官网 Suite mean |
|---|---:|---:|
| 低层策略直接接整条指令 | 11.0% | 13.1% |
| 本体验证器 | 25.0% | 25.0% |
| VoLo | 25.3% | 25.3% |
| 特权验证器 | 29.6% | 29.8% |
| PSP-Agent | 40.1% | 42.8% |
| GPT-Policy | 62.0% | 63.3% |

Overall 是合并三个套件的全部回合；Suite mean 是三个套件的成功率等权，网站榜单采用后者。两列不是模型版本差异，LADDER-Lite 也不能混入全量分数。低层策略单子目标 85.4%，两子目标 26.9%，五子目标 0.0%。离线 VLM 的最佳分解精确匹配率为 93.1%、最佳场景状态跟踪全对率为 70.8%；这些不是闭环成功率。

真机图 7 对三种系统每项任务各跑 12 回合。表 10 所列多子目标任务聚合成功率为 WidowX 1.2%／31.0%／76.2%，Franka 5.6%／58.3%／75.0%（低层／本体验证器／PSP-Agent）；该范围内排序与仿真一致。Franka 五子目标单目的地的 0.0%／8.3%／25.0% 不在同一步数预算下，且 PSP-Agent 首次 0/12 的重跑前成绩未纳入。

## 结论

这个基准适合分辨「规划器接着往下走」与「机器人真的完成了当前动作」，不宜只读总榜分数。

1. 首先按子目标数看完整成功率，再看进度与回撤；否则单步高分会掩盖长程衰减。
2. 固定同一个低层策略对比切换和验证，才能判断提前推进是否为主要原因。
3. 将模拟器特权验证与普通视觉验证分开，不能把模拟真值当成真机可用观测。
4. 对报告同时注明聚合分母、模型与步数预算，并将整回合完成、成本与实际运行时间分开。

## 与其他工作对比

- [ManiLadder](./paper-maniladder-manipulation-benchmark.md)（arXiv:2611.16374）是另一个基准，按参考策略校准 112 项任务的四级难度，并用 AL@50 看覆盖；本页 LADDER 重点是同场景内增长的任务链和过程诊断。
- [SimplerEnv](./paper-simplerenv-real2sim-eval.md) 与 [RoboLab](./robolab.md) 是其两条仿真基础；LADDER 进一步设置长程组合任务与判据，不能把它的分数直接与基础套件横比。
- [BATON](./paper-baton-long-horizon-manipulation.md) 是长程操作策略及编排方法，而不是这套 INSAIT/NVIDIA 评测协议。

## 工程实践

可先读 [公开回合](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Evaluation-Episodes) 的日志和视频，再用官方 `scripts/eval.sh` 对单个场景跑基线。README 的 `--task lite` 为快速验证，不表示已跑正式全量套件。按发布卡片，主表有 20,240 个日志与视频回合；另有 145 个场景样例和 562 帧的[离线 VLM 基准](https://huggingface.co/datasets/INSAIT-Institute/LADDER-Offline-VLM-Benchmark)。已验证固定版本的入口语法与帮助，不声称已启动模拟器或复现实验。

## 局限与风险

- 侧重桌面抓放，论文明确不评推、滑和关节物体。工具式方法在仿真用真值深度，不能视为与低层视觉策略同输入的纯模型对照。
- 官网页面估算 GPT-Policy 每成功回合 6.49 美元、PSP-Agent 0.33 美元，只计托管 VLM API，不含模拟器和低层 GPU；估算基于作者记账，并非当前报价。
- 真机任务、方法数量有限；附录 E 明示 PSP-Agent 与其他系统相隔一个月测试。对齐布局参考并不消除试验条件、预算或重跑影响。

## 关联页面

- [仿真评测基础设施](../concepts/simulation-evaluation-infrastructure.md) · [sim-vs-real 评测差距](../concepts/sim-vs-real-eval-gap.md)
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) · [具身模型测评 Stage 3](../../roadmap/depth-embodied-eval.md)
- [分层强化学习](../methods/hierarchical-reinforcement-learning.md) · [VLA](../methods/vla.md)

## 参考来源

- [论文 v1 归档](../../sources/papers/ladder_arxiv_2610_18053.md) · [项目页归档](../../sources/sites/ladder-project.md) · [官方源码核查](../../sources/repos/ladder-insait.md)

## 推荐继续阅读

- [论文 v1 全文](https://arxiv.org/html/2610.18053v1)：先读表 3，再对照附录 E 的真机试验约束。
- [官方研究页](https://ladderrobotics.ai/research)：对照两种总体口径、按长度曲线及代价分解。
