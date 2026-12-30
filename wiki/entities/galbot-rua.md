---
type: entity
project_id: galbot-rua
tags: [galbot, project, robot-use-agent, benchmark, evaluation]
status: draft
updated: 2026-12-29
summary: "银河通用基于 GPT-6.3 Astra 的机器人使用智能体；RoboDojo 仿真 Separate 榜四维平均 Score 96.73 / SR 95.65%，流式模式的原始技术材料待核。"
url: https://robodojo-benchmark.com/leaderboard/rollouts/Galbot_RUA?bench=sim
original:
  - ../../sources/sites/galbot-rua-robodojo-2026-12-29.md
sources:
  - ../../sources/sites/galbot-rua-robodojo-2026-12-29.md
  - ../../sources/sites/robodojo-agent-track-rule-2026-12-29.md
related:
  - ./robodojo.md
  - ../concepts/robot-use-agent.md
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
---

# Galbot-RUA | 银河通用机器人使用智能体

## 一句话定义

2026-12-27 登上 RoboDojo 仿真 Agent 榜，官方登记基础模型 GPT-6.3 Astra；目前可核实的是固定评测协议下的系统级成绩，不是独立发布的模型权重。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RUA | Robot-Use Agent | 利用任务和反馈决定机器人操作的智能体 |
| SR | Success Rate | 任务完成率；本榜按能力维度等权聚合 |
| VLA | Vision-Language-Action | 视觉-语言条件动作策略，是否用于此实现待核 |
| RGB | Red Green Blue | 普通彩色图像 |

## 为什么重要

同一个基础模型在不同执行接口和调度策略下可能产生不同的任务结果，榜单成绩与系统耗时必须在统一评测协议中解释。该条目提供了可核查的仿真对照点。

## 核心信息

| 项目 | 内容 |
|---|---|
| 机构 | 银河通用（Galbot） |
| 基础模型 | GPT-6.3 Astra（官方榜单） |
| 官方评测 | RoboDojo-Sim Agent，不含 Open 维度 |
| 首次公布 | 2026-12-27；2026-12-29 查榜 |
| 开放情况 | 公开榜单、规则、部分回放；独立方法全文、源码、权重、运行入口尚未找到 |

## 核心原理与证据边界

下图是已核对的**评测流程**，而不是未经披露的模型内部结构。RUA 的内部工具、具体动作输出、相机输入和 Streaming 调度仍待原文补齐。

```mermaid
flowchart LR
    Task["官方任务描述与允许的观测"] --> Agent["Galbot-RUA<br/>GPT-6.3 Astra"]
    Agent --> Env["RoboDojo-Sim<br/>ARX-X5"]
    Env -->|执行反馈| Agent
    Env --> Eval["过程评分与成功判定"]
    Eval --> Rank["四维等权聚合<br/>Separate 与 Mixed 分列"]
```

## 评测与对比

| 维度 | Score | SR |
|---|---:|---:|
| 泛化 | 95.45 | 93.83% |
| 精度 | 97.70 | 97.50% |
| 长程 | 94.58 | 92.25% |
| 记忆 | 99.17 | 99.00% |
| 四维平均 | **96.73** | **95.65%** |

在默认按 Score 排列的 Separate 榜，第二 HERON-WorldRUA 为 85.87/82.81%，差 10.86 分、12.84 个百分点；按 SR 排序第二是 KnowinAgent-Uni Lite（83.69%），差 11.96 个百分点。Mixed 榜包含标星条目，第二 HexaShell* 为 89.80/87.52%，差 8.13 个百分点；四维第一仅成立于 Separate。官网聚合由公开 JS 复算，不代表独立复跑。公开回放目录包含 34 个任务名和 12 个随机变体、276 个唯一回放键（259 成功标签、17 失败标签），只证明回放目录覆盖，不是全量评测分母。

### Streaming 与跨基准成绩：待核

发布线索报称中位任务耗时 1050.8→377.0 秒，约 2.79 倍加速，90.8% SR；另有 RoboColiseum II 本地 59.33 分。尚未找到团队的一手实现、测试样本与时间定义，暂不纳入官方成绩对比。单纯较低中位耗时不能证明控制循环频率提高、安全中断可靠或真机实时性。

## 工程实践

- 流式执行评估须固定模型、harness、任务布局和预算，对比分阶段耗时、成功率、尾时延、观测年龄以及取消后已执行动作；此为建议，非本项目复现结论。
- 评测时保持系统冻结、每回合重置记忆，禁止利用前序评测布局反馈调参、预置专属解或使用隐藏评估器状态；允许单回合内正常闭环修正。官方 Agent 一种 seed 与其他多 seed 赛道的统计边界不同。
- **源码运行时序图：不适用。** 尚未找到本条目的可运行实现；官方 benchmark 的代码不等于 Galbot-RUA 的实现。

## 局限与风险

目前主要证据来自榜单、规则和公开回放清单，不标星不证明独立审计完备。项目内部机制、推理配置、代码、权重、真机完整任务成绩和 Streaming 原始实验尚未得到一手核实；本页保持草稿，不能据此宣称硬件控制性能或 RoboColiseum 正式排名。

## 关联页面

- [RoboDojo](robodojo.md) — 四维评测与防专项调优规则。
- [RUA](../concepts/robot-use-agent.md) — 区分基础模型、harness 和执行技能。
- [Robot Agent Harness](../methods/robot-agent-harness.md) — 观测、命令契约、恢复与调度。
- [具身智能体评测](../methods/embodied-agent-benchmarking.md) — 固定预算和独立环境验证。
- [具身大模型评测基准选型闭环](../queries/embodied-eval-benchmark-selection-loop.md) — 按仿真任务结果、执行过程和真机证据核对榜单结论。
- [Agentic Robotics 纵深路线](../../roadmap/depth-agentic-robotics.md) — Stage 5 公平归因与实时评测。

## 参考来源

- [官方榜单、回放清单与原文核对记录](../../sources/sites/galbot-rua-robodojo-2026-12-29.md)
- [RoboDojo Agent 规则](../../sources/sites/robodojo-agent-track-rule-2026-12-29.md)

## 推荐继续阅读

- [官方 Galbot-RUA 回放](https://robodojo-benchmark.com/leaderboard/rollouts/Galbot_RUA?bench=sim)
- [官方评测规则](https://robodojo-benchmark.com/leaderboard/agent-rule)
