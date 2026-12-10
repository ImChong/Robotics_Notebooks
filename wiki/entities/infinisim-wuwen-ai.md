---
type: entity
tags: [robotics, simulation, evaluation, benchmark, simready, real2sim]
status: complete
updated: 2026-12-08
project_id: infinisim-wuwen-ai
project: https://www.wuwen-ai.com/wuyin-platform/evaluation-standards/
summary: "无问智科 InfiniSim 将任务提示和机器人型号转成仿真资产、场景及评测协议，并按成功、进度、效率、平滑、安全、泛化和人工干预拆开记录具身策略表现。"
original: ../../sources/blogs/embodied_intelligence_heart_astra_infinisim_2026_12_08.md
sources:
  - ../../sources/blogs/embodied_intelligence_heart_astra_infinisim_2026_12_08.md
  - ../../sources/sites/wuwen_ai_simulation_evaluation.md
related:
  - ../methods/embodied-agent-benchmarking.md
  - ../methods/engineering-simulation-workflow.md
  - ../overview/hub-embodied-eval-benchmark.md
  - ./paper-embodiedgen-v2-sim-ready-world-engine.md
---

# InfiniSim: On-demand Simulation Evaluation · 无问智科无穹世界模拟器与按需具身评测

## 一句话定义

InfiniSim 是无问智科面向具身智能的仿真与评测平台。本节点收录「具身智能之心」的整篇案例文章，并用无问智科官网核对平台定位。案例数字来自报道转述的厂商试验，不是独立复现。

## 英文缩写速查

| 缩写 | 全称或报告口径 | 说明 |
|---|---|---|
| SR | Success Rate | 任务成功率 |
| MTBI | Mean Time Between Interventions | 自主总时长÷干预事件数，案例以仿真秒计 |
| ATI | 自主任务数÷干预事件数 | 每次干预对应的自主任务数 |
| EEF | End Effector | 末端执行器；案例用于区分策略接口 |
| USD | Universal Scene Description | 场景导出格式之一 |

## 为什么重要

成功率只能回答任务有没有做完。同一策略即使分数高，也可能需要频繁接管、绕远或动作更不平稳。案例把固定桌面题换成更接近业务的场景，比较同几套策略的指标，让选型不只由一张榜单决定。

## 核心原理与流程

输入任务和指定本体。Gen2Sim / Scan2Sim 提供仿真资产；场景组装把描述转换成物件、朝向、支撑和通行约束，再依据实际尺寸布局，验收后输出场景。评测层配置初始状态、任务逻辑和结束条件，并分别统计成功、执行质量和干预。以下是公开描述的流程，不代表源码时序。

```mermaid
flowchart LR
  A["任务描述和机器人型号"] --> B["生成或选取仿真资产"]
  B --> C["把空间与功能约束变成规则"]
  C --> D["布局并做几何与语义验收"]
  D --> E["固定初始状态、接口和评测协议"]
  E --> F["运行并分别记录成功、质量、干预"]
```

## 评测与对比

- **准备成本：** 报道给出的某次同规模准备对照是人工 591 分钟对系统 30 分钟，按原数值约 **19.7 倍**，度量的是协议准备而非仿真或机器人执行速度。资产生成、后续修整与整套场景组装也是不同耗时口径。
- **桌面与扩展场景：** 桌面案例中 Astra+EEF 的 SR 最高，Astra+OpenPI 的综合分最高；扩展到两个厨房、两个工业任务后，报道的 Astra 变体成功率范围从约 83%–97% 降至 40%–52%，SR 榜首换为 Astra+Demo。该比较是 **Franka 仿真任务**，不是上产线后的实测。
- **值守成本：** Astra+EEF 的 MTBI 从 1127.27 仿真秒降至 92.05，ATI 从 29 降至 0.829。ATI 小于 1 表示按该组汇总口径，干预事件数多于自主任务数，不表示每一个回合都发生了干预。没有干预时应同时公布任务数及暴露时间，不把除零写成常规分数。

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

保留一份固定回归集，再按业务建带明确验收规则的压力集；对照时冻结场景版本、随机种子、机器人与动作接口和策略预算。联合报告成功、终态、效率、碰撞、干预事件及实际暴露时长，分清人工重置、任务内接管与安全停机。这些是基于案例的使用建议，并不是 InfiniSim 已公开的实现保证。

## 局限与结论

文章开场引用的不同机构结果跨平台、机器人、任务和动作接口，不能合成单一 Astra 名次。官方站点可核对仿真、真机评测与生成式场景工具链的定位；本次未找到能够独立重跑本轮四种策略对照的正式论文、版本固定的源代码、随机种子和原始履历。未复测，因此不画源码时序图。

## 关联页面

- [具身智能体评测](../methods/embodied-agent-benchmarking.md)：固定回归与压力测试分别管理。
- [工程仿真建模与验证](../methods/engineering-simulation-workflow.md)：区分建模、仿真验收和真机验收。
- [具身大模型评测基准选型闭环](../overview/hub-embodied-eval-benchmark.md)：从基准的指标与场景覆盖做选型。
- [EmbodiedGen v2](./paper-embodiedgen-v2-sim-ready-world-engine.md)：相关的 SimReady 资产与世界生成研究，不等于此次平台对照可复现。

## 参考来源

- [用户提供的微信原文与核查记录](../../sources/blogs/embodied_intelligence_heart_astra_infinisim_2026_12_08.md)
- [无问智科官方产品资料](../../sources/sites/wuwen_ai_simulation_evaluation.md)

## 推荐继续阅读

- 先读微信原文关于新场景的结果，再对照[官网测评标准](https://www.wuwen-ai.com/wuyin-platform/evaluation-standards/)。要选产线方案，应补同任务真实工位的成功、值守和安全记录。
