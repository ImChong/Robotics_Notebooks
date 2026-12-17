---
type: entity
project_id: holoagent-1
tags: [paper, agentic-robotics, navigation, manipulation, multi-robot]
status: complete
updated: 2026-12-16
venue: "Horizon Robotics Technical Report"
project: https://horizonrobotics.github.io/robot_lab/holoagent_1/
original: ../../sources/papers/holoagent-1-technical-report.md
sources:
  - ../../sources/papers/holoagent-1-technical-report.md
  - ../../sources/sites/holoagent-1.md
related:
  - ../methods/robot-navigation-workflow.md
  - ../methods/robot-software-integration.md
  - paper-agentic-2606-23565.md
  - hwm-0.md
  - robodojo.md
summary: "地平线 HoloAgent-1 将导航、操作及多机器人交接统一为工具反馈驱动的 RUA 循环；使用同一 HWM-0 后训练权重时，RoboDojo 210 回合子集的五维等权成功率从 43.50% 提至 53.33%。"
---

# HoloAgent-1：导航、操作与异构多机器人编排 | HoloAgent-1 Technical Report

## 一句话定义

地平线 **HoloAgent-1** 是把导航和操作策略当工具调用的 Robot-Use Agent：单机子智能体用执行证据决定继续、恢复或重规划，多机主智能体按能力、依赖和进度分派任务。它是独立技术报告，不是 HoloAgent-0 的 arXiv 修订版。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| RUA | Robot-Use Agent | 调用机器人能力并检查执行结果的智能体 |
| DAG | Directed Acyclic Graph | 表达跨机器人子任务的依赖关系 |
| RSI | Recursive Self-Improvement | 此处指离线分析执行记录、改编排器并重评 |
| SR | Success Rate | 完成任务的比例，RoboDojo 表按五类等权 |
| PS | Progress Score | 任务进度分数，不是成功率 |

## 为什么重要

HoloAgent-0 已有空间记忆、技能图和失败反馈，但不少中间动作仍由预设流程决定。HoloAgent-1 把「要不要换工具、继续还是重规划」放到运行闭环里。用同一个 learned policy 的两组对照能较清楚地看到：**HWM-0 做连续操作，Harness 决定何时调用它、何时用普通运动命令，以及执行后是否达到了子目标。**

## 核心机制

- **主智能体负责全局。** 将任务展开成 DAG，只派发依赖已满足的子任务，根据机器人能力、可用性和进度安排并行与交接。
- **机器人子智能体负责现场。** 读取空间记忆与任务记忆，调用定位、导航、感知或操作工具，用相机、工具回执和执行历史核验，再决定下一步。
- **同一工具约定，不同实现。** Habitat 导航走 HoloNav-0；RoboDojo 操作用 HWM-0；真机接口经 ROS 2 适配，洗衣演示用 HoloBrain-0.5 操作和 HoloMotion-2 或本体控制。
- **离线改 Harness。** 收集失败轨迹，调整例如终点检查、委托段长或工具配置，再在同一协议回测；不是机器人在执行时更新权重。

```mermaid
flowchart LR
  U["用户目标"] --> M["主智能体：任务 DAG"]
  M -->|"依赖就绪且能力匹配"| A["各机器人子智能体"]
  A --> T["调用策略或原生工具"]
  T --> E["仿真或真机适配器"]
  E --> F["相机与工具执行回执"]
  F --> A
  A -->|"进度、失败或交接证据"| M
  F --> R["离线改 Harness 并复评"]
```

## 实验与评测

| 场景 | 报告结果 | 口径 |
| --- | --- | --- |
| R2R-CE Rand100 | SR 93.00%，人工参照 94.00%；系统 SPL 71.08 | 开发集，迭代也用同批路线，不是留出结果 |
| HM3D-OVON-120 | 0.25 m 门槛 SR 70.83%、SPL 44.74% | 目标搜索仿真；不与 1.0 m 门槛混用 |
| RoboDojo | 同一中训 HWM-0：25.50→39.50%；同一后训权重：43.50→53.33% | 42 项各前 5 回合；五类等权，非 2,100 回合完整评测 |
| 真机洗衣协同 | 双 G1、HexFellow 轮式双臂、两套 Piper-X 工位，共 15 个有依赖的子任务 | 定性展示了等待、并行和交接，未给出持续吞吐或重复成功率 |

## 与其他工作对比

对比 HoloAgent-0，任务的下一步与跨机分派更依赖现场反馈。对比独立 HWM-0，Hybrid Execution 用生成的程序把 HWM-0 与感知、几何及直接臂爪指令混合，Policy Delegation 只委托策略，不能把表 4 的 Hybrid 增益归给纯委托。R2R-CE 的后期 RSI 同时有规划模型/推理力度变化，不能把 80%→93% 的增益全归于工具调整。

## 工程实践

用图 1–2 读主控和子控的接口，再用附录 C 的洗衣任务验收：装袋必须等上衣和短裤折好，也必须确认移动机器人把袋子撑开。可分别记录依赖是否满足、工位是否分派正确、交接是否由对方确认，避免将工具返回成功误读为任务完成。

**源码时序边界：** 官方仓库目前开放的是 HoloAgent-0 与 FSR-VLN，HoloAgent-1 实现仍标为待发布。上述 Mermaid 是技术报告中的系统流程，不是 1.0 的源码运行时序；未运行机器人或仿真。

## 局限与风险

固定 Rand100 的离线迭代不等于跨部署持续自改；多机真实视频不代表稳定产能或误动作安全性。完整 RoboDojo 2,100 回合仍待报告。不要按旧版仓库的部署指南声称复现了新版；HoloAgent-1 的集成代码开放状态与被调用的独立策略项目须分别核对。

## 结论

HoloAgent-1 最值得看的是把**执行验收**纳入任务编排：策略完成一个动作段后，机器人子智能体先看结果，主智能体再据此释放后续依赖或换一条工作路径。

## 关联页面

- [机器人导航工作流](../methods/robot-navigation-workflow.md)
- [机器人软件集成](../methods/robot-software-integration.md)
- [HoloAgent-0](paper-agentic-2606-23565.md)
- [HWM-0](hwm-0.md)
- [RoboDojo](robodojo.md)

## 参考来源

- [技术报告通读归档](../../sources/papers/holoagent-1-technical-report.md)
- [作者项目与仓库发布状态](../../sources/sites/holoagent-1.md)

## 推荐继续阅读

先读报告第 3 节与附录的任务依赖表，再对照图 9、表 4 看同一权重从独立推理到 Hybrid Execution 的变化。
