---
type: entity
tags: [robot-use-agent, agentic-robotics, manipulation]
status: complete
updated: 2026-12-18
project_id: article-robotshub-skydive-robot-harness
project: https://mp.weixin.qq.com/s/vDZ1kT7-ioYkqLJCkcx2SQ
original: ../../sources/blogs/wechat-robotshub-skydive-robot-harness-2026-12-18.md
sources:
  - ../../sources/blogs/wechat-robotshub-skydive-robot-harness-2026-12-18.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/robot-use-agent.md
  - ./skyrua-hexafuture.md
  - ./skydive-rua-roboparty.md
  - ./paper-openrua.md
  - ./paper-auriga-technical-report.md
  - ./paper-opensauce.md
summary: "RobotsHub 从信息、时间与物理约束出发，把 RUA 的任务决策、Robot Harness 的运行协调，以及本地物理反馈拆开讨论。"
---

# From Skydive to Robot Harness: First Principles of Robot-Use Agents（从 Skydive 到 Robot Harness：RUA 的第一性原理）

## 一句话定义

RobotsHub 从信息、时间与物理约束出发，把 RUA 的任务决策、Robot Harness 的运行协调，以及本地物理反馈拆开讨论。

## 英文缩写速查

- **RUA (Robot-Use Agent)**：根据任务和反馈选择怎样调用机器人的能力。
- **API (Application Programming Interface)**：用来提交请求和读取设备或仿真反馈的接口。

## 为什么重要

同一个模型换接口就可能表现不同。能生成动作、工具成功返回、实际完成任务是三件事；机器人还有模型思考时仍然在运动、接触或滑移的情况。

## 核心机制

| 更新对象 | 闭环在改变什么 | 用什么验收 |
| --- | --- | --- |
| 当前运动 | 本地控制用最新观测修正动作，不依赖慢模型逐步返回 | 控制误差、超时与实际停止 |
| 当前任务 | RUA 根据证据更换技能、补观测或请求接管 | 恢复后是否达成原目标 |
| 后续回合 | 将有出处的轨迹或技能修订交给独立评估 | 留出任务、旧能力复验和版本回滚 |

```mermaid
flowchart TD
  O[任务目标与可验收条件] --> R[RUA 根据现场证据选技能]
  R --> H[Harness 重验前提并接纳请求]
  H --> L[本地闭环执行]
  L --> V[独立观测并验收结果]
  V -->|异常或证据不足| R
  V --> T[保存回合证据]
  T --> E[独立验证候选技能版本]
```

## 工程实践

状态快照带时间、对象、坐标系和来源；动作提案带前提、资源和期限；执行事件记录真正生效的时刻；验收另存判据和证据。模型返回后重验易变条件。设备回执超时先按原请求号查询，别把未知状态当成动作未执行。分别报告首次完成、恢复后自主完成、人工帮助后完成以及证据不足。

## 案例对照

- [HexaFuture SkyRUA](./skyrua-hexafuture.md)：无动作代码运行时不推进仿真，不能用它证明等待对运行中的物理系统没有代价。
- [RoboParty skydive-RUA](./skydive-rua-roboparty.md)：推理期间继续步进。JSON 分支六布局只有两个达到 100 mm，剪刀 99.831 mm 未通过，结束信号不是物理验收。
- Auriga 同模型在原 RoboDojo 条件下从 22.5% 到 57.7%；76.2% 来自去掉机械臂执行负担的诊断条件，不是原任务成绩。OpenRUA 用原生 ROS 2 接口，减少专用编排，不等于没有运行基础设施。

## 局限

这是一篇工程评论，不是统一协议实验，也未发布文章所提架构的一套完整实现。引用的项目成绩各有自己的任务和时钟定义。文本提取存在截断，未标全文读完。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [原始资料归档](../../sources/blogs/wechat-robotshub-skydive-robot-harness-2026-12-18.md)

## 推荐继续阅读

- [OpenRUA](./paper-openrua.md)
- [Auriga](./paper-auriga-technical-report.md)
- [OpenSauce](./paper-opensauce.md)
