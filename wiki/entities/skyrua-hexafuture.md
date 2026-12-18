---
type: entity
tags: [robot-use-agent, agentic-robotics, manipulation]
status: complete
updated: 2026-12-18
project_id: skyrua-hexafuture
project: https://github.com/HexaFuture/SkyRUA
original: ../../sources/repos/skyrua-hexafuture-2026-12-18.md
sources:
  - ../../sources/repos/skyrua-hexafuture-2026-12-18.md
related:
  - ../methods/robot-agent-harness.md
  - ../methods/embodied-agent-benchmarking.md
  - ../concepts/robot-use-agent.md
  - ./article-robotshub-skydive-robot-harness.md
  - ./skydive-rua-roboparty.md
summary: "HexaFuture 的 SkyRUA 把 RoboDojo 任务、相机和 Python 控制接进网页；没有动作驱动时不推进仿真。"
---

# SkyRUA by HexaFuture（网页 Python 与 RoboDojo 机器人接口）

## 一句话定义

HexaFuture 的 SkyRUA 把 RoboDojo 任务、相机和 Python 控制接进网页；没有动作驱动时不推进仿真。

## 英文缩写速查

- **RUA (Robot-Use Agent)**：根据任务和反馈选择怎样调用机器人的能力。
- **API (Application Programming Interface)**：用来提交请求和读取设备或仿真反馈的接口。

## 为什么重要

暂停式仿真把模型墙钟耗时与仿真动作预算分开，适合交互开发，但不能据此估计运行中的设备会等多久。

## 核心机制

网页提交 Python 代码，管理器维护回合，隔离的 Python 会话使用机器人接口；策略能见图片、机器人状态和指令，不直接得到物体位姿或深度图。仿真官方判分在回合结束后给出。

### 源码运行时序图

```mermaid
sequenceDiagram
  participant W as 网页或 Agent
  participant M as Board Manager
  participant P as Python Session
  participant S as RoboDojo
  W->>M: 提交回合内的代码
  M->>P: 交给会话执行
  P->>S: 机器人接口触发动作与步进
  S-->>P: 图像、机器人状态
  P-->>W: 输出、图像和步数
```

## 工程实践

按回合保存结果、时序和状态；把仿真步数与端到端耗时分开记。单独验证目标机器人服务和安全设施，不将仿真记录当真机结果。

## 局限

作者演示不等于多任务成功率；仓库列出真机对接方式，不等于本文核验了真机表现。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [具身智能体评测](../methods/embodied-agent-benchmarking.md)
- [Robot-Use Agent](../concepts/robot-use-agent.md)

## 参考来源

- [原始资料归档](../../sources/repos/skyrua-hexafuture-2026-12-18.md)

## 推荐继续阅读

- [OpenRUA](./paper-openrua.md)
- [Auriga](./paper-auriga-technical-report.md)
- [OpenSauce](./paper-opensauce.md)
