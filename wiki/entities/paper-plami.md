---
type: entity
project_id: plami
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.19034"
summary: "让冻结的 VLA 负责常规执行，只在失败或卡住时调用推理智能体来重试或直接修正。"
project: https://www.di.ens.fr/willow/research/plami/
code: https://github.com/sarapieri/plami
sources:
  - ../../sources/papers/plami-arxiv-2612-19034.md
original:
  - ../../sources/papers/plami-arxiv-2612-19034.md
related:
  - ../tasks/manipulation.md
  - ../methods/agentic-manipulation-policies.md
---

# PLAMI：冻结 VLA 的长程操作规划与干预 | PLAMI: Efficient Robot Agents for Long-Horizon Manipulation

## 一句话定义

让冻结的 VLA 负责常规执行，只在失败或卡住时调用推理智能体来重试或直接修正。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| VLA | Vision-Language-Action | 从观测与指令输出动作的策略 |

## 为什么重要

全程直接控制会重复消耗推理预算，只用 VLA 则缺少失败诊断。PLAMI 的对照价值在于测定何时动用哪一层。

## 核心原理

智能体规划子任务，策略执行后返回结构化状态和视觉摘要；智能体判断继续、重试还是直接控制，不读取仿真特权成功信号。

```mermaid
flowchart LR
  A["任务意图分解"] --> B
  B["运行冻结 VLA"] --> C
  C["汇总观测与执行报告"] --> D
  D["继续、重试或直接修正"]
```

## 源码运行时序图

以下按官方单回合启动文档整理，未执行。

```mermaid
sequenceDiagram
  participant L as episode launcher
  participant A as agent runtime
  participant M as MCP tools
  participant P as policy and simulation servers
  L->>A: 按任务、种子和工具配置启动回合
  A->>M: 选择观察、策略执行或直接干预
  M->>P: 请求策略动作并推进环境
  P-->>A: 经工具返回观测与执行报告
  A-->>L: 保存回合工具调用与判定
```

## 评测与证据

RoboCasa365 相对基础观测/控制工具智能体提升 16.7 个百分点，推理成本约为其 1/3.6。另测 RoboVoLo 和现实 UR5。

## 与其他工作对比

记录同一子任务的重试、接管和恢复结果，区分真实失败、策略执行完但误判失败，以及误判完成。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

官方仓提供工具、模拟器和策略服务器及启动器；本次仅核对说明，未运行。

## 局限与风险

物品掉出可达区无法靠推理恢复；真机部分操作也会触达 20 分钟上限。

## 结论

把智能体用在少数关键纠错时刻，可以兼顾常规技能执行和长程监控。

## 关联页面

- [机器人操作](../tasks/manipulation.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)

## 参考来源

- [一手资料归档](../../sources/papers/plami-arxiv-2612-19034.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.19034v1)
- [作者项目页](https://www.di.ens.fr/willow/research/plami/)
- [官方代码快照](https://github.com/sarapieri/plami/tree/25af295bba0e6504870299c8db3ae1e2b87acd06)
