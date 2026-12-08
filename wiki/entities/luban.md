---
type: entity
project_id: luban
code: https://github.com/Luban-Agents/Luban
project: https://liutong-luban-project.netlify.app/
status: complete
updated: 2026-12-08
summary: "把具身任务拆成技能调用、结果验证和反馈重规划，并将过程写为可检查的结构化运行日志。"
related:
  - ../methods/robot-agent-harness.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/bimanual-manipulation.md
sources:
  - ../../sources/repos/luban.md
original:
  - ../../sources/repos/luban.md
---

# Luban 鲁班：任务图驱动的具身智能体框架｜Composable Embodied Agents

## 一句话定义

把具身任务拆成技能调用、结果验证和反馈重规划，并将过程写为可检查的结构化运行日志。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
| --- | --- | --- |
| LLM | Large Language Model | 可选的任务分解和规划后端 |
| CPU | Central Processing Unit | 离线计数示例即可运行，不需要 GPU |

## 为什么重要

先用可重放的执行记录定位错误发生在规划、技能还是验收，再考虑更换模型。

## 核心机制

同步 Runtime 管理回合；基础 DirectPipeline 调用 agent 的记忆、规划、技能和验收接口。任务图是另一种执行配置，可串联子任务和空间技能；不是每个示例都会启动该运行时。进阶 RoboCasa 配置另接视觉/JSON 模型及 XR-1 服务，不能用离线示例推断真实系统完成率。

## 流程总览

```mermaid
flowchart LR
  A[任务与观测] --> B[规划或拆分子任务]
  B --> C[调用技能]
  C --> D[环境反馈与验收]
  D --> E[记录结果]
  D -->|需调整| B
```

## 源码运行时序图

```mermaid
sequenceDiagram
  participant E as offline.py
  participant R as SyncRuntime
  participant D as DirectPipeline
  participant S as CounterEnvironment
  E->>R: 装配默认 Agent 和直接执行管线
  R->>S: reset
  loop 至多三步
    R->>D: 传入当前观测
    D->>D: recall → plan → skill predict
    D->>S: execute 增量
    S-->>D: 新状态和任务完成标志
    D->>D: 环境未完成则用 verifier 检查，更新记忆
    D-->>R: 回合步骤结果
  end
  R-->>E: 写入 trace.jsonl 和 result.json
```

## 评测与对比

公开离线示例在计数环境完成两次增量并写入日志；它只覆盖接口和流程，不测视觉定位或控臂。项目页的 RoboTwin 双臂交接是仿真，M20 室内外导航是轨迹回放，不是在线实机闭环。64 项原子技能和 25 项组合是框架的评估覆盖声明，不是 CPU 示例跑过的任务。

## 工程实践

先跑离线配置并确认 trace.jsonl 的观测、技能与结束状态和 result.json 一致；接入仿真后才检查外部模型与技能数据对应关系。

## 局限与风险

Python 3.11、Apache-2.0。完整仿真评测需另备资产、GPU 和独立策略服务；项目文档尚未给出已发布的论文。

## 结论

先用离线计数示例检查日志，再按硬件与模型条件接入仿真。

## 关联页面

- [机器人智能体执行框架](../methods/robot-agent-harness.md)
- [智能体规划与执行反馈](../methods/agent-planning-feedback.md)
- [双臂操作](../tasks/bimanual-manipulation.md)

## 参考来源

- [一手资料与核对记录](../../sources/repos/luban.md)
- [固定源码](https://github.com/Luban-Agents/Luban/tree/77d71eedcea2007cdfffc1453f41f039f611ff87) · [中文文档](https://github.com/Luban-Agents/Luban/blob/main/docs/overview.zh-CN.md) · [项目页](https://liutong-luban-project.netlify.app/)

## 推荐继续阅读

参见 [离线入口](https://github.com/Luban-Agents/Luban/blob/77d71eedcea2007cdfffc1453f41f039f611ff87/src/luban/examples/offline.py) 和 [进阶配置](https://github.com/Luban-Agents/Luban/blob/77d71eedcea2007cdfffc1453f41f039f611ff87/docs/advanced-episode.md)。
