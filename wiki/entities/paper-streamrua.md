---
type: entity
status: complete
project_id: paper-streamrua
updated: 2026-12-18
arxiv: 2612.26902
venue: arXiv
code: https://github.com/synsis/StreamRUA
tags: [paper, robotics, manipulation]
summary: "执行与文本生成并行，但动作入队不代表可执行：提交前检查实时物体轨迹和机器人反馈，小漂移可重绑位姿，较大变化触发重规划。"
sources:
  - ../../sources/papers/paper-streamrua.md
original:
  - ../../sources/papers/paper-streamrua.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
---

# StreamRUA：全双工流式机器人使用智能体 | Full-Duplex Streaming Robot-Use Agents

## 一句话定义

执行与文本生成并行，但动作入队不代表可执行：提交前检查实时物体轨迹和机器人反馈，小漂移可重绑位姿，较大变化触发重规划。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| SSE | Server-Sent Events | 承载模型逐行输出的流 |

## 为什么重要

机械执行速度慢于语言输出时，真正的瓶颈不只在第一条动作，更在队列会变旧。

## 核心机制与方法

```mermaid
flowchart LR
    A["视觉与本体观测"] --> B["动作行流式入队及提交前核对"]
    B --> C["执行或取消重规划"]
```

## 工程实践与评测

团队：上海交通大学、中关村学院。论文报告扫描后首动作 290.9 ms（无思考配置）；LIBERO-PRO 80 项成功率 63.8%，标准 LIBERO 62.5%，RoboSuite 1.5 为 92.0%。

## 局限与对比边界

所有主要评测在仿真，首动作时间排除了扫描，不是真机传感到执行的端到端时延。

## 仿真代码时序

已静态核对 [LIBERO 评价入口](https://github.com/synsis/StreamRUA/blob/b91c3b271a584b92cc2d320e1bdb05e50086ec64/scripts/run_libero_eval.py)。未运行。

```mermaid
sequenceDiagram
    participant E as LIBERO runner
    participant P as Stream provider
    participant B as StreamRUABrain
    participant X as LiberoRealtimeExecutor
    E->>B: 初始化观测环与提交检查
    P-->>B: 流式返回候选动作行
    B->>B: 检查最新观测与证据
    B->>X: 发送获准的动作
    X-->>B: 返回仿真执行反馈
```
## 关联

- [相关方法](../methods/agentic-manipulation-policies.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-streamrua.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 仓库用于静态核对。
