---
type: entity
project_id: collaparte
tags: [paper, robotics]
status: complete
updated: 2026-12-15
arxiv: "2612.17541"
summary: "把双臂示范中的一侧固定成独立搭档，测另一侧策略究竟是在等搭档，还是照训练节拍动作。"
project: https://worv-ai.github.io/collaparte/
code: https://github.com/worv-ai/collaparte
sources:
  - ../../sources/papers/collaparte-arxiv-2612-17541.md
original:
  - ../../sources/papers/collaparte-arxiv-2612-17541.md
related:
  - ../tasks/bimanual-manipulation.md
  - ../methods/agentic-manipulation-policies.md
---

# CollaParte：协作搭档节奏偏移评测 | Benchmarking and Improving Robot Policies under Timing Shifts of Uncontrolled Partners

## 一句话定义

把双臂示范中的一侧固定成独立搭档，测另一侧策略究竟是在等搭档，还是照训练节拍动作。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ACT | Action Chunking with Transformers | 从观测预测多步动作块 |

## 为什么重要

双臂联控常让两侧共享一个动作计划，看不出其中一臂能否跟随独立搭档。

## 核心原理

搭档回放保留角色和路径，只改变停顿或速度；Fermata 把动作块越过等待边界的离开动作替成保持位姿、从损失中屏蔽，或用等待检测器门控。

```mermaid
flowchart LR
  A["双臂示范拆分"] --> B
  B["独立搭档按扰动回放"] --> C
  C["等待边界修正"] --> D
  D["统计早走与任务成功"]
```

## 源码运行时序图

以下为公开入口的静态调用路径，不是运行记录。

```mermaid
sequenceDiagram
  participant E as 入口
  participant R as 处理器
  participant O as 输出
  E->>R: evaluate.py 读取 manifest 并筛选扰动
  R->>R: Tape.load 按速度构建搭档回放
  R->>R: evaluate_episode 调用策略及等待规则
  R-->>O: 追加每回合 JSONL
```

## 评测与证据

论文表 2：单体 π0.5 在原时序下为 46.4%，搭档长暂停（8–16 秒）时降至 9.8%；hold、mask、gate 分别为 28.6%、26.6%、34.2%，使用特权等待信息的 oracle gate 为 46.4%。搭档以 0.5×、1.5× 速度运动时，原策略分别为 12.4%、39.2%；hold 在 1.5× 下反而降至 32.0%。真机 8 秒停顿条件下，保持位姿版本从 22% 到 50%。

## 与其他工作对比

对照原策略、真值等待上限和可部署干预三列，不能把真值提示的恢复率当真实上线指标。

## 工程实践

上线前单独测快慢搭档、固定停顿和不同交接物。

公开评测、训练入口；README 列[公开资产](https://huggingface.co/datasets/SeonghuJeon/collaparte-assets)与检查点下载指引，代码 Apache-2.0；外部资产各有许可。本次未运行代码。

## 局限与风险

搭档的时序变化是受控扰动，不等于任意真人伙伴；把提前动作和迟迟不动分别计数。

## 结论

策略不只需要知道做什么，还要从搭档状态判断什么时候动。

## 关联页面

- [双臂操作](../tasks/bimanual-manipulation.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)

## 参考来源

- [一手资料归档](../../sources/papers/collaparte-arxiv-2612-17541.md)

## 推荐继续阅读

- [论文正文](https://arxiv.org/html/2612.17541v1)
- [作者项目页](https://worv-ai.github.io/collaparte/)
- [代码快照](https://github.com/worv-ai/collaparte/tree/a27cc3e4fac4d8ac463cd37deab1ce9ebd0d5629)
