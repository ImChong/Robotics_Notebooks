---
type: entity
project_id: rac-nav
arxiv: "2612.28726"
project: https://rac-nav.github.io/
tags: [paper, robotics, simulation]
status: complete
updated: 2026-12-21
summary: "把到达、避人、守规则分开，用异步上层加本地预测防护评测动态人群中的导航。"
original: ../../sources/papers/rac-nav-arxiv-2612-28726.md
sources:
  - ../../sources/papers/rac-nav-arxiv-2612-28726.md
related:
  - ../methods/robot-simulation-scene-generation.md
  - ../methods/robot-visual-perception.md
---

# RAC-Nav：拥挤环境中的社交导航评测 / RAC-Nav: Benchmarking and Improving Social Robot Navigation in Dynamic Human Environments

## 一句话定义

把到达、避人、守规则分开，用异步上层加本地预测防护评测动态人群中的导航。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RAC | Reach Avoid Comply | 到达、避让与遵规 |
| VLN | Vision-and-Language Navigation | 视觉语言导航 |
| LLM | Large Language Model | 低频高层规划 |

## 为什么重要

等待远程指令时行人不会静止。暂停仿真等回复可能高估实际安全到达率。

## 核心机制

上层异步给航点，本地层以 10 Hz 监管候选轨迹；区分导航到达率与没有机器人主动接触的安全到达率。

```mermaid
flowchart LR
  A["三档动态人群"] --> B["异步高层航点"]
  B --> C["十赫兹本地防护"] --> D["到达避人守规分开计量"]
```

## 评测与对比

32 个场景、269 条路线、1,614 个回合。摘要的阻塞执行中，模型暂停仿真为 17.2%，实时为 6.3%；加入防护与异步缓存后实时 32.8%。这些是配对设置的仿真汇总，不是真机统计。

## 工程实践

先同条件对比暂停和不暂停，再记录目标到达、接触和遵规；真机限速和验证不得由仿真百分比代替。

## 局限与风险

官方全文与作者项目页未能读到；未核对 40 页全文、补充章节和完整硬件协议，不标满分。

## 结论

等待远程指令时行人不会静止。暂停仿真等回复可能高估实际安全到达率。 先同条件对比暂停和不暂停，再记录目标到达、接触和遵规；真机限速和验证不得由仿真百分比代替。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/abs/2612.28726v1)
- [一手材料核对记录](../../sources/papers/rac-nav-arxiv-2612-28726.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)
