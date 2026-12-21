---
type: entity
project_id: rac-nav
arxiv: "2612.28726"
project: https://rac-nav.github.io/
code: https://github.com/SII-ESILab/RAC-Nav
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

官方实现由评测器向视觉语言代理传观测；代理给 1–3 个航点，缓冲器锚定到世界坐标，按剩余时间异步续填。每 100 ms 本地策略给候选轨迹，防护器可通过、换候选、使用 DWA 或保持停车。停车触发新指令世代，防止迟到的旧前进指令覆盖停车。

```mermaid
sequenceDiagram
  participant E as 评测器
  participant A as 上层代理
  participant B as 航点缓冲
  participant G as 本地策略与防护
  E->>A: RGB-D 与任务线索
  A->>B: 航点替换或追加
  loop 每 100 毫秒
    B->>G: 当前航点
    E->>G: 最新观测与候选所需状态
    G->>E: 通过、换候选、回退或等待
  end
```

## 评测与对比

32 个场景、269 条路线、1,614 个回合。摘要的阻塞执行中，模型暂停仿真为 17.2%，实时为 6.3%；加入防护与异步缓存后实时 32.8%。这些是配对设置的仿真汇总，不是真机统计。

补充表 S8：严格零接触口径中实时 Async + Guard 的 PointGoal 与 VLN Strict-SafeSR 分别 18.8%、15.6%。表 4 合起来的 SafeSR 32.8%，分母为 64，不能理解成三分之一完全零接触。

## 工程实践

先同条件对比暂停和不暂停，再记录目标到达、接触和遵规；真机限速和验证不得由仿真百分比代替。

## 局限与风险

人群轨迹按时间重放，不会因机器人动作改变；SafeSR 会容许被动接触，Strict-SafeSR 才要求零接触。Go2 和 G1 是受监督实物演示，不能外推为真实人群的安全保证。未运行源码或仿真。

## 结论

等待远程指令时行人不会静止。暂停仿真等回复可能高估实际安全到达率。 先同条件对比暂停和不暂停，再记录目标到达、接触和遵规；真机限速和验证不得由仿真百分比代替。

## 关联页面

- [机器人仿真场景生成](../methods/robot-simulation-scene-generation.md)：区分场景设计、仿真评测和独立实物验证。
- [机器人视觉感知流程](../methods/robot-visual-perception.md)：区分模型可观察量、参考坐标和仿真真值。

## 参考来源

- [论文原文](https://arxiv.org/abs/2612.28726v1)
- [官方 MIT 源码与评测文档](https://github.com/SII-ESILab/RAC-Nav)
- [RAC-NavBench v1.0 数据](https://huggingface.co/datasets/SII-ESILab/RAC-NavBench)
- [一手材料核对记录](../../sources/papers/rac-nav-arxiv-2612-28726.md)

## 推荐继续阅读

- [任务与场景的复现边界](../methods/robot-simulation-scene-generation.md)
