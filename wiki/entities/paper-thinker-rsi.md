---
type: entity
project_id: thinker-rsi
tags: [paper, robotics]
status: complete
updated: 2026-12-16
arxiv: "2612.18668"
project: https://thinkercosmos.ubtrobot.com/thinker-rsi/
summary: "分开积累可复用的任务编排经验和可用于更新底层策略的执行反馈。"
sources:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
original:
  - ../../sources/papers/thinker-rsi-arxiv-2612-18668.md
related:
  - ../concepts/recursive-self-improvement.md
  - ../methods/agentic-manipulation-policies.md
  - ../tasks/manipulation.md
---

# Thinker-RSI：可根据执行经验改进的人形机器人系统 | Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

## 一句话定义

分开积累可复用的任务编排经验和可用于更新底层策略的执行反馈。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| RSI | Recursive Self-Improvement | 利用执行经验反过来改进系统 |

## 为什么重要

仅复盘轨迹不等于更新执行体系；此方法把修改任务编排和修改底层策略拆开。

## 核心原理

S2 分解任务并审查 S1 技能给出的候选动作及预测，S0 执行获选动作，再用实测结果验证进度。Harness RSI 复用带适用条件的历史经验，更新检查与恢复策略；Policy RSI 用验证过的动作片段训练 VLA，用已执行动作与对齐的实测后续观测训练 WAM，不能把预测画面当真实标签。

```mermaid
flowchart LR
  A["S2：拆解任务、审查候选"] --> B["S1：技能提出动作与预测"]
  B --> A
  A --> C["S0：执行获选动作"]
  C --> D["实测观测与结果验证"]
  D --> E["Harness RSI：修订检索经验与检查"]
  D --> F["Policy RSI：整理数据并更新 S1 模型"]
  E --> A
  F --> B
```

## 实验与评测

| 场景与口径 | v2 报告 |
| --- | --- |
| RoboDojo 两项，每配置 20 回合（表 2） | RGB-D 预测复核 12/20，加入 Harness RSI 16/20，再加入 Policy RSI 18/20。S2 token 与调用只在成功回合统计。 |
| Walker C1 真机累计任务（表 9） | 桌面抓放 9/10；加转身与接近篮筐 9/10；加下蹲提篮并起身 7/10；加返回工作台及扫拢，完整任务仅 2/10。 |
| Cruzr S2 真机导航与工件放置（表 14） | 17/20；首次到末次开发迭代约 1,000 万→40 万 S2 token、60→7 分钟。不是 Walker C1 的结果，也不是固定预算的跨任务加速。 |

RoboColiseum、DexJoCo 与 SIMPLE 按各自协议另报。SIMPLE 表 8 的部分已发表基线由百分比换算为 k/10，并非观察了十次试验，不能当作同一批真实计数。

## 与其他工作对比

分别消融经验记录、编排修订和策略更新；保留版本、失败轨迹和留出布局，避免把一次成功当成持续改善。

## 工程实践

复核时固定基线配置与评测口径，并给关键成功指标保留原始计数。

项目页提供论文和演示，未核实 Thinker-RSI 的独立可运行源码或权重，因此不把论文流程图标成源码运行时序。

## 局限与风险

论文中的局部改进不等于全部任务都在线自主再训练，真机演示也不直接证明长周期持续进步。

## 结论

分层记录两条反馈链有助于判断改进来自经验复用、调用策略还是底层技能更新。

## 关联页面

- [递归自我改进](../concepts/recursive-self-improvement.md)
- [智能体操作策略](../methods/agentic-manipulation-policies.md)
- [机器人操作](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/thinker-rsi-arxiv-2612-18668.md)

## 推荐继续阅读

- [v2 论文 PDF](https://arxiv.org/pdf/2612.18668v2) · [官方项目页](https://thinkercosmos.ubtrobot.com/thinker-rsi/)
