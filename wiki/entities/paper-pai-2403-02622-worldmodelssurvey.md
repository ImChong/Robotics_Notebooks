---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2403.02622"
summary: "把驾驶世界模型按场景生成、动态预测和决策使用来组织，而不把生成视频等同于可用于驾驶规划的环境模型。"
related:
  - ../methods/generative-world-models.md
  - ../methods/robot-simulation-scene-generation.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2403-02622.md
sources:
  - ../../sources/papers/pai-audit-2403-02622.md
  - ../../sources/papers/pai_awesome_2403_02622_world-models-survey.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 自动驾驶世界模型综述 | World Models for Autonomous Driving: An Initial Survey

## 一句话定义

把驾驶世界模型按场景生成、动态预测和决策使用来组织，而不把生成视频等同于可用于驾驶规划的环境模型。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RSSM | Recurrent State-Space Model | 隐状态递推动态模型 |
| MPC | Model Predictive Control | 滚动预测后重规划 |
| AV | Autonomous Vehicle | 自动驾驶车辆 |

## 为什么重要

生成式场景供数据扩充或模拟，潜模型可服务决策；前者的清晰画面不能替代后者需要的状态与可控转移。

## 核心机制（归纳）

原文先梳理 World Models、PlaNet、Dreamer 等潜动力学，再比较驾驶场景生成、可控视角或动作条件视频、未来占用预测及闭环决策。Table I 将不同表示族和应用放在同一张索引。

## 流程总览

```mermaid
flowchart LR
  A["用传感器序列构建状态"]
  B["预测条件化未来"]
  C["形成模拟或规划接口"]
  D["分别检查预测和闭环行为"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Yanchen Guan、Haicheng Liao、Zhenning Li 等 |
| arXiv | 2403.02622 |
| 原文 | [核对版本](https://arxiv.org/pdf/2403.02622v3) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

综述归纳各论文使用的图像、占用与驾驶任务指标，不是对同一数据重跑；应分别核查视觉真实性、动作条件一致性和闭环行为。

## 与其他工作对比

生成式场景供数据扩充或模拟，潜模型可服务决策；前者的清晰画面不能替代后者需要的状态与可控转移。

## 工程实践

在同一线路保留机器人/车体动作、传感器轨迹、生成结果与碰撞事件。只在输入可比且闭环协议、仿真 reset 等定义一致时比较结果。

## 结论

把驾驶世界模型按场景生成、动态预测和决策使用来组织，而不把生成视频等同于可用于驾驶规划的环境模型。

- 复现时落实输入与协议：在同一线路保留机器人/车体动作、传感器轨迹、生成结果与碰撞事件。只在输入可比且闭环协议、仿真 reset 等定义一致时比较结果。
- 对外引用分清证据口径：综述归纳各论文使用的图像、占用与驾驶任务指标，不是对同一数据重跑；应分别核查视觉真实性、动作条件一致性和闭环行为。
- 不外推超出原文的结论：长期时序一致性、数据与稀有场景覆盖、可信评估、安全和解释仍是开放问题，文献索引不构成上路证据。

## 局限与风险

长期时序一致性、数据与稀有场景覆盖、可信评估、安全和解释仍是开放问题，文献索引不构成上路证据。

## 关联页面

- [方法入口](../methods/generative-world-models.md)
- [任务或方法入口](../methods/robot-simulation-scene-generation.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2403-02622.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2403_02622_world-models-survey.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://arxiv.org/pdf/2403.02622v3)
