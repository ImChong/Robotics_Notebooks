---
type: entity
status: complete
project_id: paper-etherwm
updated: 2026-12-18
arxiv: 2612.26939
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "冻结 33B MiniMax-H3 视频主干，独立 Motion Tower 预测潜状态变化，用可学强度修正去噪；短期参考和长期归档跨块维持一致性。"
sources:
  - ../../sources/papers/paper-etherwm.md
original:
  - ../../sources/papers/paper-etherwm.md
related:
  - ../methods/diffusion-policy.md
  - ../methods/generative-world-models.md
  - ../tasks/manipulation.md
---

# EtherWM：分钟级机器人视频世界模型 | Large Video Models for Minute-Long Robot World Modeling

## 一句话定义

冻结 33B MiniMax-H3 视频主干，独立 Motion Tower 预测潜状态变化，用可学强度修正去噪；短期参考和长期归档跨块维持一致性。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| PSNR | 峰值信噪比 | 像素质量指标，不是机器人达成率 |

## 为什么重要

分钟级画面质量和候选轨迹排序需要两种独立的评测。

## 核心机制与方法

```mermaid
flowchart LR
    A["视频历史、轨迹与记忆"] --> B["预测潜状态并修正去噪"]
    B --> C["未来视频或候选轨迹排序"]
```

## 工程实践与评测

团队：清华大学、华中科技大学等（Shiqin Nie、Junyu Wu 等）。200 个留出 DROID 与 AgiBot 回合在最后 90–110 秒 PSNR 20.2 对 MiniWorld 17.6 dB。Franka 同一 π0.5 候选轨迹重排：放布 12/20 对 7/20；清桌 14/24 对 8/24。

## 局限与对比边界

画质评测不等同控制；真机由下游策略执行候选动作，EtherWM 用于排序。


## 关联

- [相关方法](../methods/diffusion-policy.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-etherwm.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
