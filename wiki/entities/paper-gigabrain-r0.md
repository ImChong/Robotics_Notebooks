---
type: entity
status: complete
project_id: paper-gigabrain-r0
updated: 2026-12-18
arxiv: 2612.26856
venue: arXiv
tags: [paper, robotics, manipulation]
summary: "离线联合训练动作与进度先验；线上冻结 VLA 和进度分支，更新小型 actor-critic，固定监督模型负责结果判定、场景复位和异常处理。"
sources:
  - ../../sources/papers/paper-gigabrain-r0.md
original:
  - ../../sources/papers/paper-gigabrain-r0.md
related:
  - ../methods/agentic-manipulation-policies.md
  - ../methods/agent-planning-feedback.md
  - ../tasks/manipulation.md
---

# GigaBrain-R0：精细操作的在线强化学习 | Recursive Self-Improvement-Empowered Online RL for Precise Robotic Manipulation

## 一句话定义

离线联合训练动作与进度先验；线上冻结 VLA 和进度分支，更新小型 actor-critic，固定监督模型负责结果判定、场景复位和异常处理。

## 英文缩写速查

| 缩写 | 含义 | 阅读提示 |
| --- | --- | --- |
| RTC | 实时动作分块 | 让已承诺执行的动作与后续推理衔接 |

## 为什么重要

用训练期样本效率、最终策略和监督器负担三个口径评估在线学习。

## 核心机制与方法

```mermaid
flowchart LR
    A["动作与进度离线先验"] --> B["冻结主干并在线更新轻量控制头"]
    B --> C["执行与监督反馈"]
```

## 工程实践与评测

团队：GigaBrain Team。五项精细操作，表 1 最终策略按任务等权平均 98.0%，RL Token 90.0%、DSRL 86.0%；训练期间首次连续十次成功出现在第 27–49 回合。

## 局限与对比边界

最终策略对比与训练期连续成功窗口不同；固定监督模型不是被递归更新的对象。论文列出的训练代码当期仍待发布。


## 关联

- [相关方法](../methods/agentic-manipulation-policies.md) · [操作任务](../tasks/manipulation.md)

## 参考来源

- [一手资料归档](../../sources/papers/paper-gigabrain-r0.md)

## 结论与继续阅读

优先在原文对照方法图、主结果表和对应实验条件。 本条未验证可运行实现。
