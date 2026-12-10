---
type: entity
title: "GEN-1.6：加速具身基础模型预训练"
project_id: generalist-gen16
project: https://generalistai.com/blog/gen-1.6
status: complete
updated: 2026-12-09
tags: [company, embodied-foundation-model, pretraining, scaling, in-context-learning]
summary: "Generalist 官方发布称 GEN-1.6 用更少预训练算力降低动作预测误差并提升多模态记忆，早期伙伴可访问。"
original: ../../sources/blogs/generalist_gen16_pretraining.md
sources:
  - ../../sources/blogs/generalist_gen16_pretraining.md
related:
  - ./generalist-ai-robotics.md
  - ./generalist-gen15-one-shot.md
  - ../concepts/embodied-scaling-laws.md
  - ../concepts/robot-in-context-learning.md
  - ../methods/imitation-learning.md
  - ../tasks/manipulation.md
---

# GEN-1.6：加速具身基础模型预训练 | GEN-1.6: Accelerating Pretraining

## 一句话定义

GEN-1.6 是 [Generalist](./generalist-ai-robotics.md) 在 2026 年 12 月发布的具身基座模型系列，重点是提高预训练算力效率，以及改善动作预测与长上下文记忆。

## 英文缩写速查

| 缩写 | 英文全称 | 含义 |
|---|---|---|
| ICL | In-Context Learning | 把示范作为上下文，而不更新权重 |
| API | Application Programming Interface | 公告给出候补名单，未表示已全面开放 |

## 为什么重要

对[具身规模定律](../concepts/embodied-scaling-laws.md)来说，降低达到给定能力所需的预训练算力，比单纯扩大预算更有利于反复实验。这里的证据是厂商预训练对照，不是部署速度。

## 核心机制与流程

Generalist 称改进了预训练算法与架构，但未公布具体配方。图示只梳理公告的训练与核对链路，不是源码时序。

```mermaid
flowchart LR
    A["大规模物理交互经验"] --> B["改进预训练算法与架构"]
    B --> C["从零训练 GEN-1.6 基座"]
    C --> D["留出集下一动作预测"]
    C --> E["长上下文回忆与一次示范"]
    C --> F["早期伙伴访问"]
```

## 实验与评测

| 公告所报 | 可支持的结论与边界 |
|---|---|
| 算力为 GEN-1.5 的 1.4%（约 71 倍效率），一天对八个月 | 预训练比较；没有硬件配置或完整算力核算，不是推理加速 |
| 未见物理任务平均预测误差降低 15% | 不是闭环任务成功率；图 1 固定验证集另有数值，不与正文平均值合并 |
| 多模态记忆 3.2 倍；长上下文回忆 99% 对此前模型 20% | 前者度量定义未公开；后者是大海捞针式回忆测试，不是长程物理任务成功率 |
| 仍能一次示范学习 | 公告未给完整的真机新任务复测表，不能沿用旧版成功率 |

## 源码运行时序图

**不适用**：该节点对应公司/硬件平台、商业系统、课程大纲、综述文章或基准平台实体，未归档并审计可独立运行的核心源码入口。

## 工程实践

选型时分开比预训练算力、端侧延迟、上下文成本和真机任务通过率。与 [机器人上下文学习](../concepts/robot-in-context-learning.md) 对照时，记录示范长度、是否更新权重和任务是否跨场景。

## 局限与风险

官方短文没有公开完整评测协议、硬件与数据明细、模型权重或可运行训练代码。页面报告早期伙伴访问与 API 候补，不等同开源或可独立复现。本次未运行模型。

## 关联页面

- [Generalist AI 公司路线](./generalist-ai-robotics.md)
- [GEN-1.5 一次示范学习](./generalist-gen15-one-shot.md)
- [具身规模定律](../concepts/embodied-scaling-laws.md)
- [机器人上下文学习](../concepts/robot-in-context-learning.md)
- [模仿学习](../methods/imitation-learning.md) · [机器人操作](../tasks/manipulation.md)

## 参考来源

- [官方原文归档](../../sources/blogs/generalist_gen16_pretraining.md)
- [Generalist 发布页与图 1](https://generalistai.com/blog/gen-1.6)

## 推荐继续阅读

- [GEN-1.5 官方长文](https://generalistai.com/blog/gen-1.5)：本文比较对象，包含不同类型的示范适应实验。
