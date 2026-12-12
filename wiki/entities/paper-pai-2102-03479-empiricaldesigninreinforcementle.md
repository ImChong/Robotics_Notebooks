---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper]
status: complete
updated: 2026-12-12
arxiv: "2304.01315"
summary: "明确性能假设后再选择对照、评价指标、训练预算和统计单位，避免把一次系统演示当成算法因果证据。"
related:
  - ../methods/reinforcement-learning.md
  - ../methods/policy-optimization.md
  - ../entities/awesome-physical-ai-natnew.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../methods/vla.md
  - ../concepts/sim2real.md
original:
  - ../../sources/papers/pai-audit-2304-01315.md
sources:
  - ../../sources/papers/pai-audit-2304-01315.md
  - ../../sources/papers/pai_awesome_2102_03479_empirical-design-in-reinforcement-le.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
---

# 强化学习的经验实验设计 | Empirical Design in Reinforcement Learning

## 一句话定义

明确性能假设后再选择对照、评价指标、训练预算和统计单位，避免把一次系统演示当成算法因果证据。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|---|---|---|
| RL | Reinforcement Learning | 交互式强化学习 |
| CI | Confidence Interval | 估计不确定性的置信区间 |
| AUC | Area Under the Curve | 学习曲线下面积 |

## 为什么重要

与仅汇报最高奖励或最佳种子的做法相比，这种协议能暴露调参偏差和跨任务聚合的脆弱性。

## 核心机制（归纳）

作者把训练中的在线曲线、冻住策略后的独立评估和模型选择区分开。跨环境用尺度兼容的统计聚合；训练种子对应独立实验重复，同一训练种子下的多条回放不是额外的独立训练。

## 流程总览

```mermaid
flowchart LR
  A["写可证伪假设"]
  B["统一训练与调参预算"]
  C["按独立种子测量"]
  D["分任务汇报效应和区间"]
  A --> B --> C --> D
```

## 核心信息

| 字段 | 内容 |
|---|---|
| 作者 | Andrew Patterson、Samuel Neumann、Martha White、Adam White |
| arXiv | 2304.01315 |
| 原文 | [核对版本](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf) |
| 策展入口 | [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md) |

## 评测与指标

这是方法学论文；作者通过统计与实证例子说明性能变化、稳定性和调参的影响，并不提供机器人成功率榜单。

## 与其他工作对比

与仅汇报最高奖励或最佳种子的做法相比，这种协议能暴露调参偏差和跨任务聚合的脆弱性。

## 工程实践

预先固定环境版本、总交互步数、评估采样时间和随机种子；同一预先指定调参预算公平比较；保留每种子的原始学习曲线，给出效应量和不确定性，不从最终测试追选最佳超参数。

## 结论

明确性能假设后再选择对照、评价指标、训练预算和统计单位，避免把一次系统演示当成算法因果证据。

- 复现时落实输入与协议：预先固定环境版本、总交互步数、评估采样时间和随机种子；同一预先指定调参预算公平比较；保留每种子的原始学习曲线，给出效应量和不确定性，不从最终测试追选最佳超参数。
- 对外引用分清证据口径：这是方法学论文；作者通过统计与实证例子说明性能变化、稳定性和调参的影响，并不提供机器人成功率榜单。
- 不外推超出原文的结论：置信区间依赖采样与测量假设；少量种子和高方差任务可能不足以支持稳定排名。多任务平均可以掩盖某些任务退化。

## 局限与风险

置信区间依赖采样与测量假设；少量种子和高方差任务可能不足以支持稳定排名。多任务平均可以掩盖某些任务退化。

## 关联页面

- [方法入口](../methods/reinforcement-learning.md)
- [任务或方法入口](../methods/policy-optimization.md)
- [Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)

## 参考来源

- [原文核对归档](../../sources/papers/pai-audit-2304-01315.md)
- [原策展索引归档](../../sources/papers/pai_awesome_2102_03479_empirical-design-in-reinforcement-le.md)，仅保留索引来源。

## 推荐继续阅读

- [核对版本全文](https://jmlr.org/papers/volume25/23-0183/23-0183.pdf)
