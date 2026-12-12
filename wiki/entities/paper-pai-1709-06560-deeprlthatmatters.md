---
type: entity
tags: [curated-index, physical-ai, awesome-physical-ai, paper, paper]
status: complete
updated: 2026-12-12
arxiv: "1709.06560"
summary: "作者逐项控制奖励缩放、网络、随机种子和实现，而不是把算法报告的峰值分数视作可直接比较的结果。图 3 的奖励尺度效果与归一化设置相关，须做成对消融。"
related:
  - ../methods/policy-optimization.md
  - ../methods/ai-benchmark-evaluation.md
  - ../overview/awesome-physical-ai-technology-map.md
  - ../concepts/sim2real.md
sources:
  - ../../sources/papers/primary_pai_1709_06560.md
  - ../../sources/papers/pai_awesome_1709_06560_deep-rl-that-matters.md
  - ../../sources/repos/awesome-physical-ai-union-catalog.md
  - ../../sources/repos/awesome-physical-ai-natnew.md
  - ../../sources/repos/awesome-physical-ai-aichr.md
original:
  - ../../sources/papers/primary_pai_1709_06560.md
---

# Deep RL That Matters · Deep Reinforcement Learning That Matters：深度强化学习的复现与评估

## 一句话定义

作者逐项控制奖励缩放、网络、随机种子和实现，而不是把算法报告的峰值分数视作可直接比较的结果。图 3 的奖励尺度效果与归一化设置相关，须做成对消融。

## 英文缩写速查

| 缩写或术语 | 含义 |
|---|---|
| TRPO | Trust Region Policy Optimization，信赖域策略优化 |
| PPO | Proximal Policy Optimization，近端策略优化 |

## 为什么重要

相同算法在不同种子和评测口径下可能给出不一致排名，基线实现亦是实验变量。

## 流程总览

```mermaid
flowchart TD
  A["问题：深度 RL 结果难复现、难判断提升是否有意义"] --> B["研究设计：聚焦连续控制中的策略梯度（PG）方法<br/>OpenAI Baselines 的 ACKTR / PPO / DDPG / TRPO<br/>MuJoCo：Hopper-v1、HalfCheetah-v1（训练 2M 样本）"]
  B --> C["外在因素（Experimental Analysis）<br/>超参数：网络结构、激活函数、Reward Scale<br/>代码库 Codebases"]
  B --> D["内在因素<br/>随机种子与平均试验次数 Random Seeds<br/>环境特性 Environments"]
  C --> E["Reporting Evaluation Metrics<br/>平均回报 / 置信区间 / bootstrap<br/>2-sample t-test / Kolmogorov-Smirnov / 显著性检验"]
  D --> E
  E --> F["Discussion and Conclusion<br/>可复现性建议：超参数、多种子、显著性检验"]
```

图依据：Experimental Analysis、图 3 和图 5、表 3 与附录。这是论文方法图，不是源码运行时序图。

## 评测与指标

图 5 用同一套 TRPO 比较不同种子组，结果仍可明显不同；表 3 中的 10,000 次 bootstrap 是对已有数据的重采样，不是额外训练了 10,000 个智能体。

## 工程实践

固定环境和终止约定，公开每个种子的训练曲线，报告置信区间；不要从一次幸运种子或最佳时间截面得出算法排名。

## 局限与复现状态

论文使用当时的软件与 MuJoCo 基准，不能把旧结果与不同版本直接合并。论文列出作者短链 git.io/vFHnf；未将其当作已核对的固定源码。

## 与其他工作对比

这项实证研究比较实现、种子和评估差异，不是提出新的 RL 更新规则。

## 结论

报告配置、环境版本、种子和不确定度，不能只给最高回报曲线。

## 关联页面

- [Policy Optimization](../methods/policy-optimization.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
- [Awesome Physical AI 技术地图](../overview/awesome-physical-ai-technology-map.md)
- [Sim2Real](../concepts/sim2real.md)

## 参考来源

- [固定版本原文（PDF）](https://arxiv.org/pdf/1709.06560v3)
- [原文核对记录](../../sources/papers/primary_pai_1709_06560.md)
- [pai_awesome_1709_06560_deep-rl-that-matters.md](../../sources/papers/pai_awesome_1709_06560_deep-rl-that-matters.md)
- [awesome-physical-ai-union-catalog.md](../../sources/repos/awesome-physical-ai-union-catalog.md)
- [awesome-physical-ai-natnew.md](../../sources/repos/awesome-physical-ai-natnew.md)
- [awesome-physical-ai-aichr.md](../../sources/repos/awesome-physical-ai-aichr.md)

## 推荐继续阅读

- [原文摘要及版本记录](https://arxiv.org/abs/1709.06560v3)
- [Policy Optimization](../methods/policy-optimization.md)
- [AI Model and Agent Benchmark Evaluation · AI 模型与智能体基准评测](../methods/ai-benchmark-evaluation.md)
