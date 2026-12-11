---
type: entity
project_id: reward-tilted-noise
tags: [paper, reinforcement-learning, flow-matching, pi0.5, mit]
status: complete
updated: 2026-12-10
arxiv: "2612.03730"
summary: "冻结生成式策略，在输入噪声空间学习观测条件分布；训练由动作价值评分，部署每段只调用一次生成器。"
original: ../../sources/papers/reward_tilted_noise_arxiv_2612_03730.md
sources:
  - ../../sources/papers/reward_tilted_noise_arxiv_2612_03730.md
related:
  - ../methods/residual-policy-learning.md
  - ../methods/value-based-reinforcement-learning.md
  - ../methods/action-chunking.md
---

# RTN：用奖励倾斜噪声适配生成式机器人策略 | Reward-Tilted Noise for Generative Robot Policies

## 一句话定义

冻结生成策略，通过动作价值反馈学习该策略应该采样哪种起始噪声，而不是再训练动作生成器。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
| --- | --- | --- |
| RTN | Reward-Tilted Noise | 按预测回报倾斜生成策略的噪声分布 |
| IQL | Implicit Q-Learning | 训练动作空间价值估计的离策略方法 |
| KL | Kullback–Leibler divergence | 约束学习到的噪声分布偏离原先验的程度 |

## 为什么重要

基座往往已经能产生成功的动作，只是按原噪声分布不常出现。RTN 适合只能前向访问生成器、而经验数据未保存潜在噪声的情况。

| 项目 | 信息 |
| --- | --- |
| 机构 | 阿姆斯特丹大学（University of Amsterdam）、麻省理工学院（MIT） |
| 测试基座 | RLinf 发布、分别针对 MetaWorld 与 LIBERO 监督微调的冻结 π0.5 |

## 核心机制与流程

训练时，动作 critic 从执行转移和可用的离线转移学习，不需要知道转移对应哪一个噪声样本。对同一观测的多候选，以生成动作的价值构造奖励倾斜目标；观测条件对角高斯用 score-function 更新与 KL 正则逼近该目标，不对生成器或 critic 反传。候选可缓存复用，但只执行其中一条并取得真实环境转移。部署时取均值或按缩小后的方差采样，只做一次 actor 前向与一次生成器调用，后者内部仍可有多步积分。

```mermaid
flowchart LR
    S["观测与任务"] --> N["条件高斯噪声 actor"]
    N --> G["冻结的动作生成器"]
    G --> C["训练候选动作与缓存"]
    C --> Q["动作 critic 评分"]
    E["已执行转移与可选离线转移"] --> Q
    Q --> U["收益加权更新和 KL 约束"]
    U --> N
    G --> X["部署仅解码一次动作段"]
```

## 工程实践与局限

复现实验需固定动作段、同一基座、样本预算、离线占比和种子；报告采样噪声缩放与候选生成耗时。论文一次噪声缩放扫参显示，MetaWorld 逐任务 actor 从均值或弱噪声退化到完整方差时明显下降，部署噪声不能默认照搬训练分布。critic 评分偏差、冻结生成器覆盖不足与高斯表达受限都可能限制收益。

**源码运行时序图：不适用。** 尚未核实论文实现仓或检查点，流程图为论文方法而非可运行代码。

### 源码运行时序图

**不适用**：经核查论文/项目页与关联 `sources/` 归档，本项目未公开可运行的官方源码仓库或仅处于算法/基准描述阶段。

## 评测与对比

| 设定 | 冻结 π0.5 | DSRL-SAC | RTN |
| --- | ---: | ---: | ---: |
| MetaWorld 50 项逐任务 actor，5 个训练种子 | 55.3% | 65.7% | 67.6% |
| MetaWorld 50 项共享 actor，3 个训练种子 | 55.3% | 60.7% | 60.0% |
| LIBERO-10 共享 actor，1 次训练 | 42.6% | 45.2% | 46.8% |

MetaWorld 逐任务训练的 RTN critic 混入专家转移，DSRL-SAC 只用在线转移；不等同纯算法同数据对比。无专家的三种子消融里，逐任务 RTN 采样均值为 65.2%，和主表不是同一统计。LIBERO-10 两者都只用在线数据，评估任务每项 50 个初始状态；均是仿真。

## 结论

训练噪声是低侵入的策略适配，但共享 actor 和强基线之间的提升有限。

- 在相同数据条件下比较冻结基座与适配器。
- 明确区分多候选训练成本和一次解码的部署成本。
- 不把单种子 LIBERO-10 的小幅优势视为真机证据。

## 局限

- **主要边界：** 方法在极端未见分布、算力/传感硬件约束及跨本体迁移场景下仍存在性能退化风险，实际部署前需进行充分验证。

## 关联页面

- [残差策略学习](../methods/residual-policy-learning.md) · [基于价值的强化学习](../methods/value-based-reinforcement-learning.md) · [动作分块](../methods/action-chunking.md)

## 参考来源

- [RTN 论文归档](../../sources/papers/reward_tilted_noise_arxiv_2612_03730.md)

## 推荐继续阅读

- [论文含补充](https://arxiv.org/html/2612.03730v1)
