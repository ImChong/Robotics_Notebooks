# Markov and Partially Observable Markov Decision Processes 一手资料归档

- **原文：** [作者或项目维护方资料](https://people.csail.mit.edu/lpk/papers/aij98-pomdp.pdf)
- **核对范围：** Kaelbling、Littman、Cassandra 原文 §2 与 §3 全章，核对完全可观测状态、转移与观测核、后验更新、充分统计量和 belief MDP；不将其余求解算法与证明计入本概念的阅读范围。
- **通读：** 已完成

MDP 要求状态给足决策信息；POMDP 中策略不能直接看见真实状态，可使用观测历史或 belief。把 RGB 命名成 state 不会自动恢复马尔可夫性。

对 wiki 的映射：[马尔可夫与部分可观测决策过程](../../wiki/concepts/mdp-pomdp.md)。

## 全文复核

可复查的更新规则是先按当前动作传播状态分布，再乘新观测在候选状态下的似然，并作归一化。只记最可能状态会丢掉可影响探测策略的置信信息。
