# Q-Learning: Off-Policy Temporal Difference Control 一手资料归档

- **原文：** [作者或项目维护方资料](https://www.gatsby.ucl.ac.uk/~dayan/papers/cjch.pdf)
- **核对范围：** Watkins 与 Dayan 原文 Machine Learning 8:279–292，§§1–4 和附录 ARP、Lemma A/B.1–B.4；核对更新式、安全吸收条件与收敛证明。
- **通读：** 已完成

表格更新以 r+gamma max Q 为目标，不要求行为策略执行这个 argmax；与 SARSA 使用真正采样的下一动作不同。

对 wiki 的映射：[Q-learning：离策时序差分](../../wiki/methods/q-learning.md)。

## 全文复核

有限表格状态动作、奖励有界、反复采样且每组步长满足和发散/平方和收敛时给出收敛论证；不折扣时原文仅扩展到最终吸收的情况。证明用 action-replay process 不等于实际训练的经验回放。
