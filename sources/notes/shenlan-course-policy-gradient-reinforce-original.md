# Policy Gradient and REINFORCE 一手资料归档

- **原文：** [作者或项目维护方资料](http://incompleteideas.net/book/RLbook2020.pdf)
- **核对范围：** Sutton 与 Barto 2e 第 13 章，REINFORCE、有基线与 actor–critic。这里的原文范围是命名章节或文档页面，不表示已阅完整课程或教材。
- **通读：** 已完成

用回报加权 ∇log π；状态相关但不依赖所选动作的基线可在标准条件下不改变期望梯度。离策略采样需要区别行为策略与目标策略，重要性比例可能抬高方差。

对 wiki 的映射：[策略梯度与 REINFORCE](../../wiki/methods/policy-gradient-reinforce.md)。
