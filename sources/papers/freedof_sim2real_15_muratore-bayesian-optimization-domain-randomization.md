# Data-efficient domain randomization with Bayesian optimization

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [15/44]）

- **标题：** Data-efficient domain randomization with Bayesian optimization
- **类型：** paper
- **出处：** arXiv 2020
- **章节：** 域随机化（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2003.02471>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 用贝叶斯优化调 DR 分布，只需成功率等稀疏表现信号，无需逐时刻轨迹对齐。
- **沉淀到 wiki：** [`wiki/entities/paper-muratore-bayesian-optimization-domain-randomization.md`](../../wiki/entities/paper-muratore-bayesian-optimization-domain-randomization.md)

## 核心摘录（归纳）

- 降低真机数据代价的 DR 调参路线。
- BO 搜索随机化超参，以任务表现作为黑盒目标。

## 对 wiki 的映射

- [paper-muratore-bayesian-optimization-domain-randomization](../../wiki/entities/paper-muratore-bayesian-optimization-domain-randomization.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2003.02471v4>
- **核对范围：** §III–VI、算法 1、真实平台图及超参数附录。
- **通读：** 已完成

BayRn 以随机化分布参数为贝叶斯优化输入，以该分布内仿真训练所得策略的真机累计回报为观测；在 Furuta 摆和 Barrett WAM 接球验证，不需要逐时刻真机轨迹对齐。

工程边界：要分别计算每个候选在仿真内训练的开销和贝叶斯优化外环的真实评估成本；实机随机种子和安全停止条件应固定。

[对应节点](../../wiki/entities/paper-muratore-bayesian-optimization-domain-randomization.md)。
