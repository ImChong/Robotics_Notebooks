# Off-dynamics reinforcement learning: training for transfer with domain classifiers

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [35/44]）

- **标题：** Off-dynamics reinforcement learning: training for transfer with domain classifiers
- **类型：** paper
- **出处：** ICLR 2021
- **章节：** 残差学习（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2006.13916>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 训练分类器判断仿真轨迹在真机上的可信度，无需显式目标动力学模型即可面向迁移训练。
- **沉淀到 wiki：** [`wiki/entities/paper-eysenbach-off-dynamics-rl.md`](../../wiki/entities/paper-eysenbach-off-dynamics-rl.md)

## 核心摘录（归纳）

- 文内真机微调/离策略迁移代表之一。
- domain classifier 作为辅助信号 shaping 策略学习。

## 对 wiki 的映射

- [paper-eysenbach-off-dynamics-rl](../../wiki/entities/paper-eysenbach-off-dynamics-rl.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2006.13916v2>
- **核对范围：** §4–7、算法和附录：条件密度比、源动态支持、模拟控制实验。
- **通读：** 已完成

DARC 用含下一状态与不含下一状态的域分类器之对数几率差抵消状态–动作边际；这估计条件转移比，不是在真机重新学习整套动力学。

工程边界：应同时跟踪两分类器在小规模目标数据上的校准，特别是源环境从未出现目标转移时；软 Q 奖励修正不等于改变真机物理。

[对应节点](../../wiki/entities/paper-eysenbach-off-dynamics-rl.md)。
