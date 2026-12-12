# Learning deployable locomotion control via differentiable simulation

- **核对范围：** [arXiv 2404.02887v2 PDF](https://arxiv.org/pdf/2404.02887v2)，共 20 页；核对正文 §1–6、表 1、相关图以及附录的接触模型、耗时和观测。
- **通读：** 已完成

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [41/44]）

- **标题：** Learning deployable locomotion control via differentiable simulation
- **类型：** paper
- **出处：** CoRL 2025
- **章节：** 可微仿真（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2404.02887>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 可微接触模型突破腿足部署瓶颈，首个完全在可微仿真中训练并零样本上真机的腿足 locomotion。
- **沉淀到 wiki：** [`wiki/entities/paper-schwarke-differentiable-simulation-locomotion-corl.md`](../../wiki/entities/paper-schwarke-differentiable-simulation-locomotion-corl.md)

## 核心摘录（归纳）

- 文内可微仿真横切工具代表；腿足此前卡在接触梯度。
- 兼顾梯度信息量与物理保真的接触模型 + 端到端策略优化。

## 对 wiki 的映射

- [paper-schwarke-differentiable-simulation-locomotion-corl](../../wiki/entities/paper-schwarke-differentiable-simulation-locomotion-corl.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 复核补记 · 2026-12-12

- 表 1 硬接触评估中，软接触训练的策略回报 325±250、时长 1.58±1.15 s；平滑接触训练为 2255±99、9.73±0.25 s，是真机前的模型对照。
- 作者将可微仿真训练策略转到 ANYmal D；SHAC 的样本利用率与更贵的单迭代时间要分别比较，简单 PD 驱动模型也不保证高精度机型迁移。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-schwarke-differentiable-simulation-locomotion-corl.md)。
