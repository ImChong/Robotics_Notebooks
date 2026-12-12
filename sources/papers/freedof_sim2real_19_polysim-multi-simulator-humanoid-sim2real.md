# PolySim: bridging the sim-to-real gap for humanoid control via multi-simulator dynamics randomization

- **核对范围：** [arXiv 2510.01708v3 PDF](https://arxiv.org/pdf/2510.01708v3)，共 8 页；核对§I–VI、表 I–II、图 1–7 及参考文献。
- **通读：** 已完成

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [19/44]）

- **标题：** PolySim: bridging the sim-to-real gap for humanoid control via multi-simulator dynamics randomization
- **类型：** paper
- **出处：** arXiv 2025
- **章节：** 域随机化（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2510.01708>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 并行 IsaacSim/IsaacGym/Genesis 等多引擎训练，把随机化从参数层扩到动力学结构层。
- **沉淀到 wiki：** [`wiki/entities/paper-polysim-multi-simulator-humanoid-sim2real.md`](../../wiki/entities/paper-polysim-multi-simulator-humanoid-sim2real.md)

## 核心摘录（归纳）

- 文内 52.8% 跟踪成功率提升与真机人形零样本部署案例。
- 多异构仿真器并行 rollout + 结构层 DR。

## 对 wiki 的映射

- [paper-polysim-multi-simulator-humanoid-sim2real](../../wiki/entities/paper-polysim-multi-simulator-humanoid-sim2real.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 复核补记 · 2026-12-12

- 表 I 同任务的未见 MuJoCo 中三训练引擎为 56.4%，单 Isaac Gym 为 50.0%；不同单引擎差异大，不能说多引擎配置对每格平均指标均最优。
- 复现时先对齐关节参数、接触、控制周期与奖励、终止语义，然后记录模拟器混合比例以及未知引擎是否真的不进训练。真实部署展示不能替代正交的仿真对照组。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-polysim-multi-simulator-humanoid-sim2real.md)。
