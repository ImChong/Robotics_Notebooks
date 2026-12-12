# Validating robotics simulators on real-world impacts

> 来源归档（paper / 自由度FreeDof Sim2Real 44 篇参考文献 [21/44]）

- **标题：** Validating robotics simulators on real-world impacts
- **类型：** paper
- **出处：** RA-L 2022
- **章节：** 域随机化（[四条路线梳理](https://mp.weixin.qq.com/s/K_6MibGXWwh9OL9eSZxOMg)）
- **arXiv：** <https://arxiv.org/abs/2110.00541>
- **入库日期：** 2026-09-20
- **开源状态：** 待核实
- **一句话说明：** 用方块抛落与 Cassie 跳跃落地真机冲击数据检验 Drake/MuJoCo/Bullet。
- **沉淀到 wiki：** [`wiki/entities/paper-acosta-validating-simulators-real-world-impacts.md`](../../wiki/entities/paper-acosta-validating-simulators-real-world-impacts.md)

## 核心摘录（归纳）

- 文内说明接触刚度可辨识性随任务变化——方块 vs 人形落地敏感性不同。
- 对比三引擎在冲击阶段的轨迹与接触力复现。

## 对 wiki 的映射

- [paper-acosta-validating-simulators-real-world-impacts](../../wiki/entities/paper-acosta-validating-simulators-real-world-impacts.md)
- [freedof-sim2real-44-papers-technology-map](../../wiki/overview/freedof-sim2real-44-papers-technology-map.md)
- [sim2real-four-routes-identifiability](../../wiki/comparisons/sim2real-four-routes-identifiability.md)

## 一手全文核对

- **固定原文：** <https://arxiv.org/pdf/2110.00541v3>
- **核对范围：** §III–VI、表 IV–VI、图 3–6：真实冲击记录、拟合与敏感性。
- **通读：** 已完成

方块位置误差（边长归一化）Drake 13.5%、Bullet 14.9%、MuJoCo 25.1%；Cassie 是另一协议，比较 Drake/MuJoCo 骨盆速度与关节速度，不能把方块排名外推。

工程边界：接触项先按系统和冲击时间窗标定；无滑移的 Cassie 记录不能识别动摩擦。方块落在不同面会放大转角方差，分别检查平动、转动和碰撞持续时间。

[对应节点](../../wiki/entities/paper-acosta-validating-simulators-real-world-impacts.md)。
