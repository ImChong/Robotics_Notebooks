# Toccata: Scaling Dexterous Hand-Object Tracking with Physics Simulation Gradients

- **类型：** 论文
- **作者：** Tianhao Zang、Pengfei Zhou、Hanyu Zhou、Haidong Huang、Shixuan Chen、Wei Zhang
- **机构：** 马里兰大学、新加坡国立大学、InfRec、宁波东方理工大学
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.06199v1) · [HTML](https://arxiv.org/html/2612.06199v1) · [PDF](https://arxiv.org/pdf/2612.06199v1)
- **版本：** v1，2026-12-03 提交
- **通读：** 已完成
- **核对范围：** 11 页 v1 PDF §§I–V；核对算法 1、图 4、表 II–V、参考划分、成功阈值、等成功率计算量及真机缺失。
- **对应节点：** [Toccata](../../wiki/entities/paper-toccata.md)
- **开放状态：** 截至 2026-12-07 未核实作者公开 Toccata 训练源码、权重、Wuji 重定向数据或项目页；MuJoCo Warp、OakInk-V2 与 HOT3D 是依赖或上游数据，不是 Toccata 发布包。

## 核对要点

1. §III-C/D 与算法 1：刚体积分器让被动对象只受模型预测的接触力矩与重力驱动；表面距离在接触发生前补充策略梯度。映射：实体页方法。
2. §IV-A：1,944 段是过滤后基准总数，不是训练规模；训练 1,425，L2/L3 分别为同类已知物体的未见轨迹和未见物体。映射：实体页评测。
3. 表 II/III 与图 4：8.5×、28×、72× 分别取不同实验与对照的等成功率交点，不能视为统一推理提速或端到端训练时长。映射：实体页评测。
