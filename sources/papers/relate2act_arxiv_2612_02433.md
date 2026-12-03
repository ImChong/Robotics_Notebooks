# Relate2Act：面向长程操作的关系条件策略 / Relate2Act: A Relationship-Conditioned Policy for Long-Horizon Manipulation

- **作者：** Daniel Ekpo、Pranav Puranik、Prateksha Udhayanan、Anubhav Gupta、Pulkit Kumar、Abhinav Shrivastava
- **机构：** 马里兰大学帕克分校（University of Maryland, College Park）
- **版本：** arXiv:2612.02433v1，2026-12-01 18:58 UTC 提交；12-02 公告。
- **原文：** [摘要](https://arxiv.org/abs/2612.02433v1) · [PDF](https://arxiv.org/pdf/2612.02433v1) · [HTML](https://arxiv.org/html/2612.02433v1)
- **核对范围：** 正文 §1–9、图 1–6、表 1–3，以及附录 A–G 的训练和执行、任务和种子划分、基线观测、消融、失败归因与训练预算；未复跑仿真和真机。
- **通读：** 已完成
- **关联归档：** [官方项目与基准数据](../sites/relate2act.md) · [基准源码与评测入口](../repos/robocasa_relations.md)

## 方法与证据

- §3–4 与附录 A：对象角色随命令变化，谓词只是当前关系证据，不是完成历史的硬约束。以冻结编码器的预测为扩散动作头训练条件；执行时基于五帧历史重新定位当前命令和对象，预测 16 步并执行前 8 步。
- §5–7 与附录 B–E：RoboCasa-Relations 模拟基准 55 个任务、23 个任务族、1–4 个子任务；仿真点示范 3,350/671（训练/验证），追踪点示范 3,245/646。换序和新三元组分别评价；真机 UR5e 的 100 次测试跨 10 项任务，3DDA 保留原生 RGB-D 前端。
- §7–8 与附录 F–G：真实执行中的命令估计弱于示范帧，换序尤其难。训练更新比较只计动作解码器，不含关系编码器的单独预训练。

- **Wiki：** [Relate2Act](../../wiki/entities/paper-relate2act.md)
