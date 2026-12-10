# ECO Energy Constrained Optimization with RL for Humanoid Walking
- **核对范围：** 已提取并核对 arXiv:2602.06445 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** ECO Energy Constrained Optimization with RL for Humanoid Walking
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking.html>
- **分类：** 03_High_Impact_Selection
- **子分类：** 行走经典
- **arXiv：** <https://arxiv.org/abs/2602.06445>
- **入库日期：** 2026-06-07
- **一句话说明：** 把电机能耗从「多目标奖励里的一堆加权项」里拆出来，改成 CMDP 下的显式不等式约束（再配合镜像对称 / 参考运动类约束），用 PPO-Lagrangian 在仿真里稳定求解，并在 BRUCE 上实现比 MPC、普通 PPO 显著更低能耗的稳健对称行走。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-eco-energy-constrained-optimization-with-rl-for](../../wiki/entities/paper-notebook-eco-energy-constrained-optimization-with-rl-for.md).

## 对 wiki 的映射

- [paper-notebook-eco-energy-constrained-optimization-with-rl-for](../../wiki/entities/paper-notebook-eco-energy-constrained-optimization-with-rl-for.md)
- 分类父节点：[paper-notebook-category-03-high-impact-selection](../../wiki/overview/paper-notebook-category-03-high-impact-selection.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/03_High_Impact_Selection/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking/ECO_Energy_Constrained_Optimization_with_RL_for_Humanoid_Walking.html>
- 论文：<https://arxiv.org/abs/2602.06445>
