# Dexterous Safe Control for Humanoids in Cluttered Environments via Projected Safe Set Algorithm
- **核对范围：** 已提取并核对 arXiv:2502.02858 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Dexterous Safe Control for Humanoids in Cluttered Environments via Projected Safe Set Algorithm
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Dexterous_Safe_Control_for_Humanoids_in_Cluttered_Environments_via_Projected_Safe_Set/Dexterous_Safe_Control_for_Humanoids_in_Cluttered_Environments_via_Projected_Safe_Set.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2502.02858>
- **入库日期：** 2026-07-10
- **开源核查（2026-09-28）：** 未开源——论文未给出代码或项目页
- **一句话说明：** 在真实应用中确保人形安全且不牺牲性能至关重要。本文考虑灵巧安全（dexterous safety）问题，特点是肢体级（limb-level）几何约束，用于在杂乱环境中同时避免外部碰撞与自碰撞。为处理"确保碰撞避免"时产生的大量约束，提出投影安全集算法（Projected Safe Set Algorithm, p-SSA）；针对约束不可行（infeasibility）问题，以有原则的方式松弛冲突约束，最小化安全违例以保证可行的机器人控制。在仿真与 Unitree G1 真机上验证：p-SSA 能让人形在挑战性场景中稳健运行、最小违例，并能跨任务免调参泛化。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-dexterous-safe-control-for-humanoids-in-cluttere](../../wiki/entities/paper-notebook-dexterous-safe-control-for-humanoids-in-cluttere.md).

## 对 wiki 的映射

- [paper-notebook-dexterous-safe-control-for-humanoids-in-cluttere](../../wiki/entities/paper-notebook-dexterous-safe-control-for-humanoids-in-cluttere.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Dexterous_Safe_Control_for_Humanoids_in_Cluttered_Environments_via_Projected_Safe_Set/Dexterous_Safe_Control_for_Humanoids_in_Cluttered_Environments_via_Projected_Safe_Set.html>
- 论文：<https://arxiv.org/abs/2502.02858>
