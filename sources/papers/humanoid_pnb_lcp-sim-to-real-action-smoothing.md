# Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies (LCP)
- **核对范围：** 已提取并核对 arXiv:2410.11825 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Learning Smooth Humanoid Locomotion through Lipschitz-Constrained Policies (LCP)
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/LCP_Sim-to-Real_Action_Smoothing/LCP_Sim-to-Real_Action_Smoothing.html>
- **分类：** 01_Foundational_RL
- **arXiv：** <https://arxiv.org/abs/2410.11825>
- **入库日期：** 2026-06-07
- **一句话说明：** LCP 的核心主张很硬：与其在 reward 里拧各种“平滑惩罚”旋钮，或者在输出后面再塞低通滤波器，不如直接约束策略本身对输入的敏感度——用一个可微的梯度惩罚，把策略训练成“天生不抖”。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-lcp-sim-to-real-action-smoothing](../../wiki/entities/paper-notebook-lcp-sim-to-real-action-smoothing.md).

## 对 wiki 的映射

- [paper-notebook-lcp-sim-to-real-action-smoothing](../../wiki/entities/paper-notebook-lcp-sim-to-real-action-smoothing.md)
- 分类父节点：[paper-notebook-category-01-foundational-rl](../../wiki/overview/paper-notebook-category-01-foundational-rl.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/01_Foundational_RL/LCP_Sim-to-Real_Action_Smoothing/LCP_Sim-to-Real_Action_Smoothing.html>
- 论文：<https://arxiv.org/abs/2410.11825>
