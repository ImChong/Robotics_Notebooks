# Hierarchical Vision-Language Planning for Multi-Step Humanoid Manipulation
- **核对范围：** 已提取并核对 arXiv:2506.22827 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Hierarchical Vision-Language Planning for Multi-Step Humanoid Manipulation
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Hierarchical_Vision-Language_Planning_for_Multi-Step_Humanoid_Manipulation/Hierarchical_Vision-Language_Planning_for_Multi-Step_Humanoid_Manipulation.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2506.22827>
- **入库日期：** 2026-07-10
- **项目页：** <https://vlp-humanoid.github.io/>
- **开源核查（2026-09-28）：** 未开源——项目页仅有论文 PDF
- **一句话说明：** 让人形可靠执行复杂多步操作对工业/家庭部署很关键。本文提出一个分层规划与控制框架，含三层：① 底层——基于 RL 的控制器，负责跟踪全身动作目标；② 中层——一组用模仿学习训练的技能策略，为任务各步产生动作目标；③ 高层——一个视觉-语言规划模块，用预训练 VLM 决定执行哪个技能并实时监控其完成。在 Unitree G1 人形上做非抓握式（non-prehensile）取放任务、40+ 次真机试验，完整序列成功率 73%。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-hierarchical-vision-language-planning-for-multi](../../wiki/entities/paper-notebook-hierarchical-vision-language-planning-for-multi.md).

## 对 wiki 的映射

- [paper-notebook-hierarchical-vision-language-planning-for-multi](../../wiki/entities/paper-notebook-hierarchical-vision-language-planning-for-multi.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Hierarchical_Vision-Language_Planning_for_Multi-Step_Humanoid_Manipulation/Hierarchical_Vision-Language_Planning_for_Multi-Step_Humanoid_Manipulation.html>
- 论文：<https://arxiv.org/abs/2506.22827>
