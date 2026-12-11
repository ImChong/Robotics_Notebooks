# Robot Crash Course: Learning Soft and Stylized Falling
- **核对范围：** 已提取并核对 arXiv:2511.10635 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Robot Crash Course: Learning Soft and Stylized Falling
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Robot_Crash_Course__Learning_Soft_and_Stylized_Falling/Robot_Crash_Course__Learning_Soft_and_Stylized_Falling.html>
- **分类：** 04_Loco-Manipulation_and_WBC
- **arXiv：** <https://arxiv.org/abs/2511.10635>
- **入库日期：** 2026-07-10
- **一句话说明：** 尽管行走越来越鲁棒，双足机器人在真实世界仍有跌倒风险。多数研究聚焦防摔，本文反其道专注「跌倒」本身：在减少机器人物理损伤的同时，给用户对机器人终止姿态（end pose）的控制权。为此提出一个机器人无关（robot-agnostic）的奖励函数，在 RL 中平衡三件事：达到期望终止姿态、冲击最小化、保护关键部件。为让策略对广泛的初始跌倒条件鲁棒、并能在推理时指定任意（甚至未见过）的终止姿态，引入一个基于仿真的初始/终止姿态采样策略。仿真与真机实验证明：双足机器人也能做受控的柔和跌倒。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-robot-crash-course](../../wiki/entities/paper-notebook-robot-crash-course.md).

## 对 wiki 的映射

- [paper-notebook-robot-crash-course](../../wiki/entities/paper-notebook-robot-crash-course.md)
- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../../wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Robot_Crash_Course__Learning_Soft_and_Stylized_Falling/Robot_Crash_Course__Learning_Soft_and_Stylized_Falling.html>
- 论文：<https://arxiv.org/abs/2511.10635>
