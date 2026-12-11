# Object-Centric Dexterous Manipulation from Human Motion Data
- **核对范围：** 已提取并通读 arXiv:2411.04005 PDF 全文（`pdftotext`，56364 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Object-Centric Dexterous Manipulation from Human Motion Data
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Object-Centric_Dexterous_Manipulation_from_Human_Motion_Data/Object-Centric_Dexterous_Manipulation_from_Human_Motion_Data.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2411.04005>
- **入库日期：** 2026-07-10
- **项目页：** <https://cypypccpy.github.io/obj-dex.github.io/>
- **代码：** <https://github.com/cypypccpy/ObjDexEnvs>
- **开源核查（2026-09-28）：** 已开源——Isaac Gym 训练 / 推理代码（依赖 ARCTIC 数据集）
- **一句话说明：** 把物体操控到目标状态是灵巧操作的基本而重要的技能。人手动作展现了高超操控力，是训练多指手机器人的宝贵数据。本文通过分层策略弥合人手与机器人手的具身差距：① 高层——在大规模人手动捕数据上训练的轨迹生成模型，依目标物体状态合成手腕运动；② 低层——用深度强化学习做手指操控控制器，扎根于机器人本体。在 10 个家用物体上评测，对新物体几何与新目标状态泛化，并在双臂灵巧机器人系统上完成 sim-to-real。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-object-centric-dexterous-manipulation-from-human](../../wiki/entities/paper-notebook-object-centric-dexterous-manipulation-from-human.md).

## 对 wiki 的映射

- [paper-notebook-object-centric-dexterous-manipulation-from-human](../../wiki/entities/paper-notebook-object-centric-dexterous-manipulation-from-human.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Object-Centric_Dexterous_Manipulation_from_Human_Motion_Data/Object-Centric_Dexterous_Manipulation_from_Human_Motion_Data.html>
- 论文：<https://arxiv.org/abs/2411.04005>
