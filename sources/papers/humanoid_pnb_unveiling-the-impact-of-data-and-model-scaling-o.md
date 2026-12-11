# Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots
- **核对范围：** 已提取并核对 arXiv:2511.09241 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Unveiling the Impact of Data and Model Scaling on High-Level Control for Humanoid Robots
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid.html>
- **分类：** 04_Loco-Manipulation_and_WBC
- **arXiv：** <https://arxiv.org/abs/2511.09241>
- **入库日期：** 2026-07-10
- **一句话说明：** 数据规模一直是机器人学习的瓶颈。对人形而言，人类视频与动作数据海量、免费、易得，且其语义可用于模态对齐与高层控制学习。但如何挖原始视频、抽出机器人可学的表示、并用于可扩展学习仍是开放问题。为此，作者用一条自动化流水线造出 Humanoid-Union ——一个260+ 小时、多样高质量、带语义标注（源自人类动作视频）的人形动作数据集，并可经同一流水线继续扩展。在此数据上，提出 SCHUR 可扩展学习框架，系统研究大规模数据对人形高层控制的影响。结果：相比此前方法，重建 MPJPE 提升 37%、文本-动作对齐 FID 提升 25%。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-unveiling-the-impact-of-data-and-model-scaling-o](../../wiki/entities/paper-notebook-unveiling-the-impact-of-data-and-model-scaling-o.md).

## 对 wiki 的映射

- [paper-notebook-unveiling-the-impact-of-data-and-model-scaling-o](../../wiki/entities/paper-notebook-unveiling-the-impact-of-data-and-model-scaling-o.md)
- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../../wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid/Unveiling_the_Impact_of_Data_and_Model_Scaling_on_High-Level_Control_for_Humanoid.html>
- 论文：<https://arxiv.org/abs/2511.09241>
