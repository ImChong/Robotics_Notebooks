# H-RDT: Human Manipulation Enhanced Bimanual Robotic Manipulation
- **核对范围：** 已提取并通读 arXiv:2507.23523 PDF 全文（`pdftotext`，49911 字符），核对核心方法、实验设定及开源/代码状态。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** H-RDT: Human Manipulation Enhanced Bimanual Robotic Manipulation
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/H-RDT__Human_Manipulation_Enhanced_Bimanual_Robotic_Manipulation/H-RDT__Human_Manipulation_Enhanced_Bimanual_Robotic_Manipulation.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2507.23523>
- **入库日期：** 2026-07-10
- **项目页：** <https://embodiedfoundation.github.io/hrdt>
- **代码：** <https://github.com/HongzheBi/H_RDT>；权重 <https://huggingface.co/embodiedfoundation/H-RDT>
- **开源核查（2026-09-28）：** 已开源——预训练 / 微调脚本与 RoboTwin 2.0 推理代码、模型权重均公开
- **一句话说明：** 机器人操作模仿学习面临大规模高质量机器人演示稀缺的根本难题。近期机器人基础模型常在跨本体机器人数据上预训练以扩规模，但不同本体的形态与动作空间差异大，统一训练难。H-RDT（Human to Robotics Diffusion Transformer）用人类操作数据增强机器人操作：核心洞察是带配对 3D 手姿标注的大规模第一视角人类操作视频蕴含丰富行为先验，能惠及机器人策略学习。采用两阶段：① 在大规模第一视角人类操作数据上预训练；② 用模块化动作编/解码器在机器人专属数据上做跨本体微调。模型是 2B 参数的扩散 Transformer，用流匹配建模复杂动作分布。仿真/真机较从零训练分别 +13.9% / +40.5%，超过 Pi0 与 RDT 基线。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-h-rdt-human-manipulation-enhanced-bimanual-robot](../../wiki/entities/paper-notebook-h-rdt-human-manipulation-enhanced-bimanual-robot.md).

## 对 wiki 的映射

- [paper-notebook-h-rdt-human-manipulation-enhanced-bimanual-robot](../../wiki/entities/paper-notebook-h-rdt-human-manipulation-enhanced-bimanual-robot.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/H-RDT__Human_Manipulation_Enhanced_Bimanual_Robotic_Manipulation/H-RDT__Human_Manipulation_Enhanced_Bimanual_Robotic_Manipulation.html>
- 论文：<https://arxiv.org/abs/2507.23523>
