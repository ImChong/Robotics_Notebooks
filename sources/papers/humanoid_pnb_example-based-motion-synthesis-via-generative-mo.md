# Example-based Motion Synthesis via Generative Motion Matching
- **核对范围：** 已提取并核对 arXiv:2306.00378 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Example-based Motion Synthesis via Generative Motion Matching
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Example-based_Motion_Synthesis_via_Generative_Motion_Matching/Example-based_Motion_Synthesis_via_Generative_Motion_Matching.html>
- **分类：** 14_Human_Motion
- **arXiv：** <https://arxiv.org/abs/2306.00378>
- **入库日期：** 2026-07-10
- **一句话说明：** GenMM 是一个生成模型，从单段或少量范例序列中"挖（mine）"出尽可能多样的动作。与现有数据驱动方法（通常需长时离线训练、易出视觉伪影、在大型复杂骨架上易失败）形成鲜明对比，GenMM 继承了知名 Motion Matching 方法的免训练特性与卓越质量。框架还可扩展到动作补全、关键帧引导生成、无限循环、动作重组等场景。核心是一个生成式动作匹配模块，用双向视觉相似度作代价函数，配多阶段框架从随机初始化逐步细化。它能在几分之一秒内合成高质量动作、处理复杂大型骨架、从极少范例生成多样动作。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-example-based-motion-synthesis-via-generative-mo](../../wiki/entities/paper-notebook-example-based-motion-synthesis-via-generative-mo.md).

## 对 wiki 的映射

- [paper-notebook-example-based-motion-synthesis-via-generative-mo](../../wiki/entities/paper-notebook-example-based-motion-synthesis-via-generative-mo.md)
- 分类父节点：[paper-notebook-category-14-human-motion](../../wiki/overview/paper-notebook-category-14-human-motion.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/14_Human_Motion/Example-based_Motion_Synthesis_via_Generative_Motion_Matching/Example-based_Motion_Synthesis_via_Generative_Motion_Matching.html>
- 论文：<https://arxiv.org/abs/2306.00378>
