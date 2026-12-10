# Humanoid Policy ~ Human Policy

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Humanoid Policy ~ Human Policy
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Humanoid_Policy__Human_Policy/Humanoid_Policy__Human_Policy.html>
- **分类：** 06_Manipulation
- **arXiv：** <https://arxiv.org/abs/2503.13441>
- **入库日期：** 2026-07-10
- **通读：** 已完成
- **核查说明：** 已核对 `arXiv:2503.13441` PDF 全文 HAT 模型/PH2D 数据实验与 `RogerQi/human-policy` 开源入口。
- **项目页：** <https://human-as-robot.github.io/>
- **代码：** <https://github.com/RogerQi/human-policy>；数据 <https://huggingface.co/datasets/RogerQi/PH2D>
- **开源核查（2026-09-28）：** 已开源——训练框架、MuJoCo rollout、人类数据采集脚本与 PH2D 数据均公开
- **一句话说明：** 用多样数据训练人形操作策略能增强鲁棒与跨任务/跨平台泛化。但只从机器人演示学很费力——需昂贵遥操作、难规模化。本文研究一种更可扩展的数据源：第一视角人类演示，作为机器人学习的跨本体训练数据。工作从数据采集与建模两方面弥合具身差距：① 引入与人形任务对齐的第一视角人类数据集 PH2D；② 提出 Human Action Transformer（HAT），统一人类与人形的状态-动作表示，并具备可微重定向能力；再与机器人数据协同训练。相比只用机器人数据，人类数据显著提升泛化与鲁棒，且大幅提高数据采集效率。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-humanoid-policy-human-policy](../../wiki/entities/paper-notebook-humanoid-policy-human-policy.md).

## 对 wiki 的映射

- [paper-notebook-humanoid-policy-human-policy](../../wiki/entities/paper-notebook-humanoid-policy-human-policy.md)
- 分类父节点：[paper-notebook-category-06-manipulation](../../wiki/overview/paper-notebook-category-06-manipulation.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/06_Manipulation/Humanoid_Policy__Human_Policy/Humanoid_Policy__Human_Policy.html>
- 论文：<https://arxiv.org/abs/2503.13441>
