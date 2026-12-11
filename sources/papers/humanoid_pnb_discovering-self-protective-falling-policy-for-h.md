# Discovering Self-Protective Falling Policy for Humanoid Robot via Deep Reinforcement Learning
- **核对范围：** 已提取并核对 arXiv:2512.01336 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Discovering Self-Protective Falling Policy for Humanoid Robot via Deep Reinforcement Learning
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Discovering_Self-Protective_Falling_Policy_for_Humanoid_Robot_via_Deep_RL/Discovering_Self-Protective_Falling_Policy_for_Humanoid_Robot_via_Deep_RL.html>
- **分类：** 04_Loco-Manipulation_and_WBC
- **arXiv：** <https://arxiv.org/abs/2512.01336>
- **入库日期：** 2026-07-10
- **一句话说明：** 受形态、动力学与控制策略限制，人形比四足/轮式更容易摔；而其体重大、质心高、自由度高，不受控跌倒会对自身与周围造成严重硬件损伤。已有研究多用基于控制的方法，难以覆盖多样跌倒场景，且可能引入不合适的人类先验。本文转而用大规模深度强化学习 + 课程学习，激励人形自行探索贴合自身形态与属性的护身跌倒策略。通过精心设计的奖励与域多样化课程，成功训练智能体探索跌落保护行为，并发现：通过形成「三角（triangle）」结构，刚性机体的跌落损伤可被显著降低。论文用全面指标与实验量化其表现、可视化跌倒行为，并成功迁移到真实平台。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-discovering-self-protective-falling-policy-for-h](../../wiki/entities/paper-notebook-discovering-self-protective-falling-policy-for-h.md).

## 对 wiki 的映射

- [paper-notebook-discovering-self-protective-falling-policy-for-h](../../wiki/entities/paper-notebook-discovering-self-protective-falling-policy-for-h.md)
- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../../wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Discovering_Self-Protective_Falling_Policy_for_Humanoid_Robot_via_Deep_RL/Discovering_Self-Protective_Falling_Policy_for_Humanoid_Robot_via_Deep_RL.html>
- 论文：<https://arxiv.org/abs/2512.01336>
