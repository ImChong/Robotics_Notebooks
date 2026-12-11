# Unified Humanoid Fall-Safety Policy from a Few Demonstrations
- **核对范围：** 已提取并核对 arXiv:2511.07407 官方全文（PDF `pdftotext` / arXiv HTML 全文文本）的核心方法、实验设置与局限。
- **通读：** 已完成

> 来源归档（ingest · Robot Learning Paper Notebooks 深读笔记）

- **标题：** Unified Humanoid Fall-Safety Policy from a Few Demonstrations
- **类型：** paper
- **笔记链接：** <https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unified_Humanoid_Fall-Safety_Policy_from_a_Few_Demonstrations/Unified_Humanoid_Fall-Safety_Policy_from_a_Few_Demonstrations.html>
- **分类：** 04_Loco-Manipulation_and_WBC
- **arXiv：** <https://arxiv.org/abs/2511.07407>
- **入库日期：** 2026-07-10
- **一句话说明：** 跌倒是人形移动的固有风险。维持平衡是控制与学习的首要安全焦点，但没有方法能完全杜绝失衡。当失稳真的发生时，已有工作只处理孤立的一段：要么防摔、要么编排受控下降、要么摔后起身——因此人形缺乏整合的策略来在真实跌倒不按剧本时做减损与即时恢复。本文要超越"保持平衡"，让整个"跌倒-恢复"过程都安全且自主：能防则防、不可避免则减损、摔倒则起身。通过融合稀疏人类示范 + 强化学习 + 一个自适应的扩散式「安全反应记忆」，学出自适应全身行为，把防摔、减损、快速恢复统一进一个策略。在仿真与真机 Unitree G1 上验证，具备稳健 sim-to-real、降低跌落冲击、并在多扰动场景下持续快速恢复。

## 核心摘录（策展，非全文）

- 本文件为 **Paper Notebooks → 本库 wiki** 的溯源锚点；方法细节请读笔记页与论文 PDF。
- 知识归纳见 wiki 实体页：[paper-notebook-unified-humanoid-fall-safety-policy-from-a-few-d](../../wiki/entities/paper-notebook-unified-humanoid-fall-safety-policy-from-a-few-d.md).

## 对 wiki 的映射

- [paper-notebook-unified-humanoid-fall-safety-policy-from-a-few-d](../../wiki/entities/paper-notebook-unified-humanoid-fall-safety-policy-from-a-few-d.md)
- 分类父节点：[paper-notebook-category-04-loco-manipulation-and-wbc](../../wiki/overview/paper-notebook-category-04-loco-manipulation-and-wbc.md)

## 参考来源（原始）

- 深读笔记：<https://imchong.github.io/Robot_Learning_Paper_Notebooks/papers/04_Loco-Manipulation_and_WBC/Unified_Humanoid_Fall-Safety_Policy_from_a_Few_Demonstrations/Unified_Humanoid_Fall-Safety_Policy_from_a_Few_Demonstrations.html>
- 论文：<https://arxiv.org/abs/2511.07407>
