# MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning

> 来源归档（paper / arXiv 全文核对）

- **标题：** MEO-WM: Multi-view Efficiency-Oriented World Model for Better Zero-Shot Robotic Planning
- **类型：** paper
- **作者：** Yiwei Lyu, Stefano Ambrogio, Ziyun Li, Anxhelo Diko, Honglak Lee, Todd C. Hollon, Chiao Liu, Barbara De Salvo, Jieyu Lin
- **arXiv：** [2612.29441](https://arxiv.org/abs/2612.29441)（v1，2026-12-17）
- **原文链接：** https://arxiv.org/html/2612.29441
- **代码状态：** 截至 2026-12-28 原文未列项目页或开源仓库
- **机构：** 元宇宙人工智能（Meta AI / Meta Reality Labs）、密歇根大学（University of Michigan）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 1–6 节：Abstract、Introduction、Related Work、压缩–处理–解压 24 层块因果预测器、TF+AR 训练目标、CEM 零样本规划、DROID 单步预测/200 随机仿真/Franka 真机插孔评测、压缩层注意力可视化、动态视角加权 DVW 算法 1 与 U 型任务评测及 Conclusions）。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **Token 高效多视角预测器**：冻结 V-JEPA-2.1 ViT-L 编码 3 路 $256\times256$ 视角（共 768 视觉 token），经 1 层 Compressor 汇聚到 64 个可学习查询 token + 2 个状态/动作 token；中间 22 层仅处理 66 token（视觉 token 旁路跳过），最后 1 层 Decompressor 还原三视角未来特征。FLOPs 较朴素三视角低约 $6\times$，较单视角 V-JEPA-AC 低约 $2\times$。
2. **仿真与真机指标**：IsaacSim 200 随机抓取任务成功率 61.5% vs 单视角 13%（+48.5 pp）；遮挡香蕉 100% vs 0%；真机 Franka FR3 深度对齐菠萝抓取 100% vs 0%，六角紧配插孔 80% vs 0%，长程抓取 70% vs 10%。
3. **动态视角加权（DVW）**：用 DROID 训练集训练轻量决策树在线决定视角权重为 `(1,1,5)`（腕部提权 5×）或 `(1,1,1)`，带 `stick_turns=5` 迟滞防振荡；在无子目标的 U 型抓放任务上，仿真方块/香蕉与真机菠萝成功率从 0%/0%/0%（V-JEPA-AC）与 20%/0%/0%（MEO-WM）升至 **60% / 80% / 70%**。

## 对 wiki 的映射

- [MEO-WM 论文实体页](../../wiki/entities/paper-meo-wm.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
