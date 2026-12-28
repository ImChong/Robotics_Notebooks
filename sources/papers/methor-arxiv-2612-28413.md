# MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos

> 来源归档（paper / arXiv 全文核对）

- **标题：** MetHoR: Metric Hand Motion Reconstruction from Egocentric Videos
- **类型：** paper
- **arXiv：** [2612.28413](https://arxiv.org/abs/2612.28413)（v1，2026-12-17）
- **原文链接：** https://arxiv.org/html/2612.28413
- **项目页：** https://yeezie6.github.io/methor/
- **代码仓库：** https://github.com/Yeezie6/MetHoR（截至 2026-12-28 仅含 README 与 assets，无可运行代码）
- **机构：** 上海交通大学（SJTU）、夏帕机器人（Sharpa Robotics）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 正文（第 1–5 节：Abstract、Introduction、Related Work、Box Illusion 几何分析、TwinBox 截断监督、CaliFlow 残差 rectified flow 与截断标定误差模拟器、HOT3D/ARCTIC/H2O/OakInk2/SHOW3D 相机系与世界系评测、消融及 Limitations）与项目页/GitHub 目录核查。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **Box Illusion 量化**：7 个等权数据集切片中平均 27% 标注手帧至少有一个关节出画；将框从全关节框收紧到可见像素框时，EgoHand 腕部误差增 210.4 mm，MetHoR 仅变化 1.4 mm；在 3 个未见数据集上既有回归器腕距偏差漂移最高 53.5 个百分点，MetHoR 至多 4.0 个百分点。
2. **TwinBox**：对自然截断手同时抽取可见框 $B_{\text{vis}}$ 与全关节框 $B_{\text{full}}$ 两份裁剪，共享同一完整 3D MANO 目标（含出画关节），推理仍仅需单裁剪；结合 SAM 3.1 补全漏检 masklet。
3. **CaliFlow**：基于 MegaSaM + MoGe-2（前景掩蔽手像素）提升至世界系后，用双向 Transformer 残差 rectified flow（支持 $\tau=0$ 单步推理）精修并补全出画空窗；训练用随出画比例 $\eta(t)$ 增大的 AR(1) 漂移、偏置与连续丢帧模拟器。
4. **主要指标**：5 个相机系基准 RTE 最低（未见 4 基准平均 22.74 mm vs EgoHand 34.68 mm）；未见 H2O 真值轨迹 W-MPJPE 由 HaWoR 37.4 mm 降至 15.7 mm（降 58%）；端到端 HOT3D FAcc 由 0.876（检测器）升至 0.952（+SAM 3.1），1 s Action MPJPE 降至 19.7 mm。

## 对 wiki 的映射

- [MetHoR 论文实体页](../../wiki/entities/paper-methor.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
