# NaviWAM: Coupled World–Action Prediction for Embodied Navigation

> 来源归档（paper / arXiv 全文核对）

- **标题：** NaviWAM: Coupled World–Action Prediction for Embodied Navigation
- **类型：** paper
- **作者：** Lu Yue, Jiahang Liu, Siyuan Li, Pengju Tian, Qi Su, Zirui Zhou, Tianyu Xu, Minghan Li, Wenbo Cui, Zhiyong Wang, Ruochen Xu, Feitian Zhang, Zhizheng Zhang, He Wang
- **arXiv：** [2612.30565](https://arxiv.org/abs/2612.30565)（v1，2026-12-18）
- **原文链接：** https://arxiv.org/html/2612.30565
- **代码状态：** 截至 2026-12-28 原文未列项目页或开源仓库
- **机构：** 银河通用（Galbot）、北京大学（PKU）、清华大学（Tsinghua）、中国人民大学（RUC）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 全文（第 1–5 节：Abstract、Introduction、Related Work、TDHS 历史采样、共享双流 MMDiT 的 Policy/NF 分离调用机制、两阶段混合训练与离线目标场景无动作视频适配、R2R-CE/RxR-CE/VLNVerse/PointGoal/3DGS 评测、全部消融表 5–9 及 Conclusion）。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **耦合世界–动作预测（共享 MMDiT 双任务）**：Qwen3-VL-4B（冻结视觉编码与词嵌入，训练语言块与投影层）+ 256.6M 随机初始化双流 MMDiT；`Policy` 任务用噪声轨迹 + 未来特征占位符输出局部路径，`NF` 任务用冻结 DINOv2 patch 网格噪声目标 + 可学习动作查询预测下一帧特征。推理仅采样 `Policy`，不生成未来视觉。
2. **TDHS 历史采样**：融合时间近因（NavFoM 式遗忘）与视觉多样性（最大最小余弦距离选帧），在 RxR-CE 上达 63.6/52.5（纯时间 60.6/51.3，纯多样性 56.9/46.9）。
3. **两阶段训练与无轨迹适配**：Stage I 以 2.3M Habitat（R2R-CE/RxR-CE）轨迹+NF 混合最多 1.38M 无轨迹视频（RoomTour3D 0.3M + Sekai 0.3M + Isaac 0.78M，P:NF=1:1.6）；Stage II 用目标场景无轨迹视频做 NF 适配并保留源轨迹回放。
4. **主结果（纯 RGB）**：R2R-CE 59.8% SR / 54.7% SPL；RxR-CE **63.6% SR / 52.5% SPL**（等预算加 NF +1.5/+2.2 pp，加额外视频再 +3.2/+2.4 pp）；VLNVerse 离线视频适配令 Fine/Coarse SR +6.91/+7.07 pp（加域内动作后达 79.5%/63.4%）；PointGoal Sys1-PG Home 77.4%/70.2%（显著优于含深度的基线），3DGS 真实场景 58.33%→64.33%（真机定性 3/10→6/10）。
5. **关键消融**：共享预测器全面优于独立双 DiT（RxR-CE 63.6 vs 59.0）；在 P+NF 上再加 FD 会令 VLNVerse-Fine 暴跌 12.5 pp；DINOv2 优于 Qwen3-VL（+2.6 SR）与 SigLIP2（+3.9 SR）。

## 对 wiki 的映射

- [NaviWAM 论文实体页](../../wiki/entities/paper-naviwam.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
