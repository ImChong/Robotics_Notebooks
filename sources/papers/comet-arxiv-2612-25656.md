# Comet: Growing Full-Body Motion from Egocentric Observations

> 来源归档（paper / arXiv 全文核对）

- **标题：** Comet: Growing Full-Body Motion from Egocentric Observations
- **类型：** paper
- **作者：** Chaitanya Patel, Mathis Petrovich, Davis Rempe, Yufei Ye, Kevin Xie, Ehsan Adeli, Umar Iqbal, Jiefeng Li
- **arXiv：** [2612.25656](https://arxiv.org/abs/2612.25656)（v1，2026-12-16）
- **原文链接：** https://arxiv.org/html/2612.25656
- **项目页：** https://research.nvidia.com/labs/dair/comet/
- **代码状态：** 项目页标注 `Code · coming soon`（截至 2026-12-28 未见公开仓库）
- **机构：** 英伟达（NVIDIA）、斯坦福大学（Stanford）
- **入库日期：** 2026-12-28
- **核对范围：** 已通读 arXiv HTML v1 正文（第 1–5 节：Abstract、Introduction、Related Work、相机根射线–深度表示、掩码插补与逐特征噪声感知条件化、三阶段训练与损失、Bones Seed/AMASS 模拟观测与 Ego-Exo4D/OmniEgoDB 真实检测评测、消融及 Conclusion & Future Work）并核查 NVIDIA 项目页。
- **通读：** 已完成
- **二手线索：** [具身智能研究室年末 39 项目盘点](../blogs/wechat_embodied_ai_lab_39_projects_year_end_2026-12-28.md)

## 核心摘录

1. **相机根射线–深度（Ray–Depth）表示**：将骨架根节点置于虚拟头戴相机关节（SMPL 连头、SOMA 连眼），非根关节显式拆为单位视线方向 $\mathbf{u}_j$ 与度量深度 $d_j$，使 3D 手腕（ray+depth）与 2D 身体关键点（仅 ray）统一为同一运动张量的已知子集，化为扩散补全（inpainting）问题。
2. **噪声感知条件化（Noise-Aware Conditioning）**：为每个观察条目分配独立扩散时间步 $\tau$（干净观测 $\tau=0$ 硬覆盖；噪声检测 $0<\tau\le\min(t,\tau_{\max})$，由置信度与抖动映射得到），并区分干净掩码 $\mathbf{M}^c$ 与噪声掩码 $\mathbf{M}^n$；采样时仅在 $t\ge\tau$ 施压，$t<\tau$ 释放由运动先验精修。
3. **三阶段训练与规模**：Comet-B（58M）、Comet-L（286M），两阶段 Kimodo Transformer；先在 AMASS/Rigplay1 做文本→动作预训练，再微调干净插补，最后渐增 $\tau_{\max}$ 微调噪声观测。
4. **主要指标**：干净观测下 Comet-B (SMPL) 较 EgoAllo/OmniEgoCap 将 MPJPE 在 Bones Seed 降 18%（81.8 mm）、AMASS 降 45%（38.1 mm），滑步减半；叠加 2D 关键点重投影误差降 50%–80%；真实检测 Ego-Exo4D/OmniEgoDB 上大幅抑制腕部 jerk（如 231→50 / 295→41 m/s³）。

## 对 wiki 的映射

- [Comet 论文实体页](../../wiki/entities/paper-comet-egocentric-motion.md)
- [年末 39 项目技术地图](../../wiki/overview/embodied-ai-year-end-39-projects-technology-map.md)
