# A Birotation Solution for Relative Pose Problems

- **原文：** [arXiv:2505.02025v2](https://arxiv.org/abs/2505.02025v2) · [PDF](https://arxiv.org/pdf/2505.02025v2)。v1：2025-05-04；v2：2026-12-22。
- **作者与机构：** Hongbo Zhao、Ziwei Long、Mengtan Zhang、Hanli Wang、Qijun Chen、Rui Fan；同济大学（Rui Fan 另署名西安交通大学相关实验室）。
- **期刊：** [IEEE TPAMI DOI:10.1109/TPAMI.2026.3767590](https://doi.org/10.1109/TPAMI.2026.3767590)，[IEEE 出版记录](https://ieeexplore.ieee.org/document/11866891/)；[Crossref 出版方存档](https://api.crossref.org/works/10.1109/TPAMI.2026.3767590) 确认标题、六位作者、IEEE、页码 1–18，记录创建日期 2026-12-24，尚无卷期。arXiv v2 明确标注已接收，[同济 MIC 出版列表](https://mic.tongji.edu.cn/Publications/list.htm) 标 accepted 2027。本文仍以可读的 v2 预印本为准，IEEE 正式全文入口未返回可读内容。
- **项目：** [同济大学 MIAS Group](https://mias.group/birotation-solution/)。
- **核对范围：** 通读 v2 PDF 18 页（§1–6、表 1–8、图 1–10、参考文献及作者资料），包括三轴基变换、能量和流形更新、ScanNet/YFCC100M、纯旋转、双目外参、位姿串联与约束 BA 的单目 VO、运行时间、消融、噪声及多解分析；核对项目页 HTML 三个占位按钮、arXiv 评论、IEEE/Crossref 出版记录。v2 正文另引合成双目详细定量表和其余 KITTI 序列补充材料，已定位 [补充材料 DOI](https://doi.org/10.1109/TPAMI.2026.3767590/mm1)（[Crossref 注册记录](https://api.crossref.org/works/10.1109/TPAMI.2026.3767590/mm1)）；实际 IEEE 附件入口 HTTP 418，DOI 跳转超时，arXiv TeX 包也不含该附件，故未通读独立补充 PDF、未核对其中额外表格。这里的通读标记仅指完整 arXiv v2 主论文。
- **通读：** 已完成

## v2 补充内容

1. 新增实际 VO 实验：与参考帧间真值平移模长串联区分；约束 BA 仅优化平移模长，固定相对旋转和平移方向。表 5 全序列平均 et=2.11%、er=0.47°/100m、ATE=7.88m；Ling 等同后端 ATE=8.99m（相对降低 12.35%），所有轨迹作 7-DoF 真值对齐。
2. 图 9 报 i7-13700KF、1000 对已知输入匹配点求解约 100 FPS，非包含图像匹配/BA 的闭环频率；五点法更快。表 8 也揭示外点多时 MAGSAC 初始化再细化可能退化。
3. 复核噪声与错配鲁棒性：高像素噪声放大误差，作者把原因指向四分位选择固定比例而非不确定性建模；合成错配率 <28% 是特定试验范围。
4. 论文 §5 明确讨论四候选、正深度消歧和剩余非唯一风险；不能把正则化描述成一般全局唯一保证。

## 开放与复现状态

截至 2026-12-28，项目页 Paper、Code 与 Dataset 的 HTML 均为 href="#" 且 onclick 禁用的 Coming soon 占位；未找到与本论文唯一对应的可执行官方仓库或新建数据下载链接。虽 §4.2 说数据公开可复现，当前未能确认实际下载。公共 ScanNet/YFCC/KITTI 不等于本文生成数据。独立 NumPy 合成检查三轴式 (31) 的恢复关系、理想角残差、共享绕轴旋转不变性；这不是官方实现运行或基准复现。
