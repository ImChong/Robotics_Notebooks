---
type: source
title: "DIVER: Reinforced Diffusion Breaks Imitation Bottlenecks in End-to-End Autonomous Driving"
arxiv: "2507.04049"
doi: "10.1109/TPAMI.2026.3708096"
url: https://arxiv.org/abs/2507.04049
accessed: 2027-01-02
---
# DIVER 原始论文

- **作者：** Ziying Song、Lin Liu、Hongyu Pan、Bencheng Liao、Mingzhe Guo、Lei Yang、Yongchang Zhang、Shaoqing Xu、Caiyan Jia（通讯）、Yadan Luo。
- **机构：** 北京交通大学、燕山大学、地平线、南洋理工大学、澳门大学、昆士兰大学（论文首页署名；不将作者其他教育/就业经历计入）。
- **原文：** [arXiv v5 (2026-06-26)](https://arxiv.org/pdf/2507.04049v5)；[IEEE DOI](https://doi.org/10.1109/TPAMI.2026.3708096)；[Crossref 出版元数据](https://api.crossref.org/works/10.1109/TPAMI.2026.3708096) 核实报刊卷期 TPAMI 48(11)，13856–13872，2026-11。
- **代码：** [adept-thu/DIVER](https://github.com/adept-thu/DIVER)；[源码核查记录](../repos/diver.md)。
- **核对范围：** 17 页 v5 全文，第 1–6 节，公式 1–24，算法 1–2，表 1–10，图 1–10（含失败案例），参考文献和作者简介；未见独立附录。正式出版卷期经出版社注册 DOI 元数据核实，方法数据依据公开 v5，不冒称已通读付费排版版或不存在的附录。
- **通读：** 已完成

## 精读

- 单个条件下只有一个专家真值，拟合目标趋于集中，而非推导所有模仿学习在跨场景上必然单模态。PADG 将多模态预测和 GT 加噪，以采样轨迹沿线投影采集视觉特征，并与动态参与者、地图及六个生成锚点交互；参考真值与预测模式匈牙利匹配，解决一对多监督。
- 训练论文 Eq.13–22 采用 GRPO（组内优势、比率裁剪、KL）加匹配损失；奖励含轨迹间平均距离、安全、前后周期一致性与车道保持。NAVSIM 扩展 PDMS 引导；推理采样多候选再评分选择。论文将安全写成指示函数，不能把它当可微硬约束或真实安全证书。
- Eq.23–24 每个未来时刻平均两两欧氏距离/平均位置向量范数，截断 1；它是归一化离散度而非成功率或校准概率，不能代替正确选轨。
- Bench2Drive base 数据 950 训练/50 开环验证，官方闭环 220 routes；NAVSIM v1 navtest 非反应式预测评估，v2 Navhard 有两阶段扰动观测；nuScenes 验证开环。表1 SparseDrive 44.54 DS/16.71% SR/0.21 Div.，DIVER 49.21/21.56%/0.35：SR +4.85 个百分点（+29.02% 相对）。专家特征蒸馏对照 DIVER DS68.90 SR36.75%，DiffAD DS67.92 SR38.64%。不能说所有指标 SOTA。
- 表2 NAVSIM v1 PDMS88.3 vs TransFuser84.0，多模态复现85.1，GoalFlow90.3；表3 NAVSIM v2 navtest EPDMS82.2 vs 76.7，DiffusionDriveV2 85.5；表4 navhard Stage1 26.8、Stage2 43.4，不能声称每阶段最好。表5 nuScenes 平均 Div. 0.21，DiffusionDrive0.15（相对 +40.0%，正文误写 61.5%）、SparseDrive0.13（+61.54%）；对应碰撞率 0.07/0.08/0.08%。表6 Adv-nuSc 三时点 DIVER 0.033/0.423/1.798%，均值0.7513%；SparseDrive 0.029/0.618/2.430%，均值1.0257%，正文称所有时域最佳及2.06%与表不符。以原表为准，不据舍入数字反推精确统计。
- 6s horizon 6s 碰撞1.91%，多样性0.75。消融在 4090 报告 41 FPS（基线56）；8×4090，nuScenes 20 epoch 11.39h、Bench2Drive 2 epoch 51.38h、NAVSIM v1 100 epoch 3.39h。作者报告，非实际车辆测试；夜间/稀有交互失败，正确选轨仍未解决。
- 独立算术检查：Eq.23–24 合成同轨、两轨、缩放、截断、置换共5项通过；表1/5/6 上述数值重算。非作者模型推理，也非公开代码复现。
