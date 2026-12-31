# HandCrafter: Monocular 3D Hand Motion Reconstruction with Multi-View Video Diffusion Priors

- **原文：** [arXiv:2612.45443v1](https://arxiv.org/abs/2612.45443v1)（2026-12-28）；[HTML 全文](https://arxiv.org/html/2612.45443v1)
- **作者：** Zimu Zhang、Chenghong Li（共同一作）、Ziming Quan、Lingwei Dang、Wei Min、Yebin Liu
- **机构：** 清华大学、华南理工大学、Shadow AI
- **项目页：** [HandCrafter](https://handcrafter-project.github.io/)
- **核对范围：** §1–5、表1–6、图1–5、附录 A.1–A.10（损失、训练、数据构建、presence-aware 指标、成本、遮挡分层及补充消融）以及项目页演示和资源按钮；2026-12-31 核对。
- **通读：** 已完成

## 核心摘录

1. §3.1–3.4：给定单目 HOI 视频及相机内参，VGGT-Omega 几何反投影至动态点云并 warp 至指定目标视角；Wan2.1-T2V-1.3B 的 DiT 增加 Plücker camera adapter 与同时间跨视角 attention，第15层复制压缩的视频特征给并行手分支；双解码器分别聚合跨视角手关节旋转/形状/存在置信度，并由逐视角分支输出全局旋转及通过腕、五 MCP 的二维锚点和深度求平移。每个时间 latent 对应四帧，八查询表示四帧左右手。
2. §3.5、A.1–A.3：阶段 I 五类带标注多视角 HOI 共7,986 clips，另 SynCamVideo 3,401、HOIGen-1M 清洗后15,736。后者利用几何与视图采样再投影制造退化→原图监督，不是多视角真值。49帧、640×480；阶段 I 三天，阶段 II 冻结视频支路、单视角两天与多视角三天，8×A100 80GB，学习率1e-4；最多4个新视角且与输入夹角≤85°。
3. §4、A.4、A.6：ARCTIC F1 0.9960、MPJPE-p 14.02 mm、PA-MPJPE-p 6.57 mm、CT-p 0.1593 m；严重遮挡（至少一手在≥50%帧遮挡≥90%）F1 0.9976、MPJPE-p 11.21 mm，对比 HaPTIC 0.7698、55.49 mm。HO-Cap 全方法均未训练，F1 0.9801、PA-MPJPE-p 8.27 mm、CT-p 0.0652 m，但 MPJPE-p 21.09 mm 高于 HaPTIC 20.20 mm。presence-aware 指标包含漏检惩罚；wrist-aligned MPJPE 不测绝对平移，CT-p 才是相机系平移误差。
4. A.5、A.7–A.10：所有手姿评测只需一次去噪前向，视频生成质量仍受去噪步数影响。V=1/2/3 新视角预处理分别8.98/7.62/6.61 FPS、峰值13.23/13.26/13.30 GB；主干27.81/17.88/12.90 FPS，峰值8.73/9.60/10.47 GB；分阶段值非端到端加速承诺。重训 ViDiHand 的 ARCTIC CT-p 0.0549 m 低于 HandCrafter；HO-Cap PA-MPJPE-p 7.70 mm 优于 8.27 mm。强遮挡结构推断仍非真实观测、论文明确大相机运动尤其 egocentric 是限制；未验证机器人动作重定向、接触力及策略成功率。

## 对 wiki 的映射
- [HandCrafter](../../wiki/entities/paper-handcrafter.md)
- [官方项目页核查](../sites/handcrafter.md)
