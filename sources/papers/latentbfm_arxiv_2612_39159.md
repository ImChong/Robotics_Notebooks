# LatentBFM: A Latent-Predictive Behavioral Foundation Model for Zero-Shot Humanoid Whole-Body Control

- **作者：** Zeru Zhao、Junhao Li、Yujun Liang、Yuzhi Jiang、Aoyang Li、Han Ding、Lijun Zhu（华中科技大学）
- **原文：** <https://arxiv.org/abs/2612.39159>；[PDF v1](https://arxiv.org/pdf/2612.39159v1)
- **日期：** 2026-12-23，arXiv 预印本
- **通读：** 已完成
- **核对范围：** v1 PDF 共 10 页，正文 I–VI、公式 1–14、图 1–6、表 I–III、致谢及参考文献；无附录。2026-12-25 检索未发现本论文官方项目页、训练/推理/部署代码、检查点；论文引述的 UFO 是对照组，不是 LatentBFM 发布。

## 原文要点

- III-A/B：非对称双路 TD-JEPA，在 256 维球面上学习 5 帧本体历史与特权运动学表征，用两路跨预测对方未来折扣特征，正交正则 η=0.1；任务向量经固定早期 replay 样本的动态二阶矩逆映射。
- III-C/D：姿态、8 帧跟踪和 reward readout 统一用同一最终参考矩阵；150,000 个查询状态上的 Boltzmann 平滑奖励权重与原始 OLS 对照；SLERP 与 CEM 只改变提示而非模型。
- IV：MJLab/G1 29 DoF、约 192M 步、LAFAN1 32/40 段，表 I 主比较的 UFO 使用全 40 段、官方 WR10。270/300 姿态保持、862 跟踪片段 8.02°、十速度指令 RMSE 0.1015 m/s、42 技能平均奖励 0.717。
- IV-D：G1 真机 50 Hz 本体编码器和冻结策略直出关节目标给 PD；29 个程序 46 次已完成执行（非综合成功率）；全程吊架且未测张力。三个完整动作匹配 50 Hz 步不重对齐，相关系数 0.970–0.986。
- VI：仍有 30/300 姿态失败、无视觉选落脚处、未评估抓握搬运、无闭环 latent 序列规划。未独立复现。

## 对 wiki 的映射

- [LatentBFM](../../wiki/entities/paper-latentbfm.md)
