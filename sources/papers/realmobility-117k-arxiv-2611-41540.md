# RealMobility-117K: A Realistic Articulated Object Dataset via Aligning Video Motion with 3D Generation

- **原文：** [arXiv:2611.41540v1](https://arxiv.org/abs/2611.41540v1) · [HTML](https://arxiv.org/html/2611.41540v1) · [PDF](https://arxiv.org/pdf/2611.41540v1)
- **作者：** Puxin Yan、Hui-Ze Tan、Yuanzheng Zhao、Liu Liu、Hongyi Chen、Badi Li、Ruicheng Zhang、Sicheng Yu、Zhizhong Su、Wei Sui、Yi Ma、Yuan Liu、Yizhou Yu、Shenghua Gao。
- **机构：** 深圳河套研究院（Shenzhen Loop Area Institute）、香港大学（The University of Hong Kong）、地瓜机器人（D-Robotics）、地平线（Horizon Robotics）、TranscEngram、香港科技大学（HKUST）、中山大学（Sun Yat-sen University）、清华大学（Tsinghua University）、香港科技大学（广州）（HKUST Guangzhou）。
- **版本：** 2026-11-30，预印本 v1。
- **通读：** 已完成
- **核对范围：** arXiv v1 的第 1–7 节和附录 A–F，核对跨状态对齐、关节轴估计、人工验收、物性标注及表 1–4，另对照官方数据卡、文件树与发布仓。
- **数据：** [RealMobility-117K 数据卡归档](../datasets/realmobility-117k.md)。
- **仓库：** [官方仓核对](../repos/realmobility-117k.md)。
- **对应节点：** [RealMobility-117K](../../wiki/entities/paper-realmobility-117k.md)。

1. 第 3 节和附录 A：同一合成视频的若干关键状态各自重建，通过 UV 对齐、跨状态投票与轴拟合识别可动部件；内腔几何补全在纹理网格输出之前。
2. 第 4 节和附录 E：人工检查体素及网格结果；物性由 VLM 估计并复核，惯量和碰撞分解是后续导出步骤，不是物理测量。
3. 表 4：相同模型和训练协议，RealMobility 与 Articraft 各取 9,854 件，静止状态 gIoU 0.452 对 0.171。第 6.2 节的 Franka 示例是三种仿真交互，不是真机或全库抓取成功率。
