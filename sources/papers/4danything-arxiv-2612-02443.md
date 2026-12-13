# 4DAnything: Generalizable Feed-Forward 4D Reconstruction In-The-Wild

> 来源归档（paper）

- **原文：** [arXiv:2612.02443v2](https://arxiv.org/abs/2612.02443v2) · [HTML](https://arxiv.org/html/2612.02443v2) · [PDF](https://arxiv.org/pdf/2612.02443v2)
- **作者：** Nathalie Claire Chang、Yehonathan Litman（共同一作）、Xiaoxuan Ma、Nicolás Ugrinovic、Fernando De la Torre、Kris Kitani、Shubham Tulsiani。
- **机构：** 卡内基梅隆大学（Carnegie Mellon University）。
- **项目页：** <https://4danything.github.io/>
- **代码：** <https://github.com/nathalie000/4DAnything>
- **核查日期：** 2026-12-13。
- **通读：** 已完成
- **核对范围：** v2 正文 §1–5、表 1–4 和附录 A–C 中的训练、评测与用户研究口径。
- **对应节点：** [4DAnything](../../wiki/entities/paper-4danything.md)

## 核对要点

- §3：跨帧注意力与共享初始噪声让逐帧潜表示更一致；解码汇合成共享高斯集合，再用逐帧形变和相机空间位姿生成动态物体。
- §3.3、表 2：真实视频的离线优化重建用于伪监督，保留真实序列 80,019 条；混合后共 97,806 条。偏好后训练不等于用真实 4D 标注监督。
- §4、表 1：Syn4D 的 4D Chamfer distance 为 0.184；39 段实景视频无 4D 真值，EPE 参照 CoTracker3 的 2D 轨迹。8 帧耗时 2.7 分钟，对照 Lift4D 约 30 分钟、Motion 3-to-4 为 1.8 分钟。
