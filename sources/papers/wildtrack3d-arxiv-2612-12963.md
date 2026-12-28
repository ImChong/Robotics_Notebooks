# WildTrack3D: Metric 3D Tracking in the Wild

- **类型：** paper
- **作者：** Weikai Huang、Jieyu Zhang、Sijun Li、Bowen Wen、Baicheng Wu、Gehao Zhang、Bharath Hariharan、Zhongzheng Ren、Ranjay Krishna
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.12963v1) · [PDF](https://arxiv.org/pdf/2612.12963v1)
- **发布日期：** 2026-12-08
- **核对范围：** 实际取得 v1 41 页 PDF（19,242,359 bytes），正文§1–7、附录 A–H、图1–11图注、表1–25与参考文献；2026-12-28 arXiv仍为v1。未运行完整模型。
- **通读：** 已完成
- **对应节点：** [WildTrack3D](../../wiki/entities/paper-wildtrack3d.md)

§2 SAM3.1身份与深度锚定几何记忆分离，Eq4对数深度残差，Eq6跨帧相对运动；A 输入1008，72网格、8帧2FPS训练，论文视频4轮。B四新数据与10转换数据，检验DROID一致性不是绝对精度。C测试2 FPS、SA-V伪GT不计均值、Objectron无深度、未见视频不等于未见所有图像。D消融及难例，E GAM动作头仿真、首次grounding不计入255ms感知均值，F另有17次/12段视频编辑实验（使用同模型重追评估，3D盒条件2D IoU .552对文本 .264），G相关，H远场、遮挡及速率限制。真实视频仅跟踪展示。
