# LatentSurflo: Generative Model of Consistent 3D Surface Flows

- **类型：** paper
- **论文：** [arXiv:2612.29386v1](https://arxiv.org/abs/2612.29386v1) · [PDF](https://arxiv.org/pdf/2612.29386v1)
- **项目页：** https://anttwo.github.io/latentsurflo/
- **预告仓库：** https://github.com/Anttwo/LatentSurflo
- **机构：** 法国国立桥路学校（École Nationale des Ponts et Chaussées）、Kyutai、加州大学伯克利分校（UC Berkeley）
- **作者：** Antoine Guédon、Nicolas Dufour、Thibaut Loiseau、Angjoo Kanazawa
- **日期：** 2026-12-17
- **核对范围：** 原始 v1 PDF 25页，正文 §1–5、图1–12、表1–6、参考文献及附录 A–F（图13–18、表7–11），并核查项目页和仓库开放说明。
- **通读：** 已完成

## 技术摘录（归纳）

- §3/App.A：旧 Surflo 回归同一个 latent 后独立采点会采到多个合理表面的混合；LatentSurflo 先生成一份场景假设、再在条件分布上采点。Dora v1.1 场景 AE 输入65,536定向点，512/1024/2048 tokens，各64维；共享 trunk、TSDF 头和新增点流。TSDF提供法向与正则，不需密集体素求零面来采点。22k+22k更新，4 H100，约8h。
- §3/App.B：冻结 VGGT-Ω 或 VGGT，patch 取4/11/17/23层，加预测三维点的 crop-aware Fourier code；16层宽768 latent flow，248M（可选MoGe-3加69M），400k更新，4 H100，59.1h 是含MoGe-3变体的最终训练时间。图像条件下用CFG在K×64 latent生成场景。度量以首相机框架、预测点中位距离场景尺度s，非测量绝对尺度。
- §3/App.C–D：默认半径1、3、5的嵌套球形crop重叠融合，小范围高细节。单 latent和300k点H100 14.0s（1图）/15.8s（16图），50/100步latent/point flow，12.6GB；非整个多crop网格时间。TSDF求零面或生成型mesher，TRELLIS.2稀疏结构由点占据构建，冻结1.3B shape transformer，每分辨率新增201M参数、DINOv3/多视相机特征及可选MoGe-3；每crop A100 512³约1min，1024³额外1.5min。
- §4/App.E–F：8个数据集单图，6个数据集2/4/8/16视图。单图伪真值0.1% F1 15.8 vs Surflo14.3；真实/合成13.9 vs9.7；伪真值0.3%却37.9低于Surflo40.7。16视图F1 32.1/59.3 vs 21.1/51.1，点云spread0.29 vs1.00（千分之一GT对角线）。同一场景 latent 在留出DL3DV crop16视图点45.4、TSDF mesh35.5、1024³ mesh42.0（F1@0.1%）；单图点22.6、生成mesh17.3。配准使用GT相机/尺度拟合并ICP，非零样本米制精度。单图MoGe-3在真实/合成GT紧阈值F1更高19.5 vs13.9，本文在宽阈值完整性更好。
- §5：冻结骨干失败、远处细结构、mesher无法补点云缺失面、训练GT伪真值造成透明/天空错误。不同seed隐藏面变化为合理猜测而非实测。

- **对 wiki 的映射：** [LatentSurflo](../../wiki/entities/paper-latentsurflo.md)。
