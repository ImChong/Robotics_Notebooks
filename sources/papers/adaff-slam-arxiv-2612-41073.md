# AdaFF-SLAM: Dense Monocular SLAM with Adaptive Feed-forward Mapping

- **论文：** [arXiv:2612.41073v1](https://arxiv.org/abs/2612.41073v1) · [PDF](https://arxiv.org/pdf/2612.41073v1)，2026-12-24。
- **作者：** Lipu Zhou、Yaoyun Kang、Shengkai Sun、Junxiang Pang。
- **机构：** 北京航空航天大学仪器科学与光电工程学院、精密光机电一体化技术教育部重点实验室。
- **核对范围：** v1 PDF 9页，§I–V、图1–5、表I–VII、参考文献，无另附补充材料。原文代码标注将公开；截至收录未确认可运行官方代码。
- **通读：** 已完成

## 核读要点

- DPVO滑窗局部 BA 提供稀疏位姿和深度/三维点；VGGT 每8关键帧重叠子图预测内参、位姿、深度与点图，先深度求比例，再旋转，最后平移的 Sim(3) 对齐稀疏坐标系，经反投影生成局部点云。
- 相机 FoV、SO(3) 旋转、平移、深度 log ratio、按中值稀疏深度归一化点误差五项监督。各权重1，仅深度0.1。除旋转测地距离外用 Huber 核；稀疏关键帧移出 BA 后触发优化，VGGT aggregator 4–23块帧内/全局 attention LoRA r8、α16；首子图 A Kaiming B零，后续沿用，AdamW 每子图最多30次，lr1e-4→1e-5。
- 表I 局部 ATE 在子图各自 Sim(3) 对 GT 对齐后，VGGT→DPVO，Replica0.996→0.036cm、ICL1.708→0.129cm、EuRoC1.690→0.434cm；不是全局无尺度绝对定位。
- Replica CD4.06→3.38cm、F1 76.12→88.45%（基线分别 LingBot-Map2.0、ScaRF-SLAM）；ICL CD5.82→3.60cm、F1 70.39→83.19%，基线 MASt3R-SLAM；F1阈值5cm，保留信度前75%点，按轨迹 Sim(3) 对齐而非额外 ICP。EuRoC 真数据只定性展示稠密重建（无真值）。表IV 局部前后适配 Replica CD4.19→3.69、ICL5.35→4.86；表V 去点损失 CD3.86。
- RTX4090 表VII 稀疏40.15ms/帧，局部 mapping VGGT1565.50+对齐4.30ms；适配前向981.09、损失32.14、反向1646.43ms 每个优化阶段，作者解释异步重叠影响时间。不是每帧稠密25Hz；不提供端到端 p99、独立在线资源约束或控制验证。

[独立知识页](../../wiki/entities/paper-adaff-slam.md)
