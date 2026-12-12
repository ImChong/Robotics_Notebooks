# 相机到四足位姿估计（arXiv:2610.36599）

- **核对范围：** [arXiv 2610.36599v1 PDF](https://arxiv.org/pdf/2610.36599v1)，共 17 页；核对正文 §1–6、相关表图及参考文献。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Camera-to-Quadruped Robot Pose Estimation from Sequential Images
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.36599>
- **PDF：** <https://arxiv.org/pdf/2610.36599>
- **作者：** Hwang, Seobin, Beom, Ji-Seong, Cho, Yeong-Jun
- **arXiv 评论栏：** （无）

- **入库日期：** 2026-11-02
- **一句话说明：** 基于序列图像的外部相机—四足机器人姿态估计。

## 开源状态

- arXiv 摘要页与评论未见代码或项目页链接（仅核对 arXiv 摘要页，不代表未发布）（2026-11-02，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.26-10.30前沿论文动态】人形／四足33篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-26_30.md)
2. **周报所述问题：** 外部单目相机观察四足机器人时，腿部对称、自遮挡和关节持续运动会造成关键点匹配歧义。
3. **周报所述创新点：** QuadPose 从视频估计六自由度基座位姿和 12 个关节角，并构建首个外部相机四足姿态基准 QuadSyn；推理速度约 33 FPS。
4. **arXiv 摘要（英文节选）：** Quadruped robots are increasingly deployed in hazardous environments such as disaster response and facility inspection, where external-camera monitoring is essential for safe operation. This setting is challenging because quadrupeds are articulated systems with time-varying leg joints, leg symmetry, and frequent self-occlusions, which make keypoint correspondence ambiguous. Moreover, no public benchmark exists, making quantitative comparison difficult.

**对 wiki 的映射**

- [paper-camera-to-quadruped-pose-estimation](../../wiki/entities/paper-camera-to-quadruped-pose-estimation.md)

## 复核补记 · 2026-12-12

- QuadSyn 仿真以有标注关节作定量比较，QuadPose 的 PCK@2.5 px 为 92.18%，ADD@20 cm 为 85.94%；真实 Harper 只做定性展示，没有相同 3D 真值。
- 应用时先核对已知运动学、外部相机、腿编号和标定，再分开度量像素点误差与关节状态误差。采用连续 RGB 不是本体估计或行走控制。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-camera-to-quadruped-pose-estimation.md)。
