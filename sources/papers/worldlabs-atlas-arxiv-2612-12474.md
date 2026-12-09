# Atlas：从重建到生成的自回归视图合成 | Atlas: Autoregressive View Synthesis from Reconstruction to Generation

- **类型：** paper / official technical report
- **作者与机构：** Atlas Team（World Labs），Keunhong Park、Justin Johnson、Ben Mildenhall 为项目负责人。
- **原文：** [arXiv:2612.12474v1](https://arxiv.org/abs/2612.12474v1) · [PDF](https://arxiv.org/pdf/2612.12474v1) · [HTML](https://arxiv.org/html/2612.12474v1) · [World Labs 官方发布说明](https://worldlabs.ai/blog/atlas-paper)。2026-12-08。
- **核对范围：** arXiv v1 正文 §§1–5、附录 A–K；重点交叉核对相机与时间条件、采样/蒸馏、四类评测和消融设置，并核对官方发布页的开放计划。
- **通读：** 已完成

| 原文位置 | 核对要点 | 知识映射 |
|---|---|---|
| §3、附录 A–C | 图像逐帧自回归；RICE 在 patch 级注意力编码相对相机；时间用 RoPE；可选尺度锚；训练 14B 主模型、5B 消融。 | 机制 |
| §4、附录 E–G 与 J | 新视图重建、相机可控视频、Atlas-3D 深度与高斯重建、动态重建与生成各有不同实验协议；有无真值位姿不能混比。 | 评测 |
| §5、附录 H–K | 递归生成会漂移；分层 rollout 能减轻而不能消除；高帧率闪烁，且报告模型不预测相机位姿。 | 局限 |
| 官方发布说明 | Web 应用与 API 在 11 月已上线；技术报告 12 月发布，模型源码和权重计划 2027 年初发布，不能由按钮或公开客户端仓库推定已开放。 | 工程实践 |

- **对 wiki 的映射：** [Atlas 模型详情](../../wiki/entities/atlas-world-model.md)
