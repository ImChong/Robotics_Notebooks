# Revisiting Feature Prediction for Learning Visual Representations from Video

- **类型：** 原始论文 / 立场论文
- **论文：** <https://arxiv.org/abs/2404.08471>
- **核对日期：** 2026-12-25
- **版本：** arXiv:2404.08471v1（2024-04-15，PDF 标注日期）
- **通读：** 已完成
- **核对范围：** 23 页作者 PDF，§1–7、图1–9、表1–16、附录A–E（扩展相关工作、tokenization 与损失、预训练、冻结分类/检测及微调、多 clip、mask 消融）；官方 README、训练及 masking 源码和配置。
- **代码：** <https://github.com/facebookresearch/jepa>（CC BY-NC 4.0）
- **作者：** Adrien Bardes、Quentin Garrido、Jean Ponce、Xinlei Chen、Michael Rabbat、Yann LeCun、Mahmoud Assran、Nicolas Ballas
## 原文要点与证据边界

- §3 / Appendix B：16帧、时间 stride 4，224×224、tubelet 2×16×16，token grid 8×14×14=1568。目标 encoder 看全 clip，online encoder 看可见 patch；预测器用3D位置目标 token，L1 loss + stop-grad + EMA。
- 两种3D多块 mask：8个15%小块、2个70%大块，联合遮挡使空间掩码平均约90%，沿整个时间轴；每clip两张 mask 复用一次教师计算。VideoMix2M 源于多个公开视频集合（HowTo100M、Kinetics、SSv2 等）。
- Appendix C：ViT-L/H 224 batch3072，H384 batch2400，90k iterations，predictor 12 blocks、dim384、EMA0.998→1，A10080G BF16。源码 `reg_coeff: 0.0, loss_exp: 1.0` 与论文单一 L1 一致；代码仍含可配置方差正则但标准配置禁用。
- Table 6 H/16 384 frozen attentive probes：K400 81.9、SSv2 72.2、IN1K 77.4单层；两层 probe IN1K 77.9。不同分辨率/clip/探针不是同一协议。Table7 SSv2 5/10/50%监督标签 H384 54.0/59.3/67.9；不是无需下游标签。
- Appendix E 表12–16 多clip和 attentive probe 提升分类性能；Exp E.4 26种 mask 消融支持高时空遮挡和两个互补 mask。扩散解码是事后训练，定性连贯≠实测未来或动作可控性。
- 无机器人动作条件、真机导航/抓取测试；不应混淆 V-JEPA 2-AC。

## 对 wiki 的映射

- [独立详情](../../wiki/entities/paper-vjepa.md)
