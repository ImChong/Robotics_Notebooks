# GaussianWorld

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2412.10373v1>
- **PDF：** <https://arxiv.org/pdf/2412.10373v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2412.10373v1 正文 §§1–5、表 1–5 及附录 A–C 的统一演化层和额外实验。

## 原文核对

- nuScenes 同一对照中，表 1 的 mIoU 为 22.13，表 2 的资源对照为 21.87 且单卡 228 ms。这两表来自不同配置。消融中不补新区域会导致训练崩溃，静态区域仍有跨帧不一致。
- GaussianWorld 显式区分自车运动、动态物体运动和新区域进入视野，以高斯更新流式占据。nuScenes 的 mIoU 与端到端控制成功属于不同指标。
- 对应条目：[GaussianWorld](../../wiki/entities/paper-sa-2412-04380-gaussianworld-gaussian-world-model-for-streaming.md)
- 源码运行入口：[zuosc19-gaussianworld](../repos/zuosc19-gaussianworld.md)。
