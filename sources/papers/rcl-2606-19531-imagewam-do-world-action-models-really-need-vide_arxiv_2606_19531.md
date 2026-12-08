# ImageWAM

- **类型：** 论文原文
- **arXiv 与版本：** <https://arxiv.org/abs/2606.19531v1>
- **PDF：** <https://arxiv.org/pdf/2606.19531v1>

- **通读：** 已完成
- **核对范围：** 通读 arXiv:2606.19531v1 正文 §§1–5、表 1–7 与附录的编辑骨干、训练、时延及任务设置（表 8–12）。

## 原文核对

- 表 5 单卡 263 ms 应与同样只取单步缓存的 FastWAM 302 ms 一起比较。1081 ms 对应另一个显式视频基线。实机章节的试验总数和附录每任务次数表述不同，保留表 4 的逐任务比例。
- ImageWAM 用图像编辑预测任务相关未来状态，同时训练动作头。对照包含不同视觉骨干以及视频条件的 WAM。
- 对应条目：[ImageWAM](../../wiki/entities/paper-rcl-2606-19531-imagewam-do-world-action-models-really-need-vide.md)
- 源码运行入口：[yuyangalin-imagewam](../repos/yuyangalin-imagewam.md)。
