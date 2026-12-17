# KV-SLAM 原文归档

- **作者：** Shuyuan Zhang、Yuzhou Cheng、Marwan Taher、Andrew J. Davison（Imperial College London）。
- **版本：** [arXiv:2612.00050v1](https://arxiv.org/abs/2612.00050v1)。
- **核对范围：** [v1 全文](https://arxiv.org/html/2612.00050v1) 的局部缓存、历史支持视角、建图与闭环、表 1–6、局限、初始化及补充实验，以及[官方项目页](https://booksource1.github.io/kv-slam/)。
- **通读：** 已完成
- **源码：** 2026-12-17 官方项目页 Code 不是可点击入口；未核实公开的 KV-SLAM 实现。基础模型公开与系统代码公开是两件事。

局部 KV 缓存仅供有限历史帧的高频查询，长期关键帧图可重新提供历史上下文。作者报告单 RTX 4090 上 7-Scenes 34.9 FPS，KITTI 8.0 FPS；重访同次建图中的区域不等于跨会话地图合并。
