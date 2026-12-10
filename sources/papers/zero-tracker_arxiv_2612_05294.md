# Zero-Tracker: Enabling Zero-Shot Cross-Embodiment Humanoid Whole-Body Tracking via Dual-Space Jacobian Transformers

- **作者：** Yifei Huang、Yazhao Yang、Zhihui Cai、Xiaolong Wu、Weijia Li、Tianle Shi、Ji Jin、Zihao Liu、Jianzhuang Zhao、Songlin Dong、Xinyuan Chang、Yihong Gong、Dian Shen、Zhiheng Ma。
- **机构：** 东南大学、南方科技大学、香港理工大学、深圳大学、深圳理工大学、西北工业大学、Primotion、西安交通大学。
- **版本：** arXiv:2612.05294，2026-12-03 首发，2026-12-09 修订 v2。
- **原文：** [v2 摘要](https://arxiv.org/abs/2612.05294v2) · [HTML](https://arxiv.org/html/2612.05294v2) · [PDF](https://arxiv.org/pdf/2612.05294v2)。
- **项目：** [作者项目页](https://zero-tracker.github.io/) 有真机视频、仿真榜单和 MuJoCo WASM 浏览器演示；未见策略源码或 checkpoint 下载。
- **核对范围：** v2 正文 §1–6、表 1–2 与附录 A–E 的推导、训练、逐机结果、消融、缩放及真实 G1 部署协议；另查阅项目页公开入口。
- **通读：** 已完成

## 核对与取舍

- 无需目标本体训练回合或更新权重，不等于无须本体描述、物理参数、锚点对应及原厂伺服接口。
- 未见本体仿真、单台真实 G1、仿真中理想尺度缩放和 OpenLoong 微调是四种不同证据。
- 局部准静态耗散论证不是冲击全过程的安全定理。

## 对 wiki 的映射

- [Zero-Tracker 论文详情](../../wiki/entities/paper-zero-tracker.md)
