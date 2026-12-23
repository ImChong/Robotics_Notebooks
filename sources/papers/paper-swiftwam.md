# SwiftWAM: Rolling Multi-Horizon Latent World-Action Models from Scratch for Real-Time Manipulation

- **原文：** [arXiv:2612.29342v1](https://arxiv.org/abs/2612.29342v1) · [PDF](https://arxiv.org/pdf/2612.29342v1) · [DOI](https://doi.org/10.48550/arXiv.2612.29342)
- **作者：** Hao Chen、Guodong Lv、Kewei Zhang、Wenbo Huang、Yintianrun Zhang、Daquan Zhou（通讯作者）。
- **机构：** 北京大学（Peking University）。v1 首页六位作者均标注同一机构。
- **版本：** v1，2026-12-17 提交。2026-12-23 复核。
- **核对范围：** PDF 共 23 页，正文 §1–6、图 1–8、表 1–10 和附录 A–C，重点复核滚动更新、各数据协议及真机统计。§4.2 与附录 A 使用不同的同步/异步差值口径，引用时保留原表数值。
- **通读：** 已完成
- **配套资源：** [项目页归档](../sites/swiftwam.md) · [代码归档](../repos/swiftwam.md) · [权重归档](../models/swiftwam.md)

## 原文要点

- **图 2、§3.1–3.3**：冻结视觉、语言编码，随机初始化世界模型与 Flow-IDM；两阶段世界模型训练先用主视角历史与文字，再加入当前腕视角；动作模块单独监督。冷启动四步，后续按跨度分配噪声后单步滚动。异步版先读上一轮平移的近端计划。
- **表 1–3、附录 A**：RoboTwin 2.0 C2R 以同轨迹 3D 重渲染比较同步 78.73%、异步 78.40% 与同数据微调 π₀.₅ 63.83%；官方 LIBERO-Para 标准数据同步 80.7%，合成数据异步 97.1%；MIKASA 五项隐藏线索任务 66.4% 来自 SwiftWAM-Hist 的 DINOv3-S 配置。
- **图 4、表 5–6、附录 A**：COBOT MAGIC 的 4090 延迟剖析分 BF16、编译 FP8、TensorRT FP8 三档。69 次任务试验使用各自配置，不能一并归到 30 Hz。表 5 的 0.63B 计入视觉编码器，语言嵌入离线计算。
- **图 5–8、表 7–10**：匹配消融显示远端槽的作用随容量和任务变化；使用专家未来帧可揭示视觉计划瓶颈；RoboTwin 官方评估循环、渲染去噪与未见种子检查基于另一份 73.17% 检查点。

以上为作者报告的结果，本次静态核对，未运行训练、仿真或真机。

**对 wiki 的映射**：[SwiftWAM](../../wiki/entities/paper-swiftwam.md)。
