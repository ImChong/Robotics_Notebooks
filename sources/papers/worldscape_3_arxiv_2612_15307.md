# WorldScape 3.0：面向开放交互的实景约束智能体世界模型 / WorldScape 3.0: Reality-Grounded Agentic World Models for Open-Ended Interaction

- **类型：** paper（arXiv 预印本）
- **原文：** [arXiv v1](https://arxiv.org/abs/2612.15307v1) · [PDF](https://arxiv.org/pdf/2612.15307v1) · [HTML](https://arxiv.org/html/2612.15307v1)
- **项目页：** <https://manifoldai-research.github.io/worldscape-V3-preview/>
- **作者：** Jianjie Fang、Xin Zhang、Peizhi Tang（共同贡献），Zhiheng Zheng 等；Chen Gao、Yong Li 通讯
- **机构：** 清华大学、Manifold AI、中关村学院、哈尔滨工业大学、浙江大学
- **版本：** v1，2026-12-09 UTC（北京时间 12 月 10 日）
- **核对范围：** arXiv v1 37 页（场景表示与编译、资产复用、数据/渲染/记忆、多用户交互、演示、局限与参考文献），并对照官方预览项目与网页源码。
- **通读：** 已完成
- **一句话说明：** WorldScape 3.0 用可执行、可版本化的白盒场景连接多模态建场、物理模拟与因果神经渲染；公开网页预览不含论文后端。

## 原文核对与 wiki 映射

1. **白盒建场（§3、图 7）**：单图、单目视频或文本输入，经多模态建场、几何感知及确定性检查，形成可版本化的度量场景表示。对 wiki 的映射：可执行场景。
2. **物理与成像（§4）**：共享权威物理状态，各视角用深度和法线条件渲染；视角缓存与语义记忆不取代世界状态。表 2 中开放域视觉监督不等于执行命令标签。对 wiki 的映射：分层管线与数据边界。
3. **证据（§3.2.2、§5–6）**：小规模资产复用案例比较三个 81 帧片段，平均 58.8→38.5 分钟，累计工具调用 801→629；项目宣称神经渲染超过 30 FPS。第 5 节是虚拟场景交互而非真机部署。对 wiki 的映射：性能口径与可复现性。

对应 [论文详情](../../wiki/entities/paper-worldscape-3.md)、[项目页归档](../sites/worldscape_3.md)、[预览源码归档](../repos/worldscape_3_preview.md)。
