# DGSfM 官方项目页

- **类型：** site
- **链接：** [DGSfM](https://dgsfm.github.io/)
- **论文：** [arXiv:2607.09507v3](https://arxiv.org/abs/2607.09507v3) · [论文归档](../papers/dgsfm-arxiv-2607-09507.md)
- **代码：** [sithu31296/DGSfM](https://github.com/sithu31296/DGSfM) · [源码归档](../repos/dgsfm.md)
- **会议：** [ACCV 2026 官方 Best Paper Award](https://accv2026.org/awards/)
- **核对范围：** 2026-12-28 实际获取官网 HTML，方法流程、3D viewer 控件、量化评测说明、定性展示、BibTeX 与官方获奖信息；另核对官网 project.js（12 个 PLY 路径、相机元数据及官方论文和代码入口）；部分动态内容仅是 JavaScript 加载入口，未逐个载入演示点云或执行浏览器渲染。
- **通读：** 已完成

官网以任意视角图像输入、单目深度+对应、相对位姿和图过滤、全局重建与 COLMAP 输出四阶段说明方法；提供交互式点云与相机锥浏览，可加载本地 PLY 和 cameras.json，页面声称本地文件不离开浏览器（本次未测试）。网站图表链接仍指向 v1，正文使用更新 v3 PDF。官方会议独立证实 Best Paper Award。已经发布源码与复现配置，但须从第三方获取模型权重、编译依赖与数据，未把展示点云当作自己复现。

- **对 wiki 的映射：** [DGSfM](../../wiki/entities/paper-dgsfm.md)
