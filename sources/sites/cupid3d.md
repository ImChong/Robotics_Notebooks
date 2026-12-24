# CUPID 官方项目及 CVPR 身份

- **项目：** <https://cupid3d.github.io/>
- **论文：** [arXiv 2510.20776 v2](../papers/cupid-arxiv-2510-20776.md)
- **代码：** [cupid3d/Cupid](https://github.com/cupid3d/Cupid)；[源码和权重核查](../repos/cupid3d.md)
- **核对日期：** 2026-12-24
- **核对范围：** 项目主页 HTML 正文、作者栏、链接、方法、组件对齐、多视角段落、可交互 3D 展示说明及 BibTeX；视频与三维展示未逐帧或逐物体独立跑模型。
- **通读：** 已完成

作者主页标注 CVPR 2026 Highlight，官方大会 [Program Guide p46](https://media.eventhosts.cc/Conferences/CVPR2026/CVPR_main_conf_2026_15.pdf#page=46) 517 号论文带 Highlight 标记。主页展示可切换相机及图像叠加的 3D 结果，并非承诺浏览器后台可跑任意输入。单视图为核心模型；多物体需要实例分割与全局深度先验，多视图通过共享 occupancy latent 融合属于方法扩展。实际发布实现的限制以 README / pinned code 为准（多物体仅明确支持无遮挡资产），不能将定性项目演示当作全遮挡和真机成功指标。

## 对 wiki 的映射

- [CUPID](../../wiki/entities/paper-cupid-3d.md)
