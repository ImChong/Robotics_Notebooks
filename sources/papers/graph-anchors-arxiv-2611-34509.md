# Graph Anchors：用图锚点做潜在世界模型的长程规划 / Long-Horizon Planning with Latent World Models via Graph Anchors

- **作者与机构：** Syed Nazmus Sakib 等（达卡大学、牛津大学、阿德莱德大学）
- **发表：** arXiv 预印本；arXiv:2611.34509v1
- **原文：** [摘要](https://arxiv.org/abs/2611.34509v1) · [PDF](https://arxiv.org/pdf/2611.34509v1)
- **官方项目：** [项目页](https://syed-nazmus-sakib.github.io/graph-anchors/) · [固定源码](https://github.com/syed-nazmus-sakib/graph-anchors/tree/82dc1f2fe40c0e2a4226d366de66dbf86a979a29)
- **核对范围：** 正文、实验主表与附录的评测设置、实现及局限；未复跑模型。
- **通读：** 已完成

表 1 同组起终点中，导航配置让 PointMaze-Medium（d=200）从 13% 到 85%，Large（d=400）从 8% 到 87%；Push-T（d=150）需接触配置才从 5% 到 71%，导航配置只有 30%。接触配置在 Large（另训检查点）反而只有 13%。作者附录报告 Large 的导航结果在重训检查点为 76%。

代码 MIT，发布了建图、策略封装、评测脚本及上游依赖入口；部分实验还依赖 LeWM 检查点和第三方数据。运行时序静态核对 graph_anchors/graph_policy.py 的 get_action 与内层规划器接口，未跑完整实验。

- **Wiki：** [节点](../../wiki/entities/paper-graph-anchors.md)
