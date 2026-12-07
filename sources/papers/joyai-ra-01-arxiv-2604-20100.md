# JoyAI-RA 0.1: A Foundation Model for Robotic Autonomy

- **类型：** paper
- **作者及机构：** Tianle Zhang 等；Joy Future Academy, JD，完整贡献名单见附录 A。
- **原文：** [arXiv:2604.20100v2](https://arxiv.org/abs/2604.20100v2)（2026-04-23）；[HTML](https://arxiv.org/html/2604.20100v2) · [PDF](https://arxiv.org/pdf/2604.20100v2)
- **项目页：** <https://joyai-ra.github.io/>
- **核对范围：** v2 PDF（22 页）及 HTML，覆盖 §1–5、附录 A–C；重点核对动作约定、三阶段目标、表 1–5 与 A–C、真机图 5 和评分细则。
- **通读：** 已完成
- **发布状态：** [公开展示页配置](https://github.com/JoyAI-RA/JoyAI-RA.github.io/blob/f73f87c7d3227d7801b9eebaa2f2f69bc30981d0/site.config.js) 无模型代码或权重入口；不以站点源文件替代机器人实现。
- **编号辨析：** [2604.13863](https://arxiv.org/abs/2604.13863) 属于 PostureObjectstitch；旧策展路径保留以兼容入链。

## 要点与证据

- §3.2–3.3：EgoLive 视频重定向后才提供相应机器人动作监督；可靠外参下使用相机坐标，并遮蔽缺失自由度。
- §3.4–3.5：视觉语言表征与流匹配动作专家分工；最终用目标数据只优化连续动作损失。
- §4、附录 B–C：RoboTwin 2.0 Easy/Hard 90.48%/89.28%，RoboCasa GR1 Tabletop 63.2%；AgiBot G1 六项任务均值 0.74，不能与仿真指标或同平台别的任务混为一谈。

## 对 wiki 的映射

- [独立论文详情：方法、评测和发布边界](../../wiki/entities/paper-sa-2604-13863-joyai-ra-0-1-a-foundation-model-for-robotic-auto.md)
