# TouchHub: Tactile Retargeting from Human Gloves to Dexterous Hands without Retraining

- **类型：** paper（arXiv 预印本）
- **链接：** <https://arxiv.org/abs/2612.07347v1>
- **PDF：** <https://arxiv.org/pdf/2612.07347v1>
- **项目页：** <https://touchhub2027.github.io/>
- **作者：** Junhao Gong、Jiawei Lin、Chenze Yu、Chuqiao Lyu、Xiaojun Liang、Wenbo Ding
- **机构：** 清华大学、鹏城实验室、哈尔滨工业大学
- **日期：** 2026-12-04（首次提交）
- **核对范围：** v1 正文与补充材料 A–D，重点对照表 2–4、算法 1–2、表 7 和官方演示页。
- **通读：** 已完成
- **开放边界：** 官方项目页是交互展示，未见可核实的实现、权重或本研究数据下载入口；正文引用的外部数据并非 TouchHub 数据发布。
- **Wiki：** [TouchHub](../../wiki/entities/paper-touchhub.md)

作者将源和目标传感器布局配准到同一 MANO 表面，再分别修复接触轮廓及标定触觉强度。表 3 的完整预算条件覆盖 2 种手 × 3 个任务；官网汇总相同 6 列的平均成功率为 93.3%，区域编码对照 62.3%。附录 D 明确每个手型／任务独立训练策略，且源触觉在训练前离线转换；无需重训指映射器接入新传感器，不是所有策略都无需训练。
