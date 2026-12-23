# Nav2Manip 官方项目页

> 来源归档（site）

- **标题：** Nav2Manip: Bridging Long-Horizon Navigation and Physical Manipulation with a Unified Model
- **类型：** site
- **链接：** <https://pku-epic.github.io/Nav2Manip-Web/>
- **论文：** [arXiv:2612.20732v1](../papers/nav2manip-arxiv-2612-20732.md)
- **机构：** 北京大学、清华大学、银河通用机器人（Galbot）
- **入库日期：** 2026-12-23
- **核对范围：** 官方页面完整可读正文、Method/Benchmark/Results/Real World 图表，公开 data.js、main.js 与记录索引；不宣称逐帧审查视频或运行机器人。
- **通读：** 已完成

## 发布边界

截至入库日，页面头部 Code 与 Benchmark & Data 均为 Soon；无可点击官方训练/部署仓库、模型权重、数据集链接。论文承诺发布基准、数据和模型。项目页的交互式时间记忆和协方差演示不是策略可运行实现。

- [data.js](https://pku-epic.github.io/Nav2Manip-Web/assets/js/data.js)：表1–3、场景统计与28个选录视频条目。四个场景 FamilyMart/Bedroom/Living Room/Rest Area 成功率48/68/56/60%，分别12/17/14/15次（每场景25次）。
- [main.js](https://pku-epic.github.io/Nav2Manip-Web/assets/js/main.js)：掩码热图、按论文公式计算34维时间特征及均匀抽样历史；CANF 二维分布图使用手工设定均值/方差/相关系数，仅说明概念，未载入学得的权重。
- 视频展示分场景、不同语言目标、移动物体及连续三个指令的例子；选择性展示不等于未删减100次实机测评或政策实际回归测试。交互是视频播放和图表示意，不是可控仿真。

## 对 wiki 的映射

- [Nav2Manip](../../wiki/entities/paper-nav2manip.md)
