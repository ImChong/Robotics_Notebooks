# Reliable and Diverse Robotic Pen Spinning via Guided Model-to-Policy Refinement

- **来源：** arXiv:2611.41908v2，2026-12-01 修订（UTC）；v1 于 2026-11-30 提交。
- **作者：** Xueyi Liu、Haozhe Cui、Xizhe Feng、He Wang、Li Yi。
- **原文：** [arXiv 摘要](https://arxiv.org/abs/2611.41908v2) · [PDF](https://arxiv.org/pdf/2611.41908v2) · [原文 HTML](https://arxiv.org/html/2611.41908v2) · [项目主页](https://robopser.pages.dev/)
- **核对范围：** 79 页 v2，与此前核读的 v1 逐词比较文本；复核结果、方法和 S1–S2 补充，另读项目页演示类别、轨迹可视化与开放入口。2026-12-04 核对。
- **通读：** 已完成

## 阅读定位

- 结果及方法全文；补充 S1–S2 接触补偿、硬件、控制及独立计分。
- 数据与实现边界：训练显式利用真机交互和人工引导，不是纯零样本迁移。动作捕捉和装置条件限制外推；所引用的手 SDK 或仿真仓不是本文的完整发布。

- **项目页交叉核对：** 标题、作者和名义任务与 RoboPSer 一致；顶部 arXiv 链接实际指向独立的 [ADEPT](https://arxiv.org/abs/2608.19182)。若要引用 RoboPSer，请用本页 2611.41908v2。Code 标记待发布；视频和可交互轨迹不是训练代码、权重或完整数据集。
- **适配与评测口径：** 论文 v2 表 S24 给出每种变体 250–500 条追加真机训练 rollout；项目页小节写 200–500。指标以固定版本论文表格为准；项目演示中的轨迹规模和长运行不要并入每任务 50 次的正式计分。
