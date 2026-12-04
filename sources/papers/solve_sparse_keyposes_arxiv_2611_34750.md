# SOLVE：稀疏有序关键位姿机器人智能体 / SOLVE: Sparse, Ordered Keyposes Make LLM Agents Versatile and Efficient Robot Manipulators

- **作者：** Xiang Li、Hongyu Zhou、Ya-Li Li、Tao Li、Rui Zhang、Junjie Lai、Weihua Zhang、Shengjin Wang
- **机构：** 清华大学（Tsinghua University）电子工程系、英伟达（NVIDIA）
- **版本：** arXiv:2611.34750v1，2026-11-25；沿用 v1 HTML 正文题名。
- **原文：** [摘要](https://arxiv.org/abs/2611.34750v1) · [PDF](https://arxiv.org/pdf/2611.34750v1) · [HTML](https://arxiv.org/html/2611.34750v1)
- **项目：** [作者项目页归档](../sites/solve-sparse-keyposes.md)
- **核对范围：** v1 正文方法、实验、局限，附录 A–F 的执行器、实验种子与预算、额外分析和案例；对照作者项目页。未运行策略或机器人。
- **通读：** 已完成

## 方法与证据

- §3：闭环 LLM 一轮调用一个工具，当前图像和上轮执行结果进入下一轮。移动命令容纳少量绝对末端关键位姿，执行器插值、规划并返回失败位置；深度工具只查询选定像素并返回来源标识。
- §3.2：在 57,534 条成功 DROID 遥操作中，对抓/放区段按位置 2 cm 和角度 10° 容差压缩；代表性统计是 96 个录制动作与约 6 个关键位姿。压缩不是策略训练。
- §4 与附录 B：RoboDojo 74.5% 是 GPT-6 Astra 的官方 seed 3 评测，以 42 项 × 50 回合计；表 5 消融用不同配置/口径，不应与主榜行相减。RoboLab 120 项各 5 回合，经验笔记前 79.8%、后 84.5%，写笔记使用不同布局。
- 附录 C.1：57,639 条成功轨迹经运动幅度和时长过滤剩 57,534 条；压缩结果反映几何冗余，并未验压缩后重放。见 [DROID 官方主页](https://droid-dataset.github.io/)。
- 补充对照：[RoboProbe v2](https://arxiv.org/abs/2609.24170v2)报告 GPT-6 Astra 逐步控制 22.48% SR、Score 28.97；[现行官方榜单与规则归档](../sites/robodojo-agent-solve-evidence-2026-12-04.md)独立于 v1 论文口径。
- 真机 UR12e 16 项 85 回合完成 75 回合，平均 6.6 分钟/回合；不使用预采任务示范、指南或经验笔记。任务包含观察人现场演示后再重建，因此「零样本」不是所有任务输入都没有可观察示范。

- **Wiki：** [SOLVE 独立详情](../../wiki/entities/paper-solve-sparse-keyposes.md)
