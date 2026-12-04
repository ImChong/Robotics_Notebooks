# Xiaomi-Robotics-U1: Controllable Multi-View Generation and Editing for Embodied Intelligence

- **类型：** 小米机器人技术报告，2026-12-01 提交，2026-12-02 修订 v2
- **作者：** Xinghang Li、Jiahang Cao、Jun Guo、Jingen Qu 等
- **机构：** 小米机器人（Xiaomi Robotics）
- **原文：** [arXiv 2612.01730v2](https://arxiv.org/abs/2612.01730v2) · [HTML](https://arxiv.org/html/2612.01730v2) · [PDF](https://arxiv.org/pdf/2612.01730v2)
- **PDF SHA-256：** `0de843d8c3a80768ad39d09339c3ac556d695be8d382bec961536825d607b0a0`
- **项目与发布：** [官方项目归档](../sites/xiaomi-robotics-u1.md) · [代码与权重归档](../repos/xiaomi-robotics-u1.md)
- **通读：** 已完成
- **核对范围：** v2 PDF 43 页，正文 §1–5、表 1–6、附录 A–E（训练参数、评分、仿真逐项数据、真机评分、编辑样例），交叉核对官方 HTML。

## 原文证据索引

- §2.1–2.4、附录 A：机器人同步三视图编辑、状态生成和通用生图共训；编辑训练用教师样本、仿真重渲染与自蒸馏，另做视觉语言模型评分的 GRPO。§2.5 与附录 A.4 记录 ScanAR 从 RL 检查点再适配。
- §2.6、附录 C–D：动作标签复用有前提，改动不得改变机器人姿态、接触和任务语义；原始/编辑帧以 0.5 概率替换。随机场景仿真成功数 40/900→147/900；真机分布外 5/45→37/45。作者同时报告阶段进度，不能当作完整成功率。
- 表 3–4、附录 B：七个数据集的 336 个编辑案例，单一 Gemini 4 Argon 评分；总体 6.56 对 Nano Banana 2.1 的 6.52，原内容保留反而为 6.38 对 6.74。
- 表 6：单 H20、BF16、512×512 单图、16 次，端到端 57.17→4.37 秒；多视角编辑总体分 6.56→6.28。不是三路编辑时延，也不是机器人控制时延。

- **沉淀到 wiki：** [Xiaomi-Robotics-U1](../../wiki/entities/paper-xiaomi-robotics-u1.md)
