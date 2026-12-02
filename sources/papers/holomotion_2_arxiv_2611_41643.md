# HoloMotion-2 Technical Report

- **类型：** 论文预印本
- **版本：** arXiv:2611.41643v1，2026-11-30
- **作者：** Liu Liu、Xihan Ma、Lulu Cao、Xuyuan Miao、Bo Zhang、Zhengchen Wu、Min Du、Kaihui Wang、Yucheng Wang、Zhizhong Su
- **机构：** 地平线（Horizon Robotics）HoloMotion 团队
- **原文：** [摘要](https://arxiv.org/abs/2611.41643v1) · [PDF](https://arxiv.org/pdf/2611.41643v1) · [HTML](https://arxiv.org/html/2611.41643v1)
- **项目页：** [官方主页](https://horizonrobotics.github.io/robot_lab/holomotion_2/) · [核查归档](../sites/holomotion-2.md)
- **官方仓库：** [HorizonRobotics/HoloMotion](https://github.com/HorizonRobotics/HoloMotion) · [开放范围核查](../repos/holomotion-2.md)
- **核对范围：** 对照 v1 全文 PDF 24 页及 HTML，覆盖正文与附录 A–D；重点核对指令坐标与时间、蒸馏与世界模型训练、表 2–6 的评测口径与表 15 的算力边界。
- **通读：** 已完成

## 原文要点

- §3、附录 B：把目标部位、时刻和位姿组织成带掩码的约束；同一策略滚动输出状态—动作序列，只执行首个动作。见[核心机制](../../wiki/entities/paper-holomotion-2.md#核心机制)。
- §4、附录 A/D：HumanTracker 的类均成功率和总体成功率不是同一指标；MotionChallenge 的对齐误差也不能代替完成率。公开的是论文数据统计，不是完整处理后的训练数据。
- §5.1：G1 真机家务任务使用 HoloBrain-0.5 产出稠密指令、HoloMotion-2 执行，报告组合系统成功率。不能把它当作自然语言直接驱动底层或稀疏指令真机成功率。
