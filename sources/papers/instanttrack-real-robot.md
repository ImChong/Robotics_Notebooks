# Physics-Aware Retargeting and Minute-Scale Motion Tracking on a Real Robot

- **类型：** paper
- **作者：** Huy Quang Dao、Le Chuong Nguyen（共同贡献）；独立工作，论文未声明机构归属
- **版本：** arXiv:2612.09601v1，2026-12-06
- **原文：** [arXiv](https://arxiv.org/abs/2612.09601v1) · [PDF](https://arxiv.org/pdf/2612.09601v1)
- **项目页：** [官方真机页归档](../sites/instanttrack-real.md)
- **代码：** [真机研究分支归档](../repos/instanttrack-real.md)
- **核对范围：** 通读 6 页，含 §1–5、图 1–5、表 1、代码声明及参考文献；对照官方网页和固定提交的公开日志。
- **通读：** 已完成

1. §2 将电机摩擦和自碰撞代理同时用于物理重定向与模拟训练；重定向阶段仍有小的残余根部外力。对 wiki 的映射：[核心原理](../../wiki/entities/paper-instanttrack-real-robot.md#核心原理)。
2. §3、图 2–4、表 1：两种物理重定向使用同一 15 分钟训练配方。机器人模型参考数据的 20 ms 延迟仿真存活为 28/28，对照为 23/28；按全部七段动作及九个条件计，分别为 240/252 和 229/252。对 wiki 的映射：[评测与证据](../../wiki/entities/paper-instanttrack-real-robot.md#评测与证据)。
3. §2.3、§3–4：29 自由度 G1 实机只展示七个小范围动作片段；机载推理和低层命令分别为 50 Hz、1 kHz，不宜把仿真存活率当成真机成功率。对 wiki 的映射：[工程实践](../../wiki/entities/paper-instanttrack-real-robot.md#工程实践)。
