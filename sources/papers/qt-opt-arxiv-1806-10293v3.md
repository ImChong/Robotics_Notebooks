# QT-Opt: Scalable Deep Reinforcement Learning for Vision-Based Robotic Manipulation

- **作者：** Dmitry Kalashnikov 等。
- **原文：** [arXiv:1806.10293v3，23 页](https://arxiv.org/pdf/1806.10293v3)；[Google Research 作者文章](https://research.google/blog/scalable-deep-reinforcement-learning-for-vision-based-robotic-manipulation/)。
- **通读：** 已完成
- **核对范围：** 正文 §§1–7、附录 A–F；§4 异步架构、CEM 两轮与截断双 Q、§5 相机和附加低维状态、§6 表 1 两种真机协议、附录 A/C 真机与仿真消融、附录 D–F 动作和分布式任务范围。
- **发布核对：** [Tensor2Robot QT-Opt critic](https://github.com/google-research/tensor2robot/tree/034f49c435168151930c6a07abea48b0df58b74b/research/qtopt)，静态读 README、`t2r_models_test.py`、`t2r_models.py` 与 `networks.py`。README 明确未公开 Bellman 目标进程和真实数据；mock critic 测试不是抓取闭环。
