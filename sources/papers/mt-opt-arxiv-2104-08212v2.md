# MT-Opt: Continuous Multi-Task Robotic Reinforcement Learning at Scale

- **作者：** Dmitry Kalashnikov、Jacob Varley、Yevgen Chebotar、Benjamin Swanson、Rico Jonschkowski、Chelsea Finn、Sergey Levine、Karol Hausman。
- **原文：** [arXiv:2104.08212v2，18 页](https://arxiv.org/pdf/2104.08212v2)；[作者项目页](https://karolhausman.github.io/mt-opt/)。
- **通读：** 已完成
- **核对范围：** 正文 §§I–VIII、附录 §§X–XII 及其系统、奖励与机器人子节；算法 1，图 3、5–8、11、表 I–II、IV。区分固定离线数据的 12 项评测与引入 2 项新任务后的新增在线收集。
- **发布核对：** [官方 TFDS 数据说明](https://www.tensorflow.org/datasets/catalog/mt_opt)，[TFDS v4.9.9 数据加载器](https://github.com/tensorflow/datasets/blob/v4.9.9/tensorflow_datasets/robotics/mt_opt/mt_opt.py)（blob `3378ebca8db51e8384cc1758e631e0fed413951e`）分别读取 RLDS 轨迹和成功检测器标注，不执行论文训练与控制。本次未下载整库或启动作业。
