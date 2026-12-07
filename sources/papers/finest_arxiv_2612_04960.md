# FINEST：亚毫米机器人插入基准

- **英文标题：** FINEST: A Benchmark for Submillimeter Robotic Insertion with Exploratory Demonstrations and Force Feedback
- **论文：** [arXiv:2612.04960v1](https://arxiv.org/abs/2612.04960v1)，2026-12-03；[PDF](https://arxiv.org/pdf/2612.04960v1)
- **作者：** Pengwei Zhang、Weigang Xue、Shangxuan Zhang、Kailin Lyu、Mengyang Li、Yongwei Zhang、Yongen Zhao、Yiman Li、Jiazhe Wei、Xinpan Meng、Zhenghua Ma、Fang Deng、Hao Sun、Ce Hao、Long Cheng
- **项目：** [官方主页](https://awilekong.github.io/FINEST-Paper/) · [站点归档](../sites/finest.md)
- **代码：** [Awilekong/FINEST](https://github.com/Awilekong/FINEST) · [仓库归档](../repos/finest.md)
- **通读：** 已完成
- **核对范围：** arXiv v1 的 §§I–V、图 1–6、表 I–V、结论和参考资料；对照正式项目页、仓库 release scope／research design 和训练入口。

1. §III：固定回合目标观测扰动触发接触纠偏；保留成功回合中的恢复前缀，映射到实体方法节。
2. §IV-A/B、表 III：从已抓牢起始；同预算、每任务独立训练，π₀.₅ 的十任务宏平均 15.5%→72.3%，映射到评测节。
3. §IV-D/E、表 V：仿真与实体实验分开，三项真机任务的两因素对照最高 66.7%；区分测量 F/T 和动作，映射到工程实践与评测。

**对应节点：** [FINEST](../../wiki/entities/paper-finest.md)
