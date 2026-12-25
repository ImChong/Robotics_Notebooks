# Dream to Control: Learning Behaviors by Latent Imagination

- **类型：** paper
- **原始出处：** [arXiv PDF](https://arxiv.org/pdf/1912.01603v3) · [OpenReview](https://openreview.net/forum?id=S1lOTC4tDS) · [作者项目页](https://danijar.com/dreamer/)
- **固定源码：** [公开实现 `56d4d44`](https://github.com/danijar/dreamer/tree/56d4d444dfd0582b0e79dab80aebbea74c0ce40d)
- **核对范围：** 正文 §1–7、附录 A–G（超参数、推导、替代表征、任务细节、对照曲线与逐任务分数）；源码入口静态核对，未训练或运行仿真。
- **通读：** 已完成

## 关键证据

图 6／附录 G 的 20 项像素连续控制，5 个随机种子：Dreamer 500 万环境步平均 823.39，PlaNet 同等步数 332.97，D4PG 用 1 亿步为 786.32；D4PG 对照未列两项 Quadruped 成绩，不把汇总当成每项都领先。连续配方 H=15 与离散任务 H=10 分开。

对应[统一知识节点](../../wiki/entities/paper-dreamer-latent-imagination.md)；保留 [RCL 策展归档](rcl_awesome_wam_ref_23813a5cbed0b2b6d37e_dream-to-control-learning-behaviors-by-l.md) 作为原始收录脉络，不作为论文实验数字的一手来源。

- **2026-12-25 复核：** 再取得 20页 arXiv PDF，SHA-256 `318891d59ba0065f57eb0e735735700e5eb528f53bf08b81c773437385586c64`。前次完整核读与代码静态核对档案仍为依据。
