# SRL-MPC: Shape-Aware Reinforcement Learned Model Predictive Control

- **类型：** paper
- **作者：** Ruihua Han、Rui Gao、Zhe Liu、Xinyi Wang、Chang Chen、Shuai Wang、Qi Hao、Jia Pan、Hengshuang Zhao
- **机构：** 香港大学、南方科技大学、密歇根大学、中国科学院深圳先进技术研究院
- **版本与会议：** arXiv v1（2026-08-21），v2（2026-11-27）；[arXiv 版本记录](https://arxiv.org/abs/2608.21175)与[作者团队 HKU SAIL 论文列表](https://sail.ai.hku.hk/publication.html?topic=S)标为 NeurIPS 2026。
- **原文：** [v2 HTML](https://arxiv.org/html/2608.21175v2) · [v2 PDF](https://arxiv.org/pdf/2608.21175v2) · [v1 PDF](https://arxiv.org/pdf/2608.21175v1) · [OpenReview 会议版入口](https://openreview.net/forum?id=voR1Kif1aw)（项目页列出；本次全文以 19 页 arXiv v2 PDF 为准）
- **项目页：** [HKU SAIL Project](https://hku-sail.github.io/srl_mpc/)；预印本所列旧入口本次返回 404。
- **官方仓库：** [hku-sail/srl_mpc](https://github.com/hku-sail/srl_mpc)（公开项目材料，未发布算法源码）
- **首次入库 / 本次核对：** 2026-08-25 / 2026-12-10
- **核对范围：** v2 正文 §§1–6、附录 A.1–A.11；重点核对表 1–4、8–13 和图 6，比较 v1 与先前项目页存档的评测口径。
- **通读：** 已完成

## 核心摘录

1. **几何与可行性分开。** 用支撑函数表达占据集合最短距离。Q1 用几何最短线提取分离方向与距离；Q2 固定几何量，保留运动学和输入约束，对二阶 HOCBF 的负残差施加平方软罚。不要把原始耦合问题的硬屏障等同于实际求解器的约束。映射：[SRL-MPC](../../wiki/entities/paper-srl-mpc.md) · [MPC](../../wiki/methods/model-predictive-control.md)。
2. **强化学习只调参。** PPO 用当前速度、三项参数和预测时域内近邻 GSF 编码，生成有界参数增量；底盘输入是优化控制序列的第一项。映射：[SRL-MPC](../../wiki/entities/paper-srl-mpc.md) · [强化学习](../../wiki/methods/reinforcement-learning.md)。
3. **实验口径。** v2 表 1 的 25 台为 92/100；表 10 的 89.7% ±0.6 pp 是训练种子 1–3 的跨种子均值及样本标准差，区别于此前项目页所录 86.7% ±0.6 pp。表 9 的外迭代扫表采用自己的配对运行，不能当作表 1 的重复。映射：[SRL-MPC 评测](../../wiki/entities/paper-srl-mpc.md#评测)。
4. **真机与计算边界。** v2 表 11 是同底盘 6 台、各 20 次的配对对照：SRL-MPC 17/20、ORCA 12/20，精确 McNemar p=0.125。表 12 的 GEOS/优化后端倍率只衡量分离特征查询，不是整个 MPC 加速；表 13 中 Q1 与 Q2 主导平均决策计算。
