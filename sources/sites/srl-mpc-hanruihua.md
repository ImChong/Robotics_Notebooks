# SRL-MPC 官方项目页及补充评测

- **类型：** site
- **可访问链接：** <https://hku-sail.github.io/srl_mpc/>（2026-12-10 复查；[站点源码快照](https://github.com/hku-sail/srl_mpc/blob/aae2e3b737a970551905a8a62cce31d430a04667/docs/index.html)）
- **论文所列旧链接：** <https://hanruihua.github.io/srl_mpc_project/>（本次核查 HTTP 404）
- **论文：** [v2 HTML](https://arxiv.org/html/2608.21175v2) · [站点所列 NeurIPS PDF](https://openreview.net/pdf?id=voR1Kif1aw) · [归档](../papers/srl_mpc_arxiv_2608_21175.md)
- **官方仓库：** [hku-sail/srl_mpc](https://github.com/hku-sail/srl_mpc) · [仓库归档](../repos/srl-mpc.md)

2026-11-25 的项目页核对记录给出三条独立训练策略的密集场景结果（每策略每设置 100 局）：20 台 91.0% ±2.6 pp，25 台 86.7% ±0.6 pp，误差为跨训练种子的样本标准差。站点另列五组不重新训练的 OOD 补充测试，宏平均成功率 77.5% ±2.5 pp；分项由[官方热图](https://hku-sail.github.io/srl_mpc/assets/results/ood-success-heatmap.svg)给出。当前项目页已改为 25 台 89.7% ±0.6 pp，与论文 v2 表 10 一致，历史数字仅保留作版本记录。7 个设置的 v2 多种子统计以及 6 台同底盘的真机配对结果见[论文附录 A.9–A.10](https://arxiv.org/html/2608.21175v2#A1.SS9)。

当前项目站点按钮仍标注代码待发布。官方仓存在不代表算法开源；以[固定快照文件树](https://github.com/hku-sail/srl_mpc/tree/aae2e3b737a970551905a8a62cce31d430a04667)核对公开内容。

- **对 wiki 的映射：** [SRL-MPC](../../wiki/entities/paper-srl-mpc.md)
