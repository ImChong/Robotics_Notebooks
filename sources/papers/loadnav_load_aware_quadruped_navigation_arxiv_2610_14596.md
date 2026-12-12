# LOADNav（arXiv:2610.14596）

- **核对范围：** [arXiv 2610.14596v1 PDF](https://arxiv.org/pdf/2610.14596v1)，共 19 页；核对正文方法、表 1–2、实机、局限和附录。
- **通读：** 已完成

> 来源归档（paper）

- **标题：** Load-Aware Quadruped Navigation with Online Contact-based Geometry Estimation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.14596>
- **PDF：** <https://arxiv.org/pdf/2610.14596>
- **项目页：** <https://qiii04.github.io/LOADNav/>
- **代码：** <https://github.com/qiii04/LOADNav>
- **入库日期：** 2026-10-14
- **线索来源：** [机器人动作为什么总在换块时卡顿？｜附代码与项目入口](../blogs/wechat_embodied_station_41_papers_streamingwam_2026-10-14.md)（具身智能小站，2026-10-14）
- **一句话说明：** 学习随负载几何调整路径与间距，CoGE 从偶发接触在线推断未知负载形状，避免固定足迹膨胀的过保守。

## 开源状态

- **已开源**（步骤 2.5 核查，2026-10-14）：项目页链接的 GitHub 仓库可达。

## 核心摘录（公众号转述，未核验原文表格）

- 四足负载导航若不估计物体外形，要么碰撞要么过保守。
- 几何估计依赖接触信息逐步更新。
- 指标：以原文为准。

## 对 wiki 的映射

- [paper-loadnav-load-aware-quadruped-navigation](../../wiki/entities/paper-loadnav-load-aware-quadruped-navigation.md)
- [流式动作块与世界模型记忆：具身智能小站 10-14 期 41 篇阅读坐标](../../wiki/overview/embodied-station-2026-10-14-41-papers-technology-map.md)

## 复核补记 · 2026-12-12

- 表 2 每场景 20 次；真机平均已知载荷几何 98.33%，未知几何 CoGE 81.67%、优化后 90.00%。初始轻触有时为估计提供信息，不是无接触避障保证。
- 真机不平地上的持续摆动来自与平地训练的分布差异。把在线几何估计误差、是否触碰以及终点到达分别记录，不能只看成功率。
- 对 wiki 的映射：[正文](../../wiki/entities/paper-loadnav-load-aware-quadruped-navigation.md)。
