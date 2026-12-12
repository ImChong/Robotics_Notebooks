# SPOT（arXiv:2609.07933）

> 来源归档（ingest）

- **标题：** SPOT：面向空间感知的长时人形机器人遥操作
- **英文标题：** SPOT: Spatial Perception-Oriented Long-Horizon Humanoid Teleoperation
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2609.07933>
- **PDF：** <https://arxiv.org/pdf/2609.07933>
- **开源：** 初次入库时未定位仓库，现已从作者项目页核对 SPOT-Unity，见下方。
- **入库日期：** 2026-09-14
- **策展索引：** [wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md](../blogs/wechat_shenlan_weekly_humanoid_quadruped_2026-09-14.md)

- **通读：** 已完成
- **核对范围：** [arXiv v1 固定全文](https://arxiv.org/pdf/2609.07933v1)；14 页，第 1–6 节、图 1–6、表 1、附录 A.1–A.3 表 2–4 与参考文献。
- **PDF SHA-256：** `db7332fcecd78b08c5e90e15fe94edc4283e2da0a925106d03ac852285edddba`
- **官方 VR 端：** [SPOT-Unity 固定提交](https://github.com/UMass-Embodied-AGI/SPOT-Unity/tree/84e743956fdbe1c98abad162565fe6de906d2352)；查阅 `DomeStabilizer`、`PoseUdpSender`、`OBSReceiver`、`XRClient`，固定树未见顶层 LICENSE；未运行。
## 原文复核与适用边界

- §3：先扩展操作者可见区域，再分离视线旋转与机器人命令；相机姿态稳定与远端机器人控制是不同链路。
- 表 1：原地视点对齐耗时 0.39±0.08 s，对照第一视角 1.52±0.41 s；附录 A 的 10 人主观评分中 SPOT 视觉感知评分最高，外视角舒适性更高。
- 论文未验证大规模下游策略训练。源码覆盖 Unity 和接收器；配套机器人的完整运行依赖另外的 Genesis-Humanoid。

## 核心论文摘录

### 1) 双目鱼眼 + 广视场立体显示

- 匹配机器人头部位姿感知。
- **对 wiki 的映射：** [../../wiki/entities/paper-spot-humanoid-teleoperation.md](../../wiki/entities/paper-spot-humanoid-teleoperation.md)

### 2) 视觉稳定与视点-动作解耦

- 操作员转头不驱动机器人头转。
- **对 wiki 的映射：** [../../wiki/entities/paper-spot-humanoid-teleoperation.md](../../wiki/entities/paper-spot-humanoid-teleoperation.md)

### 3) 长时遥操作

- 降低晕动症与认知负荷。
- **对 wiki 的映射：** [../../wiki/entities/paper-spot-humanoid-teleoperation.md](../../wiki/entities/paper-spot-humanoid-teleoperation.md)

## 步骤 2.5 开源核查

- 已检索 arXiv 摘要与常见项目页关键词（GitHub/code）；**未发现**可运行官方实现。
- 若后续发布代码，应同步 `sources/repos/` 与本 wiki 页「工程实践」与「源码运行时序图」。

## 当前提炼状态

- [x] 公众号周更 ingest 映射
- [x] wiki 实体页
