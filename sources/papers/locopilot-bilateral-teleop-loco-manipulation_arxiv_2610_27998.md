# LocoPilot（arXiv:2610.27998）

> 来源归档（paper）

- **标题：** LocoPilot: Single-Operator Bilateral Teleoperation for Loco-Manipulation Policy Learning
- **类型：** paper
- **arXiv：** <https://arxiv.org/abs/2610.27998>
- **PDF：** <https://arxiv.org/pdf/2610.27998>
- **作者：** Antonio Langella, Giovanni Minelli, Giovanni B. Dessy, Lorenzo Amatucci, Giulio Turrisi, Victor Barasuol, Claudio Semini
- **arXiv 评论栏：** （无）
- **外链：** <https://github.com/iit-DLSLab/LocoPilot>
- **入库日期：** 2026-10-26
- **一句话说明：** LocoPilot：面向移动操作策略学习的单人双向遥操作。

- **通读：** 已完成
- **核对范围：** [arXiv v2 固定全文](https://arxiv.org/pdf/2610.27998v2)；8 页，第 I–VI 节、图 1–5、表 I–II、参考文献。
- **PDF SHA-256：** `41a489782fffbfd2196b7a37bfaf34fbe1473839f25dd2bffb9feb4444eae104`
- **公开实现：** [IIT 官方 ROS 2 工程固定提交 `93c48fc`](https://github.com/iit-DLSLab/LocoPilot/tree/93c48fc3ff12de4ee5b96b7d64644454ea7b0d48)（顶层 MIT；子模块另行核对）。
- **静态核对：** `p2p_teleoperation.py`、`export_lerobot.py`、`vla_arm_controllers.launch.py` 和发布说明；在所核对的 Python 耦合节点中未见论文无源性控制器、未执行硬件或训练。
## 原文复核与适用边界

- 第 III 节：相同 11 维动作格式用于录制与策略执行；主从位置通道与无力传感器接触反馈分离。
- 第 IV 节：真机采集 289 段、258 段微调和 31 段验证；其中 259 段是抓取，30 段是推动。部署使用 5 Hz MolmoAct2，主要是真机定性验证。
- 第 V 节：浮动底座加速度和摩擦/惯量建模偏差可被残差误认作接触；没有定量比较顺序与同时操控的效率。

## 开源状态

- arXiv 摘要页/评论给出 GitHub 链接（https://github.com/iit-DLSLab/LocoPilot；当前 ROS 2 组件已静态核对，未运行硬件）（2026-10-26，仅核对 arXiv 摘要页）

## 核心摘录

1. **策展来源：** [【10.19-10.23前沿论文动态】人形／四足39篇](../blogs/wechat_senlanke_weekly_humanoid_quadruped_2026-10-19_23.md)
2. **周报所述问题：** 单人难以同时控制四足底盘、身体姿态、机械臂和夹爪，而无实机示范又缺少平台特有观测和动作。
3. **周报所述创新点：** 用主机械臂与两个手柄实现全系统同步控制，以无力传感器方式估计并反馈接触力；数据采集和策略部署共享同一个 11 维动作接口，避免额外动作重定向。
4. **arXiv 摘要（英文节选）：** Learning loco-manipulation policies requires demonstrations that capture coordinated base and arm motion on the target embodiment. Robot-free interfaces allow demonstrations to be collected independently of the target robot, increasing flexibility but without directly capturing platform-specific commands, proprioception, and body-mounted observations. On-robot teleoperation allows to capture these signals directly, but requires an interface capable of commanding the complete system concurrently.

**对 wiki 的映射**

- [paper-locopilot-bilateral-teleop-loco-manipulation](../../wiki/entities/paper-locopilot-bilateral-teleop-loco-manipulation.md)
