# SParseToBody：用智能体与稀疏全身控制自动生成移动操作 / SParseToBody: Automated Loco-Manipulation Generation via Agentic Sparse Whole-Body Control：一手资料核对

- **一手原文：** <https://arxiv.org/pdf/2612.09664v1>
- **核对范围：** §III稀疏全身控制、图1及跨机器人评测
- **通读：** 已完成

作者以 SparseToBody 命名，图1中的被冻结 50 Hz 控制器按稀疏关键点与手指协同控制各角色；仿真使用刚体接触与固定库仑摩擦。

把语言轨迹编排、关键点接口、控制策略与接触模拟分别验证。

不将无需臂IK或粘性抓取的仿真构造外推到未实测的环境。
