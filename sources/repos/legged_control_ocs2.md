# legged_control 仓库

> 来源归档（repo）

- **标题：** legged_control
- **类型：** repo
- **链接：** <https://github.com/qiayuanl/legged_control>
- **入库日期：** 2026-11-01
- **线索来源：** [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)（古月居转载，原作者敢敢AUTOHUB）
- **一句话说明：** legged_control 是基于 OCS2 与 ros-control 的足式机器人 NMPC + WBC + 状态估计 + sim2real 框架（作者 Qiayuan Liao 等）。
- **最近提交：** 2025-02-13
- **核查：** 仓库可达（`git ls-remote`，浅克隆读 README，不运行代码）
- **文章星标（文章表述）：** （文中未给）
- **沉淀到 wiki：** [`wiki/entities/legged-control-ocs2.md`](../../wiki/entities/legged-control-ocs2.md)

## README 摘录（入库日人工阅读）

README 标题引用为「NMPC, WBC, state estimation, and sim2real framework for legged robots based on OCS2 and ros-controls」；顶部声明**软件已不再维护**，作者转向全新框架，并推荐带感知的 legged_perceptive。

## 固定版本一手资料复核

- **源码快照：** [a7f381c0](https://github.com/qiayuanl/legged_control/tree/a7f381c0367e98e31c01336e678eef47e304d40d)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/qiayuanl/legged_control/blob/a7f381c0367e98e31c01336e678eef47e304d40d/README.md)、[LICENSE](https://github.com/qiayuanl/legged_control/blob/a7f381c0367e98e31c01336e678eef47e304d40d/LICENSE)、[legged_controllers/src/LeggedController.cpp](https://github.com/qiayuanl/legged_control/blob/a7f381c0367e98e31c01336e678eef47e304d40d/legged_controllers/src/LeggedController.cpp)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 固定根 LICENSE 为 BSD-3-Clause；外部 ROS／OCS2 与模型分别核对。
- **实现与复现边界：** LeggedController::update 先更新状态估计，再更新／评价收到的 MPC policy，随后由 WeightedWbc 计算关节任务结果并写混合关节接口。源码的停止检查是项目内部保护，不是安全认证。
