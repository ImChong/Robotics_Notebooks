# rl_sar 仓库

> 来源归档（repo）

- **标题：** rl_sar
- **类型：** repo
- **链接：** <https://github.com/fan-ziqi/rl_sar>
- **入库日期：** 2026-11-01
- **线索来源：** [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)（古月居转载，原作者敢敢AUTOHUB）
- **一句话说明：** rl_sar（sar = simulation and real）是机器人强化学习算法的仿真验证与实物部署框架，适用于四足、轮式与人形机器人，同时支持 IsaacGym / IsaacSim、ROS1 / ROS2、libtorch / onnxruntime、Gazebo / MuJoCo。
- **最近提交：** 2026-08-16
- **核查：** 仓库可达（`git ls-remote`，浅克隆读 README，不运行代码）
- **文章星标（文章表述）：** 1230
- **沉淀到 wiki：** [`wiki/entities/rl-sar.md`](../../wiki/entities/rl-sar.md)

## README 摘录（入库日人工阅读）

README 称框架面向四足、轮式、人形机器人，覆盖 locomotion 与 dance，并列出支持机器人、预训练策略与 Gazebo / MuJoCo / 实机状态表（Apache-2.0 徽章）。

## 固定版本一手资料复核

- **源码快照：** [376d42c9](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39)。
- **通读：** 已完成
- **核对范围：** [README.md](https://github.com/fan-ziqi/rl_sar/blob/376d42c9b128f963ab08579762d5a216a976ce39/README.md)、[LICENSE](https://github.com/fan-ziqi/rl_sar/blob/376d42c9b128f963ab08579762d5a216a976ce39/LICENSE)、[build.sh](https://github.com/fan-ziqi/rl_sar/blob/376d42c9b128f963ab08579762d5a216a976ce39/build.sh)，以覆盖本节点描述的功能边界为限；未构建、执行或连接设备。
- **许可核对：** 根 LICENSE 为 Apache-2.0，预训练权重和各机器人 SDK 仍应按对应条款核对。
- **实现与复现边界：** 固定 README 的支持表按机器人分别列出预训练策略、Gazebo、MuJoCo 和真机。CMake 普通构建与显式 MuJoCo 构建走不同分支；Gazebo 需要另启动 rl_sim。Isaac Lab 训练由旁支 robot_lab 提供，不把部署仓视作训练器。
