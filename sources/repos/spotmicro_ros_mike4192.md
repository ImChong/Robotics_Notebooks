# SpotMicro（mike4192） 仓库

> 来源归档（repo）

- **标题：** SpotMicro（mike4192）
- **类型：** repo
- **链接：** <https://github.com/mike4192/spotMicro>
- **入库日期：** 2026-11-01
- **线索来源：** [wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md](../blogs/wechat_guyueju_quadruped_opensource_deep_dive_2026-11-01.md)（古月居转载，原作者敢敢AUTOHUB）
- **一句话说明：** mike4192/spotMicro 是基于 ROS 的 Spot Micro 四足机器人运动控制源码：实现坐/站/姿态角/行走控制，并带 URDF、TF2 与里程计、SLAM 等配套。
- **最近提交：** 2021-03-20
- **核查：** 仓库可达（`git ls-remote`，浅克隆读 README，不运行代码）
- **核对范围：** `mike4192/spotMicro@2a34f5d` 的 `README.md`、`spot_micro_launch/` 与 `spot_micro_motion_cmd/` launch 文件、`spot_micro_motion_cmd_node.cpp`、`spot_micro_motion_cmd.cpp`、`smfsm/spot_micro_{idle,stand,walk}.cpp`、`spotMicroKeyboardMove.py`
- **通读：** 已完成
- **文章星标（文章表述）：** 2043；分支 484
- **沉淀到 wiki：** [`wiki/entities/spotmicro-ros-mike4192.md`](../../wiki/entities/spotmicro-ros-mike4192.md)

## README 摘录（入库日人工阅读）

README 目录列有 ROS 节点说明、URDF、TF2 发布与里程计、SLAM 等章节，概述称实现了 3D 打印 Spot Micro 的坐、站、姿态角与行走控制。
