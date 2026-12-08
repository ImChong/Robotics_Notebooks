# Amazon FAR Safe Motion Tracking｜官方训练与 ROS 2 部署源码

- **代码：** <https://github.com/amazon-far/safe_motion_tracking>
- **固定提交：** [5def18d0](https://github.com/amazon-far/safe_motion_tracking/tree/5def18d0d544d5fd7d4cbbf0f032802424291c8a)
- **核对范围：** README、根 LICENSE、`st_rl/safe_tracking/` 训练与导出入口、`st_ws/src/g1_control/` 的启动文件、ONNX 策略节点、动捕节点与硬件接口。未运行 GPU、ROS 2、仿真或真机。
- **通读：** 已完成
- **许可：** 根仓 Apache-2.0；第三方网格、资产与 LAFAN1 另按各自条款。仓库示例引用本地训练输出，未确认可直接下载的对应论文策略权重。
- **论文：** [arXiv 原文归档](../papers/safety_conditioned_motion_tracking_arxiv_2612_03087.md)

## 接口与发布边界

- `export.py` 输出部署所需的 ONNX 与动作二进制。ROS 2 启动文件分别传入跟踪模型、恢复模型、动作及机器人模型路径；默认会启用仿真，真机分支接入 VRPN 动捕。
- `onnx_policy_node.cpp` 核对跟踪模型输入是 154 或 224 维；154 维名义模型不消费环境近接项。224 维路径在有根状态与有效障碍场景时填入 70 维安全条件。没有这些输入时，不应把节点正在输出命令视作障碍物仍受到保护。
- 状态机负责使能与恢复状态，ONNX 输出被转换成关节目标位置后才走设备接口；并非一个对所有推理结果做可证碰撞检查的外部过滤器。
