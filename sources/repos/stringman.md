# cranebot3-firmware

- **核对范围：** 固定提交 79f2b695f885e2b09a0a7d1e0fac3546431e9bc1，读取 README、pyproject.toml、主机 observer、ComponentClient、MCP bridge/指南、设备 dispatcher、component server、anchor/gripper 服务与卷线控制器的正常控制路径。
- **通读：** 已完成
- **类型：** 官方代码仓库
- **链接：** https://github.com/nhnifong/cranebot3-firmware
- **核对版本：** [79f2b695f885e2b09a0a7d1e0fac3546431e9bc1](https://github.com/nhnifong/cranebot3-firmware/tree/79f2b695f885e2b09a0a7d1e0fac3546431e9bc1)
- **许可证：** Apache-2.0（软件仓库；硬件许可需分别核实）
- **项目页：** https://neufangled.com/stringman
- **入库日期：** 2026-11-01
- **对应实体：** [Stringman](../../wiki/entities/stringman.md)

## 已核对的代码入口

- `pyproject.toml` 定义 `stringman-headless = nf_robot.host.observer:main`、`component-server = nf_robot.robot.i2c_dispatcher:main` 及 `mcp` 可选依赖。
- `src/nf_robot/host/observer.py` 中 `--mcp` 注册 `McpBridge`；`--mcp_allow_code` 控制代码工具。
- `src/nf_robot/host/mcp_bridge/bridge.py` 暴露状态、图像、运动、抓取、结果等待、停止等工具；运动任务异步返回，使用 `wait` 查询结果。
- `src/nf_robot/host/mcp_bridge/GUIDE.md` 说明操作、安全约束及实际抓取局限。

## Arpeggio 设备侧入口

- `component-server` 由 `i2c_dispatcher` 识别设备类型，分派到 `AnchorArpServer` 或 `GripperArpServer`。
- `observer` 计算逐线速度，用 `ComponentClient.send_commands` 将指令送给每个组件。设备侧 `RobotComponentServer.handler` 并发处理指令、遥测和视频；连接结束后将卷线目标速度归零。
- `AnchorArpServer` 选中对应的 `DamiaoSpoolController`，后者按当前线长与卷线几何换算驱动速度，并回传线长、速度与力矩记录。
- 源码为静态核对，未连接设备。
