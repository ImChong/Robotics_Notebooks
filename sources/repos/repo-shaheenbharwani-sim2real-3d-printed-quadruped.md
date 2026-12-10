# shaheenbharwani/sim2real-3d-printed-quadruped：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2` 下的 `README.md`、`LICENSE`、`simulation/__init__.py`、`simulation/my_quadruped_config.py`、`simulation/agents/rsl_rl_ppo_cfg.py`、`simulation/assets/README.md`、`ros2_workspace/src/ai_quadruped_controller.py`、`ros2_workspace/src/quadruped_controller.py`、`ros2_workspace/src/velocity_controller.py` 与 `arduino/quadruped_firmware.ino`。
- **通读：** 已完成
- **核对的提交：** `621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2`
- **README：** https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/README.md
- **维护方短描述：** Complete sim-to-real AI quadruped robot: Isaac Lab training → ROS2 → physical hardware
- **核对结论：** 该仓库为基于 3D 打印机架与 12 个 MG996R 舵机的低成本四足机器人完整 Sim2Real 开源项目（MIT 许可，仿真配置继承 Isaac Lab BSD-3-Clause 头部声明）。仿真侧在 Isaac Lab（`simulation/`）注册 `Isaac-MyQuadruped-v0` 任务与 `AntPPORunnerCfg`（RSL-RL PPO，72 维观测、12 维关节位置动作、导出 TorchScript `policy.pt`）；真机部署侧位于 `ros2_workspace/src/`（面向 ROS 2 Jazzy + Ubuntu 22.04 WSL），由 `velocity_controller.py` 发布 `/cmd_vel`、`ai_quadruped_controller.py` 以 20Hz 运行 `policy.pt` 推理并发布 `/joint_states`，`quadruped_controller.py` 经串口以 9600 波特率向 Arduino + PCA9685 舵机固件（`arduino/quadruped_firmware.ino`）发送 `servo <channel> <angle>` 指令。注意节点中硬编码了作者本地虚拟环境与日志模型路径，迁移前需修改配置；本次核对为静态检查，未运行 Isaac Lab 训练或实机测试。
- [README.md](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/README.md)
- [simulation/my_quadruped_config.py](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/simulation/my_quadruped_config.py)
- [ros2_workspace/src/ai_quadruped_controller.py](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/ros2_workspace/src/ai_quadruped_controller.py)
- [arduino/quadruped_firmware.ino](https://github.com/shaheenbharwani/sim2real-3d-printed-quadruped/blob/621e87f85584c7ca45cf9d6ed3d7ae0ed5208ab2/arduino/quadruped_firmware.ino)
