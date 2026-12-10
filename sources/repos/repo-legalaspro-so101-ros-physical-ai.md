# legalaspro/so101-ros-physical-ai：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/legalaspro/so101-ros-physical-ai
- **入库日期：** 2026-12-10
- **核对范围：** 固定提交 `58318c905a2c61289fa907de85cb8473322fbe68` 下的 `README.md`、`LICENSE`、`so101_bringup/package.xml`、`so101_bringup/launch/inference.launch.py`、`so101_inference/setup.py`、`so101_inference/so101_inference/async_inference_node.py`、`episode_recorder/src/episode_recorder_node.cpp`、`rosbag_to_lerobot/setup.py`、`policy_server/pyproject.toml` 与 `policy_server/server.py`。
- **通读：** 已完成
- **核对的提交：** `58318c905a2c61289fa907de85cb8473322fbe68`
- **README：** https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/README.md
- **维护方短描述：** ROS 2 stack for SO-101 leader/follower: Feetech driver, bringup, teleop, MoveIt2, episode recording, Rerun, policy inference.
- **核对结论：** 该仓库为面向主从双臂 SO-101 机械臂（Feetech STS3215 舵机）的 ROS 2 Jazzy 全流程物理 AI 工具栈，采用 Apache-2.0 协议开源。工程由 `colcon` 管理的 ROS 2 功能包（`so101_bringup`、`so101_description`、`so101_teleop`、`so101_moveit_config`、`episode_recorder`、`so101_camera_calibration`、`so101_kinematics`、`so101_inference`、`rosbag_to_lerobot`）与 `pixi.toml` 管理的 `lerobot`/Rerun 环境组成，打通了标定、主从遥操作、MCAP 数据采集、LeRobot v3.0 数据集转换、策略训练与本机/远端异步推理。核心推理节点 `lerobot_inference_node`（同步）与 `async_inference_node`（异步）通过 `so101_bringup/launch/inference.launch.py` 拉起从臂控制器与相机后，可本机执行 ACT/SmolVLA 或通过 ZMQ/gRPC 连接独立包 `policy_server`（`policy_server/server.py`）运行远端 GPU 策略。

## 已核对的关键文件

- [README.md](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/README.md)
- [so101_bringup/launch/inference.launch.py](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/so101_bringup/launch/inference.launch.py)
- [so101_inference/setup.py](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/so101_inference/setup.py)
- [policy_server/server.py](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/policy_server/server.py)
- [episode_recorder/src/episode_recorder_node.cpp](https://github.com/legalaspro/so101-ros-physical-ai/blob/58318c905a2c61289fa907de85cb8473322fbe68/episode_recorder/src/episode_recorder_node.cpp)
