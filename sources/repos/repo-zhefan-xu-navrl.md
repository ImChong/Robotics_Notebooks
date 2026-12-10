# Zhefan-Xu/NavRL：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/Zhefan-Xu/NavRL
- **入库日期：** 2026-12-10
- **核对范围：** 上游仓主页、`README.md`、`LICENSE`、`isaac-training/training/cfg/train.yaml`、`isaac-training/training/scripts/train.py`、`eval.py`、`env.py`、`ppo.py`、`quick-demos/simple-navigation.py`、`ros1/*/package.xml`、`ros2/*/package.xml`、`ros1/navigation_runner/scripts/navigation_node.py`、`navigation.py`（pinned commit `3725bcc2e7c1be4ecf1455d922299ae85042603a`）。
- **通读：** 已完成
- **核对的提交：** `3725bcc2e7c1be4ecf1455d922299ae85042603a`
- **README：** https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/README.md
- **维护方短描述：** [IEEE RA-L'25] NavRL: Learning Safe Flight in Dynamic Environments (NVIDIA Isaac/Python/ROS1/ROS2)
- **文档段落：** 训练说明、部署或推理说明
- **核对结论：** 该仓库为 IEEE RA-L 2025 论文 *NavRL: Learning Safe Flight in Dynamic Environments*（`arXiv:2409.15634`）的官方开源实现，根目录采用 MIT 协议（`ros2/` 包的 `package.xml` 声明 `Apache License 2.0`）。项目涵盖轻量 2D 演示 `quick-demos/`、基于 OmniDrones 与 Isaac Sim `2023.1.0-hotfix.1` 的强化学习训练框架 `isaac-training/`（`NavigationEnv` + `LeePositionController`/`VelController` + TorchRL `PPO` 使用 CNN LiDAR 特征、动态障碍物特征与 `IndependentBeta` 策略输出机体系/世界系速度指令），以及 ROS 1 Noetic / ROS 2 Humble 部署包（`map_manager` 射线建图、`onboard_detector` 动态障碍检测与 `navigation_runner` 安全动作屏蔽 `GetSafeAction` 后下发至 PX4 MAVROS 或四足速度控制）。
- [README.md](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/README.md)
- [isaac-training/training/scripts/train.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/train.py)
- [isaac-training/training/scripts/ppo.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/isaac-training/training/scripts/ppo.py)
- [ros1/navigation_runner/scripts/navigation.py](https://github.com/Zhefan-Xu/NavRL/blob/3725bcc2e7c1be4ecf1455d922299ae85042603a/ros1/navigation_runner/scripts/navigation.py)
