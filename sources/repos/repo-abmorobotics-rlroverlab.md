# abmoRobotics/RLRoverLab：一手仓库文档档案

- **类型：** repo
- **项目主页：** https://github.com/abmoRobotics/RLRoverLab
- **入库日期：** 2026-12-10
- **核对范围：** 在提交 `578906ad` 核对 `README.md`、`LICENSE`、`pyproject.toml`、`setup.py`、`docker/run_clonelab.sh`、`docker/run_ros.sh`、`examples/02_training/train.py`、`examples/03_inference/eval.py`、`examples/04_clonelab/eval_policy.py` 与 `rover_envs/utils/launcher.py`
- **通读：** 已完成
- **核对的提交：** `578906ad5c3383087aeec038be82b87e05d4ee2c`
- **README：** https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/README.md
- **维护方短描述：** Rover and space-related reinforcement learning environments implemented for Isaac Sim and Isaac Lab.
- **文档段落：** 入门指引、训练说明、引用信息
- **核对结论：** 该仓库基于 Isaac Sim 6.0.1 与 Isaac Lab v3.0.0-beta2.patch1 构建，主支持 AAU Rover 与 ExoMy 的行星探测车强化学习导航任务（含状态、高度图、相机与 RGB-D 观测），仓库中的 manipulation 目录在 README 中被明确标注为开发脚手架而非已验证发布内容。训练与评估入口分别位于 `examples/02_training/train.py`、`examples/03_inference/eval.py` 与 `examples/04_clonelab/eval_policy.py`，通过 `AppLauncher` 初始化仿真应用后以 `gym.make`、`SkrlVecEnvWrapper` 和 `skrl` 的 `SequentialTrainer` 驱动策略训练与推理，并提供 Docker Compose 配置及 ROS 2 集成扩展。项目要求 Python 3.12（`>=3.12,<3.13`），根目录 `LICENSE` 为 Apache-2.0（`setup.py` 元数据中 `license` 字段仍标为 `BSD-3-Clause`）。
- [README.md](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/README.md)
- [examples/02_training/train.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/examples/02_training/train.py)
- [examples/03_inference/eval.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/examples/03_inference/eval.py)
- [rover_envs/utils/launcher.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/rover_envs/utils/launcher.py)
