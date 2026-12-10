---
type: entity
status: complete
project_id: repo-abmorobotics-rlroverlab
updated: '2026-12-10'
tags:
- repo
- github
summary: abmoRobotics/RLRoverLab 的独立仓库级详情；基于 Isaac Sim 与 Isaac Lab 的行星探测车（AAU Rover、ExoMy）强化学习导航仿真套件，使用 skrl 与 Gymnasium 接口。
code: https://github.com/abmoRobotics/RLRoverLab
repository_owner: abmoRobotics
original:
- ../../sources/repos/repo-abmorobotics-rlroverlab.md
sources:
- ../../sources/repos/repo-abmorobotics-rlroverlab.md
related:
- ../methods/reinforcement-learning.md
- ../methods/policy-optimization.md
---

# RLRoverLab 仓库详情 | abmoRobotics/RLRoverLab

## 一句话定义

`abmoRobotics/RLRoverLab` 是基于 Isaac Sim 6.0.1 与 Isaac Lab 构建的行星探测车强化学习仿真套件，主要面向 AAU Rover 与 ExoMy 等移动平台的多模态（状态、高度图、相机、RGB-D）无图导航任务训练与评估。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 强化学习，用于训练探测车在火星或调试地形中的导航策略 |
| RGB-D | Red Green Blue - Depth | 彩色与深度图像观测模态，用于相机感知导航及数据录制 |
| USD | Universal Scene Description | Omniverse / Isaac Sim 使用的 3D 场景与机器人资产格式 |
| ROS 2 | Robot Operating System 2 | 仓库通过独立容器与接口向外部发布仿真场景的机器人中间件 |

## 为什么重要

在轮式行星探测车研究中，高保真非结构化地形渲染、多传感器观测与大规模 GPU 并行环境往往需要大量工程胶水代码。`abmoRobotics/RLRoverLab`（对应 2024 年 iSpaRo 论文）在统一仓库中将 `rover_envs` 任务包、火星/调试 USD 地形生成、AAU Rover/ExoMy 资产以及 `skrl` 训练/推理与数据录制串联起来，方便研究者在 Isaac Lab v3 体系下直接复现或扩展探测车导航实验。

## 核心机制与资料入口

核心 Python 包为 `rover_envs`（由 `setup.py` 以 `omni.abmoRobotics.RLRoverLab` 分发），将 Isaac Lab 的 `ManagerBasedRLEnv` 与 `Gymnasium` 注册机制结合，按模态拆分为状态观测、高度图（height-map）、普通相机及 RGB-D 导航任务配置（默认训练任务为 `AAURoverEnvSimple-v0`，默认推理任务为 `AAURoverEnv-v0`）。

在启动相机类任务或视频录制时，`examples/02_training/train.py`、`examples/03_inference/eval.py` 与 `examples/04_clonelab/eval_policy.py` 均在创建 `AppLauncher` 前先调用 `rover_envs/utils/launcher.py` 中的 `configure_camera_launcher_args`，根据 `--video` 或任务前缀（`AAURoverEnvCamera` / `AAURoverEnvRGBD`）自动开启 `enable_cameras`。仓库同时在 `rover_envs/integrations/` 提供 ROS 2 发布/订阅器及 CloneLab 策略适配器（`CloneLabActorPolicy`、`RoverToCloneLabObservation`），在 `rover_envs/mdp/recorders/` 提供 `compressed_rgbd_hdf5` 等数据集录制组件。注意 `README.md` 明确指出当前仅导航工作流受支持，仓库内的 `manipulation` 目录仍属开发脚手架，不在已验证发布范围内。

### 项目流程

```mermaid
flowchart LR
  CLI["CLI 参数与任务选择<br/>(train.py / eval.py / eval_policy.py)"] --> CAM["相机参数配置<br/>(configure_camera_launcher_args)"]
  CAM --> APP["Isaac Lab AppLauncher 启动"]
  APP --> CFG["环境与地形解析<br/>(parse_env_cfg + handle_terrain_config)"]
  CFG --> ENV["Gym 环境与向量化封装<br/>(gym.make + SkrlVecEnvWrapper)"]
  ENV --> RUN["skrl SequentialTrainer<br/>训练 / 评估 / 数据录制"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
  autonumber
  participant User as "用户 CLI"
  participant TrainPy as "examples/02_training/train.py"
  participant Launcher as "rover_envs/utils/launcher.py"
  participant App as "Isaac Lab AppLauncher"
  participant Gym as "gymnasium / SkrlVecEnvWrapper"
  participant Skrl as "create_agent / SequentialTrainer"
  User->>TrainPy: "传入 --task --num_envs --agent --terrain"
  TrainPy->>Launcher: "configure_camera_launcher_args(args_cli)"
  TrainPy->>App: "AppLauncher(args_cli) 初始化仿真"
  TrainPy->>Gym: "parse_env_cfg 并 gym.make 创建任务"
  Gym-->>TrainPy: "返回仿真环境实例"
  TrainPy->>Gym: "SkrlVecEnvWrapper(env, ml_framework='torch')"
  TrainPy->>Skrl: "create_agent(args_cli.agent, env, experiment_cfg)"
  TrainPy->>Skrl: "SequentialTrainer.train() 执行训练"
  TrainPy->>App: "env.close() 与 simulation_app.close()"
```

*图依据：基于 `examples/02_training/train.py`、`examples/03_inference/eval.py` 与 `rover_envs/utils/launcher.py` 源码整理。*

## 工程实践

- **Python 与依赖环境**：`setup.py` 严格限定 `python_requires=">=3.12,<3.13"`，核心依赖包括 `skrl>=2.1.0`、`open3d`、`pymeshlab`、`opencv-python`、`wandb`、`gdown` 等；`train.py` 与 `eval.py` 在导入 `AppLauncher` 前显式将 `OPENBLAS_NUM_THREADS`、`OMP_NUM_THREADS`、`MKL_NUM_THREADS` 与 `NUMEXPR_NUM_THREADS` 设为 `"1"`，以规避无 GUI 模式下的 OpenBLAS atfork 崩溃。
- **地形与视频录制**：训练或评估前可通过 `--list-terrains` 列出已注册地形（如 `mars`、`debug`）而无需启动 Isaac Sim；启用 `--video` 时通过 `video_record` 包装环境并由 `configure_camera_launcher_args` 自动开启渲染相机。
- **容器化与扩展集成**：`docker/run_ros.sh` 与 `docker/run_clonelab.sh` 分别提供 ROS 2（`rover-lab-ros2`）与 CloneLab（`rover-lab-base`）的 Docker Compose 启动入口；`eval_policy.py` 可加载 CloneLab 检查点并输出 JSON 评估指标（`--metrics_out`）。

## 局限

- 本页是对提交 `578906ad` 的静态代码与文档核对，未实际启动 Isaac Sim、运行训练/推理脚本或开展真机测试。
- 仓库 `README.md` 声明仅导航任务属于支持的工作流，`rover_envs/envs/manipulation` 尚为开发中脚手架。
- 仓库根目录 `LICENSE` 为 Apache-2.0，但 `setup.py` 中 `license` 字段仍标注 `BSD-3-Clause`，引用或二次分发前需核对完整条款。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [policy-optimization](../methods/policy-optimization.md)

## 参考来源

- [上游 GitHub](https://github.com/abmoRobotics/RLRoverLab)
- [核对的 README](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/README.md)
- [训练脚本 train.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/examples/02_training/train.py)
- [评估脚本 eval.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/examples/03_inference/eval.py)
- [相机启动辅助 launcher.py](https://github.com/abmoRobotics/RLRoverLab/blob/578906ad5c3383087aeec038be82b87e05d4ee2c/rover_envs/utils/launcher.py)
- [档案与版本信息](../../sources/repos/repo-abmorobotics-rlroverlab.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
