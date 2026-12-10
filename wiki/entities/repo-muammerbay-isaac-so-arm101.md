---
type: entity
status: complete
project_id: repo-muammerbay-isaac-so-arm101
updated: '2026-12-10'
tags:
- repo
- github
summary: MuammerBay/isaac_so_arm101 的独立仓库级详情；面向 SO-ARM100 与 SO-ARM101 机械臂的 Isaac Lab 外部 RL 扩展工程，包含 URDF 资产、Reach/Lift 任务注册与 RSL-RL 训练推理入口。
code: https://github.com/MuammerBay/isaac_so_arm101
repository_owner: MuammerBay
original:
- ../../sources/repos/repo-muammerbay-isaac-so-arm101.md
sources:
- ../../sources/repos/repo-muammerbay-isaac-so-arm101.md
related:
- ../methods/robotic-manipulation-systems.md
- ../methods/robot-simulation-integration.md
---

# isaac_so_arm101 仓库详情 | MuammerBay/isaac_so_arm101

## 一句话定义

`MuammerBay/isaac_so_arm101` 是面向开源低成本机械臂 SO-ARM100 与 SO-ARM101 的 NVIDIA Isaac Lab 外部强化学习扩展项目，集成 URDF/STL 机械臂模型、Gymnasium 任务定义与 RSL-RL 训练推理脚本。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| URDF | Unified Robot Description Format | 仓库 `robots/trs_so100` 与 `trs_so101` 目录存放的机械臂运动学与网格描述文件 |
| RL | Reinforcement Learning | 基于 `isaaclab` 向量化环境与 `rsl-rl-lib` 训练机械臂到达与抓取策略 |
| PPO | Proximal Policy Optimization | `ReachPPORunnerCfg` 与 `LiftCubePPORunnerCfg` 所使用的强化学习策略优化算法 |
| PD | Proportional-Derivative | `ImplicitActuatorCfg` 为关节驱动配置的刚度（stiffness）与阻尼（damping）参数 |

## 为什么重要

SO-ARM100/101（搭载 Feetech STS3215 舵机）是具身操作领域广泛使用的开源桌面级机械臂平台。该项目按 Isaac Lab 2.3.0 / Isaac Sim 5.1.0 外部扩展规范组织工程结构（含 `uv` 锁定依赖与 `pyproject.toml` 脚本入口），将 URDF 自动导入 USD、关节阻尼/刚度标定、Reach/Lift-Cube 奖励函数与 RSL-RL 训练管线串联起来，是搭建开源低成本臂 GPU 并行 RL 仿真的重要参考项目。

## 核心机制与资料入口

- **项目打包与 CLI 入口（`pyproject.toml`）**：使用 `uv` + Python 3.11 管理，显式锁定 `isaaclab[all,isaacsim]==2.3.0`、`torch==2.7.0` 与 `torchvision==0.22.0`，在 `[project.scripts]` 中注册了 `train`、`play`、`list_envs`、`zero_agent` 与 `random_agent` 五个控制台命令。
- **机械臂资产与执行器配置（`src/isaac_so_arm101/robots/`）**：`SO_ARM100_CFG` 与 `SO_ARM101_CFG`（`so_arm101.py`）通过 `sim_utils.UrdfFileCfg` 导入本地 URDF（固定底座、开启自碰撞 `enabled_self_collisions=True`、将圆柱碰撞体替换为胶囊体），将 6 个关节分组为 `arm`（`shoulder_pan`、`shoulder_lift`、`elbow_flex`、`wrist_flex`、`wrist_roll`）与 `gripper` 两个 `ImplicitActuatorCfg` 并按连杆质量逐关节设定 PD 刚度、阻尼与力矩/速度限幅。
- **任务与策略训练（`src/isaac_so_arm101/tasks/`、`scripts/rsl_rl/train.py`）**：在 `tasks/reach/` 与 `tasks/lift/` 中通过 `gym.register()` 注册了 `Isaac-SO-ARM100-Reach-v0`、`Isaac-SO-ARM101-Reach-v0`、`Isaac-SO-ARM100-Lift-Cube-v0`、`Isaac-SO-ARM101-Lift-Cube-v0` 及对应 `-Play-v0` 环境（基于 `ManagerBasedRLEnv`）；`train.py` 启动 `AppLauncher`、校验 `rsl-rl-lib>=3.0.1`、包装 `RslRlVecEnvWrapper` 并交由 `OnPolicyRunner` 训练策略。

### 项目流程

```mermaid
flowchart LR
    URDF["so_arm100.urdf / so_arm101.urdf + STL 网格"] -->|"UrdfFileCfg + ImplicitActuatorCfg"| Robot["ArticulationCfg (SO_ARM100/101_CFG)"]
    Robot -->|"gym.register() ManagerBasedRLEnv"| Env["Reach / Lift-Cube 向量化仿真环境"]
    Env -->|"RslRlVecEnvWrapper"| Runner["RSL-RL OnPolicyRunner (train / play)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "uv run train (train.py)"
    participant App as "AppLauncher (Isaac Sim)"
    participant Gym as "gymnasium + isaac_so_arm101.tasks"
    participant Env as "ManagerBasedRLEnv + RslRlVecEnvWrapper"
    participant Runner as "OnPolicyRunner (rsl_rl)"

    CLI->>CLI: 解析 --task, --num_envs, --headless 等参数并分离 hydra_args
    CLI->>App: AppLauncher(args_cli) 启动 Omniverse / Isaac Sim
    CLI->>CLI: 检查 rsl-rl-lib >= 3.0.1 版本
    CLI->>Gym: 导入 isaac_so_arm101.tasks 注册 SO-ARM100/101 Reach 与 Lift 环境
    CLI->>Env: 创建向量化仿真环境并包装为 RslRlVecEnvWrapper
    CLI->>Runner: 初始化 OnPolicyRunner(vec_env, agent_cfg)
    Runner->>Env: 循环 step() 采样并更新 PPO 策略权重
```

*图依据：`pyproject.toml`、`src/isaac_so_arm101/scripts/rsl_rl/train.py`、`src/isaac_so_arm101/robots/trs_so101/so_arm101.py`、`tasks/reach/__init__.py` 与 `tasks/lift/__init__.py`。*

## 工程实践

- **任务名核对细节**：`README.md` 快速开始示例写了 `SO-ARM100-Reach-Play-v0`，而 `tasks/reach/__init__.py` 实际注册的 Gym ID 前缀为 `Isaac-`（如 `Isaac-SO-ARM100-Reach-Play-v0`、`Isaac-SO-ARM101-Lift-Cube-v0`），运行前建议先执行 `uv run list_envs` 确认精确环境名称。
- **硬件与仿真依赖**：`pyproject.toml` 绑定了 NVIDIA PyPI 源与 CUDA 12.8 PyTorch（`cu128`），需要支持 Isaac Sim 5.1.0 的 GPU 环境。
- **Sim2Real 状态边界**：仓库文档中 `Sim2Real Transfer` 小节标注为 `_Work in progress._`，且 `so_arm101.py` 注释显示 `activate_contact_sensors=False`、关节 PD 增益系在仿真侧针对质量手动整定，迁移至实体 STS3215 机械臂前需重新校对关节零位、软限位与舵机真实控制环路。

## 局限

- 本页基于固定提交 `e4624dea075b` 的源码、资产配置与 `pyproject.toml` 静态核对，未在本地启动 Isaac Sim / Isaac Lab 执行 `list_envs`、`train` 或 `play`。
- 仓库主代码遵循 `BSD-3-Clause` 许可，但 `robots/trs_so100/urdf/LICENSE` 与 `trs_so101/LICENSE` 可能对应原始硬件 URDF 模型协议，二次分发模型资产时须一并核查。

## 关联页面

- [robotic-manipulation-systems](../methods/robotic-manipulation-systems.md)
- [robot-simulation-integration](../methods/robot-simulation-integration.md)

## 参考来源

- [上游 GitHub](https://github.com/MuammerBay/isaac_so_arm101)
- [核对的 README](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/README.md)
- [pyproject.toml](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/pyproject.toml)
- [so_arm101.py](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/src/isaac_so_arm101/robots/trs_so101/so_arm101.py)
- [rsl_rl/train.py](https://github.com/MuammerBay/isaac_so_arm101/blob/e4624dea075b00a36dbc66bebd531d191c92e8cd/src/isaac_so_arm101/scripts/rsl_rl/train.py)
- [档案与版本信息](../../sources/repos/repo-muammerbay-isaac-so-arm101.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
