---
type: entity
status: complete
project_id: repo-felipemohr-isaaclab-quadruped-tasks
updated: '2026-12-10'
tags:
- repo
- github
summary: felipemohr/IsaacLab-Quadruped-Tasks 的独立仓库级详情；基于 Isaac Lab 与 RSL-RL 的多机型四足盲走与视觉地形任务扩展包。
code: https://github.com/felipemohr/IsaacLab-Quadruped-Tasks
repository_owner: felipemohr
original:
- ../../sources/repos/repo-felipemohr-isaaclab-quadruped-tasks.md
sources:
- ../../sources/repos/repo-felipemohr-isaaclab-quadruped-tasks.md
related:
- ../methods/sim2real-transfer-workflow.md
- ../methods/robot-policy-learning.md
---

# IsaacLab-Quadruped-Tasks 仓库详情 | felipemohr/IsaacLab-Quadruped-Tasks

## 一句话定义

`felipemohr/IsaacLab-Quadruped-Tasks` 是面向 NVIDIA Isaac Lab（1.4.0 / Isaac Sim 4.2.0）的独立 MIT 协议四足强化学习任务扩展包，覆盖 ANYmal D、Unitree Go2 与 Boston Dynamics Spot 的盲走与高程感知地形控制并集成 RSL-RL PPO 训练与 ONNX 导出。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| RL | Reinforcement Learning | 强化学习，通过 `rsl_rl` PPO 训练四足运动策略 |
| MDP | Markov Decision Process | 马尔可夫决策过程，Isaac Lab 通过 `mdp/` 管理观测、奖励、事件与课程 |
| PPO | Proximal Policy Optimization | 近端策略优化算法，由 `OnPolicyRunner` 执行 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式，`play.py` 自动导出 `policy.onnx` 便于部署 |

## 为什么重要

在 Isaac Lab 生态中，开发自定义四足地形任务通常需要将机器人资产配置、地形课程、奖励函数与 RSL-RL 运行器从官方大仓解耦为独立扩展包。该仓库完整示范了外部扩展包 `omni.isaac.lab_quadruped_tasks` 的标准组织方式，并在统一的任务设计下横跨三种常见商业四足构型（ANYmal D、Go2、Spot）对比平地、崎岖地形与楼梯的盲走/视觉策略，同时附带 `models/` 目录下的预训练权重与配置快照。

## 核心机制与资料入口

仓库分为可扩展任务包 `exts/omni.isaac.lab_quadruped_tasks` 与训练回放脚本 `scripts/rsl_rl/` 两部分：

- **Gym 任务注册与多机型复用**：`robots/anymal_d/`、`robots/go2/` 与 `robots/spot/` 各自继承并特化 `cfg/quadruped_env_cfg.py` 中的 `QuadrupedSceneCfg` 与 `ManagerBasedRLEnvCfg`，在 `__init__.py` 中通过 `gym.register` 注册 `Isaac-Quadruped-<Robot>-<Terrain>-v0` 及对应的 `-Play-v0`（去除训练随机化）环境，并绑定 `agents/rsl_rl_cfg.py` 中的 `QuadrupedPPORunnerCfg`（视觉任务采用 `[512, 256, 128]` 的 Actor/Critic MLP 隐层结构）。
- **场景与 MDP 设计（`cfg/` 与 `mdp/`）**：`QuadrupedSceneCfg` 配置接触传感器 `ContactSensorCfg`（历史长度 4 帧）与机身前向 `RayCasterCfg` 高度扫描栅格（分辨率 `0.1m`、范围 `1.6m x 1.0m`），`ActionsCfg` 采用带默认关节偏置缩放 `0.5` 的关节位置控制 `JointPositionActionCfg`；`mdp/` 子模块封装观测、奖励、地形课程、域随机化事件与终止条件。
- **训练与回放导出（`scripts/rsl_rl/`）**：`train.py` 先启动 Omniverse `AppLauncher`，再导入扩展触发 Gym 注册，解析 `env_cfg` 与 `agent_cfg` 后经 `RslRlVecEnvWrapper` 包装交由 `OnPolicyRunner.learn()` 训练；`play.py` 加载指定 `.pt` 检查点后会自动调用 `export_policy_as_onnx` 在检查点同级 `exported/` 目录导出 `policy.onnx`，随后进入推理循环。

### 项目流程

```mermaid
flowchart LR
    Install["editable 安装扩展<br/>pip install -e exts/omni.isaac.lab_quadruped_tasks"] --> Train["scripts/rsl_rl/train.py<br/>AppLauncher + gym.make + OnPolicyRunner.learn"]
    Train --> Ckpt["输出日志与检查点<br/>logs/rsl_rl/.../model_*.pt + params/*.yaml"]
    Ckpt --> Play["scripts/rsl_rl/play.py<br/>--task ...-Play-v0 --checkpoint_path"]
    Play --> Onnx["自动导出 exported/policy.onnx<br/>并运行仿真可视化循环"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "python scripts/rsl_rl/train.py"
    participant App as "AppLauncher (Isaac Sim)"
    participant Gym as "gym.make / RslRlVecEnvWrapper"
    participant Runner as "OnPolicyRunner (rsl_rl)"
    participant Play as "scripts/rsl_rl/play.py"

    CLI->>App: "AppLauncher(args_cli) 启动 Omniverse 仿真内核"
    CLI->>CLI: "import omni.isaac.lab_quadruped_tasks 注册 30 个任务"
    CLI->>Gym: "parse_env_cfg + cli_args.parse_rsl_rl_cfg"
    CLI->>Gym: "gym.make(task, cfg=env_cfg) 并包装 RslRlVecEnvWrapper"
    CLI->>Runner: "OnPolicyRunner(env, agent_cfg.to_dict(), log_dir)"
    CLI->>Runner: "dump_yaml/pickle 后调用 runner.learn(max_iterations)"
    Play->>Runner: "加载 --checkpoint_path 并调用 get_inference_policy()"
    Play->>Play: "export_policy_as_onnx(..., 'policy.onnx') 后循环 env.step(actions)"
```

图依据：`scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py`、`scripts/rsl_rl/cli_args.py` 与 `robots/go2/__init__.py`。

## 工程实践

- **版本绑定注意**：仓库明确针对 `Isaac Sim 4.2.0`、`Isaac Lab 1.4.0`（使用旧命名空间 `omni.isaac.lab*`）与 `torch==2.4.0`、`protobuf>=3.20.2, <5.0.0`；若迁移到 Isaac Lab 2.x（包名改为 `isaaclab*`）需批量替换导入路径。
- **训练与回放后缀区分**：训练时使用 `-v0` 任务（默认 `num_envs=1024`、`max_iterations=8000`），回放验证需切换至 `-Play-v0` 任务名以关闭域随机化；`train_tasks.sh` 提供了全部 15 个训练任务的批处理命令模板（开启 `--headless --enable_cameras --video`）。
- **无显卡/无显示部署**：训练和批量录制视频时需传入 `--headless`（纯渲染相机任务还需 `--enable_cameras`），并可基于 `models/` 下预置的 `env.yaml`/`agent.yaml` 与 `policy.onnx` 核对输入观测维度与关节顺序后做下游迁移。

## 局限

- 本页基于提交 `6d2f0b3` 的静态源码与配置文件核对，未启动 Isaac Sim 仿真器或执行 `train.py`、`play.py` 与真机部署验证。
- 仓库中的“Vision”任务依据 `quadruped_env_cfg.py` 实现，实际使用的是仿真 `RayCasterCfg` 地形高程扫描栅格而非真实 RGB/深度相机图像，真机部署需额外构建基于激光雷达/深度图的高程图模块。

## 关联页面

- [sim2real-transfer-workflow](../methods/sim2real-transfer-workflow.md)
- [robot-policy-learning](../methods/robot-policy-learning.md)

## 参考来源

- [上游 GitHub](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks)
- [核对的 README](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/README.md)
- [quadruped_env_cfg.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/exts/omni.isaac.lab_quadruped_tasks/omni/isaac/lab_quadruped_tasks/cfg/quadruped_env_cfg.py)
- [scripts/rsl_rl/train.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/scripts/rsl_rl/train.py)
- [scripts/rsl_rl/play.py](https://github.com/felipemohr/IsaacLab-Quadruped-Tasks/blob/6d2f0b39c162330f9697db132238b64855cb6ae3/scripts/rsl_rl/play.py)
- [档案与版本信息](../../sources/repos/repo-felipemohr-isaaclab-quadruped-tasks.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
