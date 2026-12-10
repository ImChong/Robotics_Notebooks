---
type: entity
status: complete
project_id: repo-hybridrobotics-whole-body-tracking
updated: '2026-12-10'
tags:
- repo
- github
summary: HybridRobotics/whole_body_tracking 的独立仓库级详情；BeyondMimic 基于 Isaac Lab 2.1.0 与 RSL-RL 的人形全身动作跟踪训练代码（上游已归档，迁移至 mjlab）。
code: https://github.com/HybridRobotics/whole_body_tracking
repository_owner: HybridRobotics
original:
- ../../sources/repos/repo-hybridrobotics-whole-body-tracking.md
sources:
- ../../sources/repos/repo-hybridrobotics-whole-body-tracking.md
related:
- ../methods/reinforcement-learning.md
- ../methods/policy-optimization.md
- ../methods/beyondmimic.md
---

# whole_body_tracking 仓库详情 | HybridRobotics/whole_body_tracking

## 一句话定义

`HybridRobotics/whole_body_tracking` 是 BeyondMimic（`arXiv:2508.08241`）的全身动作跟踪强化学习训练代码库，基于 Isaac Sim 4.5.0、Isaac Lab 2.1.0 与 `rsl_rl` 在大规模参考动作上训练面向 Unitree G1 等人形机器人的 Sim2Real 跟踪策略（上游仓库已归档，后续实现迁往 `mjlab`）。

## 英文缩写速查

| 缩写 | 英文全称 | 在本页的含义 |
| --- | --- | --- |
| MDP | Markov Decision Process | 马尔可夫决策过程，仓库 `tasks/tracking/mdp/` 按观测/奖励/事件/终止拆分定义 |
| PPO | Proximal Policy Optimization | 近端策略优化，由 `MotionOnPolicyRunner` 驱动训练的强化学习算法 |
| FK | Forward Kinematics | 正向运动学，`csv_to_npz.py` 用来由广义坐标恢复全局刚体位姿与速度 |
| ONNX | Open Neural Network Exchange | 开放神经网络交换格式，`play.py` 与训练保存阶段导出的部署策略格式 |

## 为什么重要

在人形机器人全身动捕模仿学习中，如何无需逐条动作手工调参即可把 LAFAN1 等大批量动作数据训练成可迁移到真机的跟踪策略是一大痛点。该仓库展示了 Isaac Lab 管理器式 MDP 架构与 WandB Artifacts 动作注册表结合的工程范式：通过运动学预计算、非对称特权观测 Critic、DeepMimic 风格相对/全局误差指数奖励以及自动附加元数据的 ONNX 导出，打通了从动作数据集到仿真/真机控制器（`motion_tracking_controller`）的训练闭环。

## 核心机制与资料入口

仓库以可安装扩展 `source/whole_body_tracking` 与脚本集 `scripts/` 构成完整训练链路：

1. **动作预处理与 WandB 注册表（`scripts/csv_to_npz.py`、`replay_npz.py`）**：`MotionLoader` 读取重定向后的广义坐标 CSV（30 fps），线性/球面插值至 50 fps 并计算线速度与 SO(3) 角速度；随后在 Isaac Lab 中关闭物理步进（仅 `sim.render()` + `scene.update()`）写出各刚体世界位姿与速度到 `/tmp/motion.npz`，自动推送至 WandB `motions` Registry；`replay_npz.py` 可从 Registry 拉取并在仿真中回放校验。
2. **非对称 MDP 与跟踪环境（`tasks/tracking/tracking_env_cfg.py`、`mdp/`）**：`TrackingEnvCfg` 默认配置 4096 并行环境（`sim.dt=0.005`、`decimation=4`）。策略观测（`PolicyCfg`）含动作指令、锚点位置/姿态误差、基座速度、关节相对位置/速度与上一帧动作并叠加噪声；特权观测（`PrivilegedCfg`）额外向 Critic 提供各刚体位置与朝向。奖励（`RewardsCfg`）综合全局锚点、相对身体位姿、刚体线/角速度指数误差以及动作变化率、关节限位与非足端/腕端碰撞惩罚；终止（`TerminationsCfg`）监控锚点高度/朝向偏差与末端高度偏差。
3. **训练与 ONNX 导出（`scripts/rsl_rl/train.py`、`play.py`、`my_on_policy_runner.py`）**：`train.py` 从 WandB Registry 下载 `motion.npz`，构建 `RslRlVecEnvWrapper` 与 `MotionOnPolicyRunner`（覆写 `save()` 在保存 checkpoint 时同步导出 ONNX 并关联 WandB 资产）；`play.py` 加载本地或 WandB run 权重，调用 `export_motion_policy_as_onnx` 与 `attach_onnx_metadata` 导出 `policy.onnx` 并进行仿真推理/录屏。

### 训练与资产流转流程

```mermaid
flowchart LR
    CSV["重定向 CSV 动作 (LAFAN1 等)"] --> C2N["scripts/csv_to_npz.py (FK 重采样至 50 Hz)"]
    C2N --> WandB["WandB Registry (motions artifact)"]
    WandB --> Train["scripts/rsl_rl/train.py (TrackingEnvCfg + MotionOnPolicyRunner)"]
    Train --> Play["scripts/rsl_rl/play.py"]
    Play --> ONNX["导出 policy.onnx + 元数据"]
    ONNX --> Deploy["下游部署 (motion_tracking_controller)"]
```

## 源码运行时序图

```mermaid
sequenceDiagram
    autonumber
    participant CLI as "scripts/rsl_rl/train.py"
    participant WandB as "WandB API / Registry"
    participant App as "Isaac Lab AppLauncher & Gym Env"
    participant Runner as "MotionOnPolicyRunner (rsl_rl)"
    participant Exp as "exporter.py (ONNX 导出)"
    CLI->>App: 解析 Hydra 任务配置并启动 Omniverse AppLauncher
    CLI->>WandB: "api.artifact(registry_name).download() 获取 motion.npz"
    CLI->>App: "gym.make(task, cfg=env_cfg) 并封装 RslRlVecEnvWrapper"
    CLI->>Runner: 初始化 MotionOnPolicyRunner 并转储 env/agent yaml/pkl
    loop PPO 迭代 (runner.learn)
        Runner->>App: "env.step(actions) 采集 PolicyCfg 与 PrivilegedCfg 观测"
        App-->>Runner: 返回步进观测、DeepMimic 跟踪奖励与终止信号
        Runner->>Runner: 更新 Actor-Critic 策略参数
        opt 到达保存周期且启用 wandb logger
            Runner->>Exp: "export_motion_policy_as_onnx() & attach_onnx_metadata()"
        end
    end
```

> 图依据：本时序图依据 `scripts/rsl_rl/train.py`、`scripts/rsl_rl/play.py` 与 `source/whole_body_tracking/whole_body_tracking/utils/my_on_policy_runner.py` 中的实际调用链路绘制。

## 工程实践

- **版本与外部资产前置条件**：`README.md` 锁定 Isaac Sim 4.5.0、Isaac Lab 2.1.0 与 Python 3.10；运行前需从 GCS 下载 `unitree_description.tar.gz` 解压至 `whole_body_tracking/assets/`，并登录 WandB 创建组织级 `Motions` Registry（且需配置 `WANDB_ENTITY` 为组织名而非个人用户名）。
- **`/tmp/motion.npz` 硬编码与迁移建议**：`scripts/csv_to_npz.py` 将临时 `motion.npz` 固定写入 `/tmp/`，如无 `/tmp` 写权限需按 README 提示修改脚本行号位置。鉴于该仓库已归档，新项目建议直接参考维护中的后继仓库 `mujocolab/mjlab`。

## 局限

本页基于提交 `9db915838b17` 的源码静态核对，且**上游仓库已归档（`archived: True`）不再维护**；未在本机配置 Isaac Sim 4.5.0 / Isaac Lab 2.1.0 环境、下载 Unitree 模型包或运行预处理、PPO 训练与 ONNX 导出验证。代码虽采用 MIT 许可，但引入的 LAFAN1/第三方动作数据集及外部资产仍受各自原许可约束。

## 关联页面

- [reinforcement-learning](../methods/reinforcement-learning.md)
- [policy-optimization](../methods/policy-optimization.md)
- [独立关联资料](../methods/beyondmimic.md)

## 参考来源

- [上游 GitHub](https://github.com/HybridRobotics/whole_body_tracking)
- [核对的 README](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/README.md)
- [训练脚本 scripts/rsl_rl/train.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/scripts/rsl_rl/train.py)
- [动作预处理 scripts/csv_to_npz.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/scripts/csv_to_npz.py)
- [环境配置 tracking_env_cfg.py](https://github.com/HybridRobotics/whole_body_tracking/blob/9db915838b17785c6fec90c91fe80b95b147e1bd/source/whole_body_tracking/whole_body_tracking/tasks/tracking/tracking_env_cfg.py)
- [档案与版本信息](../../sources/repos/repo-hybridrobotics-whole-body-tracking.md)

## 继续阅读

- [返回按主题索引](../../references/repos/robotics-and-ai-project-links.md)
