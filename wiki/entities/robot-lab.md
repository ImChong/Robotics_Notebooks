---
type: entity
tags: [repo, framework, reinforcement-learning, isaac-lab, unitree, sim2real]
status: complete
updated: 2026-12-07
related:
  - ../concepts/wheel-legged-quadruped.md
  - ../concepts/wheel-legged-biped.md
  - ./tita-rl.md
  - ./isaac-gym-isaac-lab.md
  - ./legged-gym.md
  - ./unitree.md
  - ./unitree-rl-lab.md
  - ./deeprobotics-rl-training.md
  - ./ddt-lab.md
  - ./cyclo-lab.md
  - ./robotis.md
  - ./openloong.md
  - ./roboparty-train.md
  - ./robo-orchard-lab.md
  - ../methods/beyondmimic.md
  - ./paper-aware-wheeled-legged-reflexive-evasion.md
  - ./paper-cmoe.md
sources:
  - ../../sources/repos/robot_lab.md
  - ../../sources/papers/aware_arxiv_2604_23761.md
summary: "robot_lab 是基于 NVIDIA IsaacLab 的机器人 RL 扩展库，在独立仓库中注册 24+ 速度跟踪环境与 BeyondMimic/AMP 等任务，覆盖四足、轮足与人形多厂商机型，训练后可通过 rl_sar 衔接 Gazebo/真机部署。"
---

# robot_lab (IsaacLab 扩展框架)

**robot_lab** 是由 `fan-ziqi` 维护的 **IsaacLab 生态扩展库**：在核心仓库外独立开发机器人资产、Gym 环境与训练脚本，避免 fork 上游 Isaac Lab。截至 2026-06，README 列出 **24 个 Velocity-Rough 主干环境**（四足 8 / 轮足 6 / 人形 10），并集成 **BeyondMimic**、**AMP Dance**、对称增广与策略蒸馏等实验管线。

> **命名区分：** 地平线文档站路径亦含 `robot_lab/`（如 [RoboOrchardLab](./robo-orchard-lab.md)、[HoloMotion](./holomotion.md)），指 **Horizon 组织托管的 GitHub Pages**，与本页所述 **`fan-ziqi/robot_lab` Isaac Lab 扩展** 不是同一项目。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| URDF | Unified Robot Description Format | 统一机器人描述格式 |
| USD | Universal Scene Description | Omniverse/Isaac 场景与资产描述格式 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse 的机器人学习训练框架 |
| RSL-RL | Robotic Systems Lab RL | ETH RSL 系 PPO 训练库，robot_lab 默认训练后端 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机的工程主线 |

## 核心定位

在机器人学习工具链中，robot_lab 扮演 **「Isaac Lab 之上的机型与任务适配层」**：

- **Isaac Lab 核心** 提供物理仿真、传感器与 `ManagerBasedRLEnv` / Direct 环境接口。
- **robot_lab** 提供多厂商 **URDF/USD 资产**、**速度跟踪 / 模仿 / AMP** 任务配置，以及 **RSL-RL / CusRL / SKRL** 统一训练入口。
- **rl_sar**（同作者）承接 **Gazebo / 真机** 策略部署，形成「仿真训练 → 实机运行」闭环。[CMoE](./paper-cmoe.md) 官方 README 也写明 G1 真机部署叠在 `rl_sar` 上。

## 流程总览

```mermaid
flowchart LR
  subgraph assets["资产与注册"]
    A[URDF/USD + assets 配置]
    G[gym.register<br/>RobotLab-Isaac-*-v0]
  end
  subgraph train["仿真训练"]
    E[ManagerBased / Direct 环境]
    R[RSL-RL / CusRL / SKRL]
    C[checkpoint + TensorBoard]
  end
  subgraph deploy["部署（可选）"]
    S[rl_sar]
    H[Gazebo / 真机]
  end
  A --> G --> E --> R --> C --> S --> H
```

## 源码运行时序图

入口命令（CusRL 路径，脚本在本仓内完整可读）：`uv run --extra importers --extra cusrl python scripts/reinforcement_learning/cusrl/train.py --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --viz none physics=newton_mjwarp`。RSL-RL 路径为 `uv run --extra importers isaaclab train --rl_library rsl_rl --task ... --viz none physics=newton_mjwarp`。

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户命令行
    participant T as cusrl/train.py
    participant RT as robot_lab.tasks
    participant GY as gym 注册表
    participant IL as isaaclab_tasks 与 launch_simulation
    participant ENV as ManagerBasedRLEnv
    participant TR as cusrl.Trainer
    U->>T: 运行 train.py 并传入 --task 与 physics 覆盖项
    T->>RT: import robot_lab.tasks
    RT->>GY: import_packages 递归导入并 gym.register 各任务 id
    T->>IL: setup_preset_cli 解析参数 并 resolve_task_config
    IL-->>T: 返回 env_cfg 与 agent_cfg 即 TrainerCfg
    T->>IL: launch_simulation 启动仿真后端
    T->>ENV: gym.make 任务 id 并传入 env_cfg
    T->>TR: 用 IsaacLabEnvAdapter 包装环境并构造 Trainer
    loop 训练迭代 max_iterations
        TR->>ENV: 策略动作 step 并收集 rollout
        TR->>TR: PPO 更新 并按 save_interval 存 checkpoint
    end
    TR-->>U: 日志写入 logs/cusrl/实验名/时间戳 供 TensorBoard 查看
    T->>ENV: env.close
```

图依据：`fan-ziqi/robot_lab@26acb22`（2026-12-07 核对），通读了 `README.md` 的 Train 与 CusRL 章节、`scripts/reinforcement_learning/train.py`、`rsl_rl/train.py`、`cusrl/train.py`、`robot_lab/tasks/__init__.py`、Go2 任务的 `__init__.py` 注册、`flat_env_cfg.py` 与 `agents/rsl_rl_ppo_cfg.py`。`resolve_task_config`、`run_train_cli`、`cusrl.Trainer` 内部属上游 Isaac Lab / CusRL 依赖、不在本仓内，图中只画到调用边界；未安装 Isaac Lab、未下载资产、未运行训练。注意该版本（pyproject `3.0.0`）已改用 `uv` 与 Newton/MJWarp 物理后端，与上文「版本与安装要点」中的 `v2.3.2` 分支描述不同；BeyondMimic 与 AMP 任务在 README 中仍直接配置 Isaac Sim PhysX。

## 关键特性

1. **多厂商硬件覆盖**：除 Unitree、Anymal、FFTAI、Booster、RobotEra 等常见机型外，2026 版 README 新增 **Zsibot**、**Magiclab**（四足/轮足/人形）、**Agibot D1**、**Openloong Loong**、**RoboParty ATOM01** 等注册环境；轮足专题见 [轮足四足机器人](../concepts/wheel-legged-quadruped.md)（含 [AWARE](./paper-aware-wheeled-legged-reflexive-evasion.md) 在 **Deeprobotics M20** 上的高动态反射避障案例），OpenLoong 整机栈见 [OpenLoong](./openloong.md)，ATOM01 训练仓见 [atom01_train](./roboparty-train.md)。若只做单一厂商官方栈，对照 [unitree_rl_lab](./unitree-rl-lab.md)、[Deep Robotics rl_training](./deeprobotics-rl-training.md)、[DDT_Lab](./ddt-lab.md)、[ROBOTIS cyclo_lab](./cyclo-lab.md)（本仓是跨厂商社区扩展，不是厂商官方唯一入口）。
2. **模块化扩展**：新机器人遵循 `assets/` → `tasks/.../config/<robot>/` → `gym.register` 三层模板，与 Isaac Lab 官方扩展规范一致。
3. **多训练后端**：**RSL-RL** 为主（含多 GPU / 多节点 `--distributed`）；**CusRL** 为实验替代；**SKRL** 用于 G1 **AMP Dance** 等 Direct 任务。
4. **模仿与风格任务**：
   - **[BeyondMimic](../methods/beyondmimic.md)**：`RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0`，配套 CSV→NPZ 与回放工具链。
   - **AMP Dance / A1 Handstand / Anymal 对称增广与蒸馏**：README 列为 Experimental，适合研究复现而非默认 baseline。
5. **工程配套**：Docker（`isaac-lab-base` → `robot-lab` 镜像）、pre-commit、IDE `setup_python_env` 任务、USD 缓存清理说明。

## 版本与安装要点

| robot_lab 分支/标签 | Isaac Lab | Isaac Sim |
|--------------------|-----------|-----------|
| `main` / `v2.3.2` | `v2.3.2` | 4.5 / 5.0 / **5.1** |

安装：在 **已安装 Isaac Lab 的 Python** 环境中 `git clone` 本仓（与 IsaacLab 目录并列），执行 `python -m pip install -e source/robot_lab`，用 `python scripts/tools/list_envs.py` 验证扩展加载。

## 关联页面

- [Isaac Gym / Isaac Lab](./isaac-gym-isaac-lab.md)
- [legged_gym](./legged-gym.md)
- [Unitree 品牌主页](./unitree.md)
- [轮足四足机器人（四轮足）](../concepts/wheel-legged-quadruped.md)
- [轮腿双足](../concepts/wheel-legged-biped.md)
- [tita_rl](./tita-rl.md) — TITA 的 Isaac Gym 官方仓；本仓机型表含 Tita 属 Isaac Lab 社区扩展
- [AWARE（M20 高动态反射避障）](./paper-aware-wheeled-legged-reflexive-evasion.md)
- [BeyondMimic](../methods/beyondmimic.md)
- [OpenLoong（青龙）](./openloong.md)
- [Atom01 Train](./roboparty-train.md)
- [unitree_rl_lab](./unitree-rl-lab.md)
- [Deep Robotics rl_training](./deeprobotics-rl-training.md)
- [DDT_Lab](./ddt-lab.md)
- [ROBOTIS cyclo_lab](./cyclo-lab.md)
- [强化学习 (Reinforcement Learning)](../methods/reinforcement-learning.md)
- [CMoE](./paper-cmoe.md) — 官方真机部署叠在 rl_sar 上

## 参考来源

- [sources/repos/robot_lab.md](../../sources/repos/robot_lab.md)
- [fan-ziqi/robot_lab（GitHub）](https://github.com/fan-ziqi/robot_lab)

## 推荐继续阅读

- [Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) — 前置依赖与 conda 安装路径
- [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar) — Gazebo / 真机策略部署配套
- [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) — BeyondMimic 上游参考实现
