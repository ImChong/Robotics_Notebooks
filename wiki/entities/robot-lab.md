---
type: entity
tags: [repo, framework, reinforcement-learning, isaac-lab, unitree, sim2real]
status: complete
updated: 2026-12-11
code: https://github.com/fan-ziqi/robot_lab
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
original:
  - ../../sources/repos/robot_lab.md
summary: "robot_lab 是基于 NVIDIA IsaacLab 的机器人 RL 扩展库，在独立仓库中通过 isaaclab.tasks 入口注册 24+ 机型速度跟踪与 BeyondMimic/AMP 等 52 个 Gym 环境，覆盖四足、轮足与人形；3.0 版支持 Newton MJWarp 与 Isaac Sim PhysX 双后端，训练后可通过 rl_sar 衔接 Gazebo/真机部署。"
---

# robot_lab (IsaacLab 扩展框架)

## 一句话定义

**robot_lab** 是由 `fan-ziqi` 维护的 **IsaacLab 生态扩展库**：在核心仓库外以标准 Python 包与 `isaaclab.tasks` 插件入口开发机器人资产、Gym 环境与训练脚本，避免 fork 上游 Isaac Lab。按 `v3.0.0`（`26acb22`）源码核对，仓库注册了覆盖 **24 种代表机型**（四足 8 / 轮足 6 / 人形 10）的 48 个速度跟踪环境及 **A1 HandStand**、**BeyondMimic**、**AMP Dance** 等共 **52 个 Gym 环境 ID**。

> **命名区分：** 地平线文档站路径亦含 `robot_lab/`（如 [RoboOrchardLab](./robo-orchard-lab.md)、[HoloMotion](./holomotion.md)），指 **Horizon 组织托管的 GitHub Pages**，与本页所述 **`fan-ziqi/robot_lab` Isaac Lab 扩展** 不是同一项目。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| RL | Reinforcement Learning | 通过与环境交互最大化长期回报来学习策略的范式 |
| URDF | Unified Robot Description Format | 统一机器人描述格式，存放连杆、关节与惯量定义 |
| MJCF | MuJoCo XML Format | MuJoCo 模型描述格式，可配合工具链转换为仿真资产 |
| USD | Universal Scene Description | Omniverse/Isaac 场景与多物理属性描述格式 |
| MDP | Markov Decision Process | Isaac Lab `ManagerBasedRLEnv` 组织观测/动作/奖励/终止/课程的数学框架 |
| AMP | Adversarial Motion Prior | 用对抗判别约束状态转移接近专家运动分布的先验 |
| Isaac Lab | NVIDIA Isaac Lab | 基于 Omniverse / Newton 的机器人学习训练框架 |
| RSL-RL | Robotic Systems Lab RL | ETH RSL 系 PPO 训练库，robot_lab 默认训练后端 |
| Sim2Real | Simulation to Real | 仿真策略迁移真机的工程主线 |

## 为什么重要

在机器人学习工具链中，robot_lab 扮演 **「Isaac Lab 之上的跨厂商机型与任务适配层」**，解决三类高频工程痛点：

1. **避免 fork 上游 Isaac Lab**：通过 `pyproject.toml` 注册 `[project.entry-points."isaaclab.tasks"]`，无需修改或拷贝 `IsaacLab/` 核心源码即可让 `isaaclab list_envs` / `train` / `play` 原生发现扩展任务。
2. **多厂商统一基线模板**：将 Unitree、Anymal、Deeprobotics、DDTRobot、FFTAI、Booster、RobotEra、OpenLoong、RoboParty、MagicLab、Zsibot、Agibot 等多形态机身收敛到同一套 `LocomotionVelocityRoughEnvCfg` 与 `ManagerBasedRLEnv` 范式下，方便横向对照与二次开发。
3. **打通「仿真训练 → 实机运行」与 3.0 双物理迁移**：配合同作者的 **[rl_sar](https://github.com/fan-ziqi/rl_sar)** 承接 Gazebo / 真机策略部署（[CMoE](./paper-cmoe.md) 官方 README 亦写明 G1 真机部署叠在 `rl_sar` 上）；`v3.0.0` 进一步在同一套 `ArticulationCfg` 资产下提供 **Newton MJWarp** 与 **Isaac Sim PhysX** 双物理后端路径。

## 核心原理

robot_lab 的内部实现围绕 **「插件式任务注册 + 跨后端资产描述 + 模块化 MDP 家族 + 多训练器适配」** 四层展开：

1. **插件入口与自动发现**：`robot_lab/__init__.py` 在检测到 `standalone_importers_available()` 时预先导入 `isaacsim.asset.importer.urdf` 注册 USD schema，再导入 `robot_lab.tasks`；`tasks/__init__.py` 调用 `isaaclab_tasks.utils.import_packages(__name__, ["utils", "mdp"])` 递归加载子包，触发各机型 `__init__.py` 中的 `gym.register(...)`。
2. **双物理后端资产与执行器配置**：以 `assets/unitree.py` 为例，同一机器人同时配置 `PhysxArticulationCfg` 与 `NewtonArticulationCfg`（`articulation_props` 列表），并用 `DCMotorCfg(joint_effort_limit=1.0e9, ...)` 保留 Isaac Lab 2.x 显式执行器的力矩限幅语义。Velocity 任务基类 `LocomotionVelocityRoughEnvCfg` 使用 `RoughPhysicsCfg()` 并开启 `use_newton_actuators = True`，默认对接 **Newton MJWarp**；而 `BeyondMimicEnvCfg` 与 `G1AmpDanceEnvCfg` 仍直接配置 `PhysxCfg`。
3. **共享 MDP 基类与任务特化**：
   - **速度跟踪（`locomotion/velocity`）**：`LocomotionVelocityRoughEnvCfg`（`dt=0.005`、`decimation=4`、`episode_length_s=20.0`、`num_envs=4096`）采用非对称观测（`PolicyCfg` 启用均匀传感器噪声，`CriticCfg` 保留无噪声特权信息）、`UniformThresholdVelocityCommandCfg` 速度指令、startup/reset/interval 域随机化、通过 `disable_zero_weight_rewards()` 裁剪的稀疏激活奖励表，以及 `command_levels_lin_vel` / `command_levels_ang_vel` 自适应指令课程。`mdp/symmetry/anymal.py` 提供原始、左右、前后、对角 4 倍对称增广。
   - **全身动作模仿（`beyondmimic` / `g1_amp`）**：[BeyondMimic](../methods/beyondmimic.md) 基于 `ManagerBasedRLEnvCfg` 追踪参考锚点与相对身体姿态，通过关节/身体名称绑定 `.npz` 动作以兼容不同导入器顺序；`G1AmpEnv` 继承 `DirectRLEnv`，维护 `num_amp_observations=3` 历史帧缓冲写入 `extras["amp_obs"]`，供 SKRL AMP 判别器与指数模仿奖励联合优化。
4. **多训练器入口**：`scripts/reinforcement_learning/train.py` 与 `rsl_rl/`、`skrl/` 兼容脚本设置 `wp.config.enable_backward = False` 后委托上游 `run_train_cli`（并将 `--headless` 映射为 `--viz none`）；**CusRL** 作为独立集成，经 `setup_preset_cli` + `resolve_task_config` + `launch_simulation` 启动后，用 `cusrl.environment.IsaacLabEnvAdapter` 包装 Gym 环境构造 `cusrl.Trainer`。

## 流程总览

```mermaid
flowchart LR
  subgraph assets["资产与注册"]
    A["URDF/USD + assets 配置"]
    G["gym.register<br/>RobotLab-Isaac-*-v0"]
  end
  subgraph train["仿真训练"]
    E["ManagerBased / Direct 环境"]
    R["RSL-RL / CusRL / SKRL"]
    C["checkpoint + TensorBoard"]
  end
  subgraph deploy["部署（可选）"]
    S["rl_sar"]
    H["Gazebo / 真机"]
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

## 工程实践

### 机型覆盖与同生态定位

- **多厂商硬件覆盖**：`v3.0.0` 覆盖 **8 种四足**（Anymal D、Unitree Go2/B2/A1、Deeprobotics Lite3、Zsibot ZSL1、Magiclab MagicDog、Agibot D1）、**6 种轮足**（Unitree Go2W/B2W、Deeprobotics M20、DDTRobot Tita、Zsibot ZSL1W、Magiclab MagicDog-W）与 **10 种人形**（Unitree G1/H1、FFTAI GR1T1/GR1T2、Booster T1、RobotEra Xbot、Openloong Loong、RoboParty ATOM01、Magiclab MagicBot-Gen1/Z1），另含 A1 HandStand、BeyondMimic（G1）与 G1 AMP Dance（Direct）。
- **站内关联定位**：轮足专题见 [轮足四足机器人](../concepts/wheel-legged-quadruped.md)（含 [AWARE](./paper-aware-wheeled-legged-reflexive-evasion.md) 在 **Deeprobotics M20** 上的高动态反射避障案例），OpenLoong 整机栈见 [OpenLoong](./openloong.md)，ATOM01 训练仓见 [atom01_train](./roboparty-train.md)。若仅面向单一厂商官方栈，可对照 [unitree_rl_lab](./unitree-rl-lab.md)、[Deep Robotics rl_training](./deeprobotics-rl-training.md)、[DDT_Lab](./ddt-lab.md)、[ROBOTIS cyclo_lab](./cyclo-lab.md)。

### 版本矩阵与环境安装

| robot_lab 分支 / 标签 | Isaac Lab | Isaac Sim | Python / 包管理 |
|----------------------|-----------|-----------|------------------|
| `main` / `v3.0.0` | `v3.0.0` | Isaac Sim 6.2（Newton 后端可选） | Python `>=3.12,<3.13` · `uv` |
| `v2.3.2` | `v2.3.2` | 4.5 / 5.0 / **5.1** | Python 3.11 · `pip` |
| `v2.2.2` | `v2.2.1` | 4.5 / 5.0 | Python 3.10 / 3.11 |
| `v2.1.1` | `v2.1.1` | 4.5 | Python 3.10 |
| `v1.1` | `v1.4.1` | 4.2 | Python 3.10 |

- **`v3.0.0`（`uv` 并列工作区，推荐）**：将 `IsaacLab`（`v3.0.0`）与 `robot_lab` 克隆在同一父目录下，在 `robot_lab/` 执行 `uv sync --extra importers` 即可在无完整 Isaac Sim 时运行 Newton MJWarp 速度任务，并用 `uv run --extra importers isaaclab list_envs --show_presets` 验证注册。
- **完整 Isaac Sim PhysX 独立环境**：因 `isaacsim` 主包会遮蔽独立导入器命名空间，PhysX 与 BeyondMimic / G1 AMP 需另建环境：`UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv sync --extra isaacsim`（如已有预配置环境则可执行 `uv pip install --no-deps -e .`）。
- **Docker**：基于 Isaac Lab v3.0.0 基础镜像设置 `docker/.env.base` 的 `ISAACLAB_BASE_IMAGE` 后，通过 `docker compose --env-file .env.base --file docker/docker-compose.yaml build robot-lab` 构建容器。

### 常用训练、回放与新增机型步骤

```bash
# 1. Newton MJWarp 无界面冒烟与 RSL-RL 训练 / 播放
uv run --extra importers isaaclab zero_agent --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --num_envs 4 --max_steps 100 --viz none physics=newton_mjwarp
uv run --extra importers isaaclab train --rl_library rsl_rl --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --viz none physics=newton_mjwarp
uv run --extra importers isaaclab play --rl_library rsl_rl --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --checkpoint latest --num_envs 4 --viz newton_gl physics=newton_mjwarp

# 2. Isaac Sim PhysX（含 BeyondMimic CSV→NPZ 与 SKRL G1 AMP）
UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv run --extra isaacsim python scripts/tools/beyondmimic/csv_to_npz.py -f /path/to/motion.csv --input_fps 60 --viz none --exit_after_save
UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv run --extra isaacsim isaaclab train --rl_library rsl_rl --task RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0 --viz none env.commands.motion.motion_file=/path/to/motion.npz
UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv run --extra isaacsim --extra skrl isaaclab train --rl_library skrl --task RobotLab-Isaac-G1-AMP-Dance-Direct-v0 --algorithm AMP --viz none
```

- 自定义 USD 场景回放使用 `scripts/reinforcement_learning/rsl_rl/play_cs.py --map /path/to/scene.usd`；Anymal-D 对称增广与蒸馏分别通过 `--agent rsl_rl_with_symmetry_cfg_entry_point` 与 `--agent rsl_rl_distillation_cfg_entry_point` 切换。
- 新增机器人按 `assets/`（使用 `ROBOT_LAB_ASSETS_DIR` 拼接路径）→ `tasks/.../config/<robot>/`（`flat_env_cfg.py` / `rough_env_cfg.py` + `agents/`）→ `__init__.py` `gym.register` 三层添加；README 强调保持 `run_asset_transformer=True`、`run_multi_physics_conversion=True`，并在 `self.sim.physics.newton_mjwarp.solver_cfg` 设置求解器容量，训练前必须在双后端分别核对初始状态、接触、观测与重置行为。

## 局限与风险

1. **强版本与目录路径绑定**：`v3.0.0` 的 `pyproject.toml` 通过相对路径 `../IsaacLab` 可编辑依赖 Isaac Lab v3.0.0，并锁定 `python>=3.12,<3.13`、`newton[sim]==1.6.1`、`torch==2.11.0` 等版本；目录结构或上游版本不一致会直接阻断依赖解析。历史 `v2.3.2` 分支则对应 Isaac Sim 4.5–5.1 与 Python 3.11，二者配置与 API 不直接兼容。
2. **双物理后端尚未全任务统一**：Velocity 任务默认使用 Newton MJWarp，但 BeyondMimic 与 G1 AMP 任务仍直接实例化 `PhysxCfg`，需单独维护 `.venv-isaacsim` 环境；且完整 Isaac Sim 环境下执行 URDF 导入仍需开启 `--viz kit`。
3. **跨版本 / 跨后端迁移与实验任务风险**：按 README 说明，由 2.x 显式排序或未合并传感器连杆配置的旧 checkpoint 迁往 3.0 时，必须显式配置 `ArticulationCfg.joint_ordering` / `body_ordering` 或重新转换 BeyondMimic 动作包；短时冒烟测试（`zero_agent`）不代表策略可收敛或具备迁移质量。`AMP Dance`、`A1 Handstand`、`Anymal` 对称增广与蒸馏更偏研究实验基线，调参需逐机型验证。
4. **定位边界与测试覆盖**：本仓为社区跨厂商扩展库，不包含真机底层驱动或 Gazebo 运行时（需额外集成 `rl_sar`），与厂商官方仓库的硬件接口、安全限幅与部署约定可能存在差异；仓库内 `tests/` 的 4 个单元测试仅检查任务注册、课程初始化与动作加载数学逻辑，未覆盖真实 GPU 物理仿真 rollout。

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
- [sources/papers/aware_arxiv_2604_23761.md](../../sources/papers/aware_arxiv_2604_23761.md)
- [fan-ziqi/robot_lab（GitHub）](https://github.com/fan-ziqi/robot_lab)

## 推荐继续阅读

- [Isaac Lab 安装指南](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html) — 前置依赖与安装路径
- [Isaac Lab Newton 资产准备指南](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/docs/source/how-to/prepare_asset_for_newton.rst) — Newton / PhysX 多物理资产配置参考
- [fan-ziqi/rl_sar](https://github.com/fan-ziqi/rl_sar) — Gazebo / 真机策略部署配套
- [HybridRobotics/whole_body_tracking](https://github.com/HybridRobotics/whole_body_tracking) — BeyondMimic 上游参考实现
