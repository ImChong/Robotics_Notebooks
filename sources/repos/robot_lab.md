# robot_lab

> 来源归档

- **标题：** robot_lab
- **类型：** repo
- **来源：** fan-ziqi（GitHub 个人项目）
- **链接：** https://github.com/fan-ziqi/robot_lab
- **版本 / 提交：** `v3.0.0`（`commit 26acb22`，`pyproject.toml` `version = "3.0.0"`）
- **Stars / Forks：** ~1.75k / 183+（2026-06）
- **入库日期：** 2026-04-20
- **最近复核：** 2026-12-07
- **核对范围：** 通读 `fan-ziqi/robot_lab@26acb22`（tag `v3.0.0`）完整 `README.md`、`pyproject.toml`、`docker/docker-compose.yaml`，以及核心源码 `source/robot_lab/robot_lab/__init__.py`、`tasks/__init__.py`、`assets/__init__.py`、`assets/unitree.py`、`tasks/manager_based/locomotion/velocity/velocity_env_cfg.py`、`mdp/curriculums.py`、`mdp/symmetry/anymal.py`、`config/quadruped/{anymal_d,unitree_a1,unitree_go2}/`、`tasks/manager_based/beyondmimic/tracking_env_cfg.py`、`tasks/direct/g1_amp/{g1_amp_env_cfg.py,g1_amp_env.py,motions/README.md}`、`scripts/reinforcement_learning/{train.py,rl_utils.py,rsl_rl/train.py,rsl_rl/play_cs.py,cusrl/train.py,skrl/train.py}`、`scripts/tools/{list_envs.py,beyondmimic/csv_to_npz.py}` 与全部 4 个 `tests/*.py`；未安装 Isaac Lab 运行仿真、下载资产或执行训练。
- **通读：** 已完成
- **一句话说明：** 基于 IsaacLab 的机器人 RL 扩展训练框架，在独立仓库中通过 `isaaclab.tasks` 插件入口注册 24+ 机型速度跟踪与 BeyondMimic/AMP 等 52 个 Gym 环境，3.0 版支持 Newton MJWarp 与 Isaac Sim PhysX 双物理后端，覆盖四足 / 轮足 / 人形多厂商机型。
- **沉淀到 wiki：** 是 → [`wiki/entities/robot-lab.md`](../../wiki/entities/robot-lab.md)

---

## 核心定位

**robot_lab** 是建立在 NVIDIA **IsaacLab** 之上的 RL 扩展库（*RL Extension Library for Robots*），允许用户在 **IsaacLab 核心仓库之外** 独立开发机器人资产、Gym 环境与训练脚本，不污染上游代码。

在 `v3.0.0`（`26acb22`）中，项目对齐 Isaac Lab 3.0 外部工程模板：通过 `pyproject.toml` 的 `[project.entry-points."isaaclab.tasks"]` 声明 `robot_lab = "robot_lab.tasks"`，由上游 `isaaclab` CLI（`list_envs`、`train`、`play`、`train_multigpu`、`zero_agent`、`random_agent`）自动发现任务；真机或 Gazebo 部署则交由同作者配套项目 **[rl_sar](https://github.com/fan-ziqi/rl_sar)** 承接。

---

## 版本依赖与运行时栈（README 与 `pyproject.toml`）

| robot_lab | Isaac Lab | Isaac Sim | Python / 包管理 |
|-----------|-----------|-----------|------------------|
| `main` / `v3.0.0` | `v3.0.0` | Isaac Sim 6.2（Newton 后端可选） | Python `>=3.12,<3.13` · `uv` |
| `v2.3.2` | `v2.3.2` | 4.5 / 5.0 / **5.1** | Python 3.11 · `pip` |
| `v2.2.2` | `v2.2.1` | 4.5 / 5.0 | Python 3.10 / 3.11 |
| `v2.1.1` | `v2.1.1` | 4.5 | Python 3.10 |
| `v1.1` | `v1.4.1` | 4.2 | Python 3.10 |

`v3.0.0` `pyproject.toml` 关键依赖与约束：

- 通过 `[tool.uv.sources]` 以可编辑路径指向同级目录 `../IsaacLab`（要求 `IsaacLab/` 与 `robot_lab/` 并列），并覆写锁定 `newton[sim]==1.6.1`、`mujoco~=3.12.0`、`mujoco-warp~=3.12.0`、`usd-exchange==3.0.1`、`torch==2.11.0`。
- **双物理后端分离**：速度跟踪任务通过 `RoughPhysicsCfg` 默认运行于 **Newton MJWarp**（配合 `uv sync --extra importers` 可在不安装完整 Isaac Sim/Kit 的情况下转换 URDF/MJCF）；而使用完整 Isaac Sim PhysX 时需单独环境 `UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv sync --extra isaacsim`。**BeyondMimic 与 G1 AMP 任务当前仍在环境配置中直接实例化 `PhysxCfg`**。
- `robot_lab/__init__.py` 在检测到 `standalone_importers_available()` 时预先 `import isaacsim.asset.importer.urdf`，确保在首个 USD stage 创建前完成 schema 注册。

---

## 支持机器人与环境（源码注册实测）

Gym 命名规范：`RobotLab-Isaac-[Task]-[Terrain]-[Robot]-v0`（`Rough` / `Flat` 成对注册），由 `robot_lab/tasks/__init__.py` 调用 `isaaclab_tasks.utils.import_packages(__name__, ["utils", "mdp"])` 递归触发注册。`v3.0.0` 源码共注册 **52 个 Gym 环境 ID**：

| 类别 | 机器人型号（24 种代表机型） | 环境 ID 示例 |
|------|----------------------------|-------------|
| **四足（8）** | Anymal D（含 Play）、Unitree Go2/B2/A1、Deeprobotics Lite3、Zsibot ZSL1、Magiclab MagicDog、Agibot D1 | `RobotLab-Isaac-Velocity-Rough-Unitree-Go2-v0` |
| **轮足（6）** | Unitree Go2W/B2W、Deeprobotics M20、DDTRobot Tita、Zsibot ZSL1W、Magiclab MagicDog-W | `RobotLab-Isaac-Velocity-Rough-Unitree-Go2W-v0` |
| **人形（10）** | Unitree G1/H1、FFTAI GR1T1/GR1T2、Booster T1、RobotEra Xbot、Openloong Loong、RoboParty ATOM01、Magiclab MagicBot-Gen1/Z1 | `RobotLab-Isaac-Velocity-Rough-Unitree-G1-v0` |

除上表 48 个 Velocity 环境外，源码另注册 4 个专项任务：

- **A1 HandStand**（`config/others/unitree_a1_handstand`）：Flat / Rough 倒立环境（2 个 ID）。
- **BeyondMimic（G1）**：`RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0`（基于 `ManagerBasedRLEnvCfg` + `PhysxCfg`）。
- **G1 AMP Dance**：`RobotLab-Isaac-G1-AMP-Dance-Direct-v0`（基于 `DirectRLEnvCfg` + `PhysxCfg` + SKRL AMP）。
- **Anymal D 对称与蒸馏**：`Isaac-Velocity-Flat-Anymal-D-v0` 额外注册了 `rsl_rl_with_symmetry_cfg_entry_point` 与 `rsl_rl_distillation_cfg_entry_point` 等入口。

---

## 仓库结构与核心模块机制

```text
robot_lab/
├── pyproject.toml                       # v3.0.0 uv 工作区配置与 isaaclab.tasks entry-point
├── source/robot_lab/robot_lab/
│   ├── __init__.py                      # 预加载 standalone URDF importer，导入 tasks
│   ├── assets/                          # 11 个厂商资产配置 + data/Robots URDF/网格（ROBOT_LAB_ASSETS_DIR）
│   └── tasks/
│       ├── __init__.py                  # import_packages 递归发现并 gym.register 全部任务
│       ├── manager_based/
│       │   ├── locomotion/velocity/     # LocomotionVelocityRoughEnvCfg、mdp（含 symmetry/curriculums）、26 个 config
│       │   └── beyondmimic/             # BeyondMimicEnvCfg、MotionCommandCfg、全身跟踪奖励与终止
│       └── direct/g1_amp/               # G1AmpEnv（DirectRLEnv）、motions/ 转换与重放工具
├── scripts/
│   ├── reinforcement_learning/          # 统一 train/play 与 rsl_rl / cusrl / skrl 入口及 play_cs.py
│   └── tools/                           # list_envs、zero/random agent、convert_urdf/mjcf、beyondmimic 工具
├── tests/                               # test_registration / test_curriculums / test_motion_tools / test_tracking_motion
└── docker/                              # 基于 ISAACLAB_BASE_IMAGE 构建 robot-lab 容器镜像
```

关键源码设计核对要点：

1. **跨后端资产定义（`assets/unitree.py`）**：`ArticulationCfg.spawn.articulation_props` 同时传入 `PhysxArticulationCfg` 与 `NewtonArticulationCfg`；`DCMotorCfg` 设置 `joint_effort_limit=1.0e9` 以保留 Isaac Lab 2.x 显式执行器的力矩限幅语义。README 要求新资产保持 `run_asset_transformer=True` 与 `run_multi_physics_conversion=True`，跨版本/跨后端迁移 checkpoint 时通过 `ArticulationCfg.joint_ordering` / `body_ordering` 对齐原生关节顺序。
2. **速度跟踪基类（`velocity_env_cfg.py`）**：`LocomotionVelocityRoughEnvCfg` 默认 `num_envs=4096`、`dt=0.005`、`decimation=4`、`episode_length_s=20.0`、`use_newton_actuators=True`；`ObservationsCfg` 区分带均匀噪声的 `PolicyCfg` 与无噪声特权 `CriticCfg`；`EventCfg` 覆盖 startup（材质/基座与连杆质量/COM）、reset（外力矩/关节/执行器 PD 增益/初始位姿）与 interval（速度推扰）；`RewardsCfg` 通过 `disable_zero_weight_rewards()` 裁剪权重为 0 的项；`curriculums.py` 提供 `command_levels_lin_vel` / `command_levels_ang_vel`（在 `common_step_counter % max_episode_length == 0` 且跟踪奖励超过 80% 权重时按 `[-0.1, 0.1]` 扩增指令范围，并用 `_original_vel_*` 防止重复 reset 缩小范围）。
3. **对称增广（`mdp/symmetry/anymal.py`）**：`compute_symmetric_states` 为 ANYmal 生成原始、左右镜像、前后镜像与对角镜像 4 倍批次观测/动作增广（相应翻转速度/重力符号与关节下标并取反 HAA/HFE/KFE 符号）。
4. **模仿任务（`beyondmimic` 与 `g1_amp`）**：`BeyondMimicEnvCfg` 跟踪参考动作全局锚点与相对身体位姿/速度，新 `.npz` 按 `joint_names`/`body_names` 名称解析顺序（默认 `quaternion_order="xyzw"`）；`G1AmpEnv` 继承 `DirectRLEnv`，维护 `num_amp_observations=3` 历史帧缓冲写入 `extras["amp_obs"]`，并将指数模仿奖励（关节位置/速度、根位置/朝向）与基础正则奖励组合。
5. **单元测试覆盖（`tests/`）**：4 个测试文件覆盖 `isaaclab list_envs` 任务发现与 SKRL/CusRL 入口解析、`command_levels_*` 重复 reset 防护、AMP `MotionLoader` 采样插值/四元数顺序/世界系角速度、BeyondMimic `MotionLoader` 命名顺序解析与 `feet_height_body` 切片索引，但均不执行完整仿真训练循环。

---

## 支持的 RL 框架与典型命令

| 框架 | 角色 | `v3.0.0` 入口示例 |
|------|------|---------|
| **RSL-RL** | 主训练器（含 `train_multigpu` 与自定义场景回放 `play_cs.py --map`） | `uv run --extra importers isaaclab train --rl_library rsl_rl --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --viz none physics=newton_mjwarp` |
| **CusRL** | 项目内独立集成（经 `setup_preset_cli` + `IsaacLabEnvAdapter` 构造 `cusrl.Trainer`） | `uv run --extra importers --extra cusrl python scripts/reinforcement_learning/cusrl/train.py --task RobotLab-Isaac-Velocity-Flat-Unitree-Go2-v0 --viz none physics=newton_mjwarp` |
| **SKRL** | Direct AMP 与部分 Flat 任务（`--extra skrl`） | `UV_PROJECT_ENVIRONMENT=.venv-isaacsim uv run --extra isaacsim --extra skrl isaaclab train --rl_library skrl --task RobotLab-Isaac-G1-AMP-Dance-Direct-v0 --algorithm AMP --viz none` |

---

## BeyondMimic / G1 AMP 数据与工具链

1. **BeyondMimic（G1）**：`scripts/tools/beyondmimic/csv_to_npz.py`（CSV → 含 `joint_names` / `body_names` / `body_pos_w` / `body_quat_w` 等字段的 `.npz`，默认 `output_fps=50`）→ `replay_npz.py`（`--viz kit` 回放）→ `isaaclab train --rl_library rsl_rl --task RobotLab-Isaac-BeyondMimic-Flat-Unitree-G1-v0`。
2. **G1 AMP**：`tasks/direct/g1_amp/motions/csv2npz.py`（需 `--extra motion` 安装 `pandas`/`pin`/`xacrodoc`）→ `motion_viewer.py` / `motion_replayer.py` 预览 → SKRL `--algorithm AMP` 训练。

---

## Sim2Real 与社区

- **真机 / Gazebo 部署**：官方 README 指向 **[rl_sar](https://github.com/fan-ziqi/rl_sar)**，与 robot_lab 训练产物衔接。
- **讨论区**：[GitHub Discussions](https://github.com/fan-ziqi/robot_lab/discussions)、[Discord](http://www.robotsfan.com/dc_robot_lab)。

---

## 与本项目其他资料的关系

| 资料 | 关系 |
|------|------|
| [isaac_gym_isaac_lab.md](isaac_gym_isaac_lab.md) | robot_lab 建立在 IsaacLab 之上 |
| [legged_gym.md](legged_gym.md) | 同类足式 RL 训练栈；legged_gym 为 Isaac Gym 时代工程范本 |
| [unitree.md](unitree.md) | Go2/G1/H1 等是 robot_lab 主力机型 |
| [openloong.md](../repos/openloong.md) | Openloong Loong 已注册 Velocity 环境 |
| [atom01_train.md](atom01_train.md) | RoboParty ATOM01 在 robot_lab 有 Rough 环境注册 |
