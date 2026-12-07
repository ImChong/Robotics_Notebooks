# wheel_legged_genesis

> 来源归档

- **标题：** wheel_legged_genesis（Genesis 双轮足 RL）
- **类型：** repo
- **来源：** Albusgive（个人 / 社区）
- **链接：** https://github.com/Albusgive/wheel_legged_genesis
- **星标（截至 2026-08-28）：** 368
- **最近推送：** 2025-07-10
- **核心版本：** `Albusgive/wheel_legged_genesis@d34f4a1`
- **主要语言：** Python / C++
- **许可证：** MIT
- **分类：** 强化学习训练 / Genesis / 轮腿双足 / sim2sim
- **入库日期：** 2026-08-28
- **核对范围：** 通读 `Albusgive/wheel_legged_genesis@d34f4a1` 仓库 `README.md`、`pyproject.toml`、`sim2sim/README.md`，以及核心源码模块 `locomotion/wheel_legged_train.py`、`locomotion/wheel_legged_eval.py`、`locomotion/wheel_legged_env.py`、`locomotion/model_test.py`、`point_foot_loc/point_foot_train.py`、`point_foot_loc/point_foot_eval.py`、`assets/terrain/agent_train_gym.py`、`assets/mjcf/CJ-003/CJ-003-wheelfoot.xml`、`sim2sim/scence.xml`、`sim2sim/gs2mj.py`、`sim2sim/cpp/gs2mj.cpp`、`sim2sim/cpp/include/sim_cfg.h`、`sim2sim/obs_data/state_observer.py`、`onnx/pt2onnx.py`、`utils/gamepad.py` 与 `rsl_rl/rsl_rl/runners/on_policy_runner.py`、`rsl_rl/rsl_rl/algorithms/ppo.py`；仅静态代码与文档核对，未运行 Genesis 训练或 MuJoCo 仿真。
- **通读：** 已完成
- **一句话说明：** 在 Genesis 上用 vendored RSL-RL 训练双轮足（CJ-003 wheelfoot / pointfoot），含域随机、课程与自定义地形，策略可迁到 MuJoCo（Python 或 C++）。
- **沉淀到 wiki：** 是 → [`wiki/entities/wheel-legged-genesis.md`](../../wiki/entities/wheel-legged-genesis.md)
- **机构：** 无独立机构条目（个人维护）
- **项目页：** 无独立 `*.github.io`；演示在 B 站（README 列出 4 条视频）

---

## README 要点（编译自上游）

- 定位：**Reinforcement learning of wheel-legged robots based on Genesis**。
- 系统：Ubuntu 20.04/22.04/24.04，Python ≥ 3.10；NVIDIA / AMD GPU 或 CPU。README **明确禁止** `pip install genesis==0.2.1`，须本地安装 Genesis **main**（API 已变）。
- 安装：`pdm install`，或手动装 Genesis + tensorboard / pygame / opencv + `cd rsl_rl && pip install -e .`。
- 入口：
  - 训练：`locomotion/wheel_legged_train.py`（`pdm run` 或 `python`）
  - 评估：`locomotion/wheel_legged_eval.py`（默认实验名 `wheel-legged-walking`，导出 JIT `policy.pt`）
  - 点足变体：`point_foot_loc/point_foot_*.py`
- 机型资产：`assets/mjcf/CJ-003/`（`CJ-003-wheelfoot.xml` / `CJ-003-pointfoot.xml`）与对应 URDF；**8 动作**：左右 hip/thigh/calf + 左右轮。关节 PD `kp=30, kv=0.8`，轮 `kv=1.0`；控制周期 100 Hz，`simulate_action_latency=True`。
- 地形：`agent_train_gym`（粗糙路 + 连续坡）、`agent_eval_gym`（精简评测）、`circular`；自定义见 `assets/terrain`。
- 手柄 / 键盘：线速度、偏航、腿长、单腿控制、重置；演示技能「太空步」「铁山靠」。
- sim2sim：`sim2sim/` 提供 **Python `gs2mj.py`** 与 **C++ `gs2mj`** 两条迁到 MuJoCo 的路径；`scence.xml` 需改绝对路径。
- Changelog 到 v0.0.7（声称 sim2sim 已能稳定过 MuJoCo）。TODO 仍开放：外力干扰、高速控制。
- 建议：NVIDIA 用 Genesis `gpu`/`cuda` backend；AMD 用 `vulkan`。

## 源码核对要点（基于 `@d34f4a1`）

- **观测与动作空间（`locomotion/wheel_legged_train.py` & `wheel_legged_env.py`）：**
  - 单帧观测 `num_slice_obs = 28`（`base_ang_vel` 3 + `projected_gravity` 3 + 6 个腿部关节 `dof_pos - default` + 8 个关节/轮 `dof_vel` + 上一步 `actions` 8）；拼 9 帧历史（共 10 帧 = 280 维）再加 6 维指令（`lin_vel_x`, `lin_vel_y`, `ang_vel`, `left_leg_length`, `right_leg_length`, `tsk`），总观测 `num_obs = 286`（无独立 `num_privileged_obs`）。
  - 8 维动作：`left/right_{hip,thigh,calf}_joint` 经 `joint_action_scale=0.5` 转位置目标并夹紧至 `dof_limit`（`kp=30.0`, `kv=0.8`, `safe_force=25.0` Nm），`left/right_wheel_joint` 经 `wheel_action_scale=10.0` 转速度目标（`kv=1.0`, `safe_force=6.0` Nm）；开启 1 步动作延迟 `simulate_action_latency=True`，控制步长 `dt=0.01`（5 substeps，Newton 约束求解器）。
- **高速耦合与课程/域随机（`wheel_legged_env.py`）：**
  - `high_speed=True` 时按反比约束重采样指令（`angv <= inverse_linx_angv / |lin_vel_x|`，`tsk` 与左右腿长差异标准差随 `1 / |ang_vel|` 收缩），配合 `zero_stable=True` 对零速附近误差施加双倍指数奖励。
  - 动态课程误差阈值（`err_mode=False`）按当前命令范围比例线性插值，仅当 `survive_ratio > 0.5` 时按 `curriculum_step=25` 步调整；地形复位门限为 `survive_ratio > 0.9` 时将前 15% 环境分配至坡道/崎岖地形复活点。
  - `domain_rand` 在每次 `reset_idx` 随机化摩擦比 `[0.2, 1.6]`、基座质量偏移 `±1.5 kg`、COM 偏移、KP/KV `[0.8, 1.2]`、默认关节角偏移 `±0.03 rad`、阻尼与 `armature [0.0, 0.008]`。
- **训练超参（`rsl_rl` vendored）：** 默认 `num_envs=8192`、`num_steps_per_env=25`、`max_iterations=30000`、`ActorCritic` `[512, 512, 256, 128]`（ELU）、`lr=1e-4`、`desired_kl=0.01`、`gamma=0.99`、`lam=0.95`；仓库内置预训练日志快照（如 `logs/wheel-legged-walking-v0.3.2/` 含 `model_20000/21000.pt` 与 `policy.pt`）。
- **CJ-003 MJCF 与 sim2sim 局限：**
  - `assets/mjcf/CJ-003/CJ-003-wheelfoot.xml` 含闭链腿部连杆 `<equality><connect>` 约束、6 个 `<position>` 执行器（`kp=30, kv=0.8, forcerange="-20 20"`）与 2 个 `<velocity>` 轮执行器（`kv=5`）。
  - `sim2sim/scence.xml` 硬编码了作者本机绝对路径 `/home/albusgive2/wheel_legged_genesis/...`；`sim2sim/gs2mj.py` 与 `sim2sim/cpp/include/sim_cfg.h`（及 `onnx/pt2onnx.py` 的 `174` 维输入）沿用早期 6-DoF / 4-command（`dof_names`）接口，直接迁移最新 8-DoF / 286 维 `logs/wheel-legged-walking-v0.3.2/policy.pt` 时需同步对齐配置键名与切片维度。
  - `sim2sim/obs_data/state_observer.py` 附带一个实验性两帧 MLP 线速度预测器训练脚本（`input_dim=32 -> output_dim=3`）。

## 开源状态

- **已开源**：公开 GitHub 仓库（MIT）；仓内含训练/评估脚本、MJCF/URDF、vendored `rsl_rl`、MuJoCo sim2sim。
- **真机部署不在本仓**：README 主线是 Genesis 训练 + MuJoCo sim2sim；无官方 ROS / 板载推理包。

## 对 wiki 的映射

- 实体页：[`wiki/entities/wheel-legged-genesis.md`](../../wiki/entities/wheel-legged-genesis.md)
- 形态概念：[`wiki/concepts/wheel-legged-biped.md`](../../wiki/concepts/wheel-legged-biped.md)
- 仿真器：[`wiki/entities/genesis-sim.md`](../../wiki/entities/genesis-sim.md)
- 训练核：[`wiki/entities/rsl-rl.md`](../../wiki/entities/rsl-rl.md)
