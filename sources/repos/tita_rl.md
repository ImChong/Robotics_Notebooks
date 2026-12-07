# tita_rl

> 来源归档

- **标题：** tita_rl（TITA 官方 Isaac Gym RL）
- **类型：** repo
- **来源：** DDTRobot（直驱科技 Direct Drive Tech 官方 GitHub 组织）
- **链接：** https://github.com/DDTRobot/tita_rl
- **星标（截至 2026-08-28）：** 137
- **最近推送：** 2025-11-04
- **主要语言：** Python
- **许可证：** MIT
- **分类：** 强化学习训练 / Isaac Gym / 轮腿双足
- **入库日期：** 2026-08-28
- **核对范围：** 通读 `DDTRobot/tita_rl@77abbc3` 的 `README.md`、`maybe_problems.md`、`history.tex`、`LICENSE`、`global_config.py`、`train.py`、`simple_play.py`、`export_policy_as_onnx.py`、`configs/tita_constraint_config.py`、`configs/legged_robot_config.py`、`configs/base_config.py`、`utils/task_registry.py`、`runner/on_constraint_policy_runner.py`、`runner/rollout_storage.py`、`algorithm/np3o.py`、`modules/actor_critic.py`、`modules/common_modules.py`、`envs/base_task.py`、`envs/legged_robot.py`、`envs/no_constrains_legged_robot.py`（前 120 行）及 `resources/tita/urdf/tita_description.urdf` 关节与限幅定义；未在 Isaac Gym / GPU 环境中实际运行训练或推理。
- **通读：** 已完成
- **一句话说明：** 直驱科技 TITA 轮腿双足的官方 Isaac Gym 训练仓；任务 `tita_constraint`，算法 NP3O，导出 ONNX 后走配套仓做 Webots sim2sim 与真机 TensorRT 部署。
- **沉淀到 wiki：** 是 → [`wiki/entities/tita-rl.md`](../../wiki/entities/tita-rl.md)
- **机构：** 直驱科技（Direct Drive Tech）→ `direct-drive-tech` / `ddt`
- **项目页：** 无独立 `*.github.io`；以 GitHub README 为准

---

## README 要点（编译自上游）

- 叙事：**Official support TITA Reinforcement Learning repo**；强化学习部分基于 [`zeonsunlightyu/LocomotionWithNP3O`](https://github.com/zeonsunlightyu/LocomotionWithNP3O)。
- 参考环境：RTX 3060、CUDA 12.5、**Isaac Gym**、Webots 2023 sim2sim、ROS 2 Humble、推理在 RTX 3060 或 TITA 板载 Jetson Orin NX + TensorRT；conda + Python 3.8。
- 开源范围拆成三截：
  1. 本仓：Isaac Gym 仿真训练（`python train.py --task=tita_constraint [--headless]`）
  2. 评估：`python simple_play.py --task=tita_constraint`（仓内附 `tita_example_10000.pt`）
  3. sim2sim / 真机：[`DDTRobot/tita_rl_sim2sim2real`](https://github.com/DDTRobot/tita_rl_sim2sim2real)（ONNX → `trtexec` → `model_gn.engine`）
- 姊妹形态仓（非本仓范围）：[`titatit_rl`](https://github.com/DDTRobot/titatit_rl)（TITATIT 四足模式）、[`quadruped-wheel-titatit-rl`](https://github.com/DDTRobot/quadruped-wheel-titatit-rl)（TITATIT 四轮足）。
- 资产：仓内 `resources/tita/urdf/tita_description.urdf` + meshes；8 关节（左右 `leg_1`–`leg_4`：`leg_1`–`leg_3` effort 60 N·m / vel 25 rad/s，`leg_4` 轮关节 effort 15 N·m / vel 20 rad/s），足端名为 `leg_4`，`leg_3` 纳入碰撞惩罚，基座接触终止。
- 观测：`n_proprio=33`（`base_ang_vel(3) + projected_gravity(3) + commands(3) + dof_pos(8) + dof_vel(8) + last_action(8)`，计算观测时先将轮关节位置 `dof_pos[:,[3,7]]` 置零，并经 `reindex` 调整左右腿顺序）+ 高程扫描 `n_scan=187` + 历史 `history_len=10` 步（330 维）+ 特权向量 `n_priv_latent=36`（`base_lin_vel(3) + contact_filt(2) + lag(1) + mass_params(4) + friction(1) + restitution(1) + motor_strength(8) + kp_factor(8) + kd_factor(8)`）；默认 `num_envs=4096`，`measure_heights=True`。
- 控制与域随机：`decimation=4`（`sim.dt=0.0025` s → 策略周期 `0.01` s），可选动作低通滤波（`0.2*last + 0.8*curr`）与 `lag_timesteps=3`；腿关节用位置 PD（`stiffness=40, damping=1.0, action_scale=0.5`，髋 `leg_1` 额外乘 `hip_scale_reduction=0.5`），轮关节 `[3,7]` 在 `_compute_torques` 中使用 `kp_factor*10*target - 0.5*kd_factor*dof_vel`；随机化覆盖摩擦 `[0.2, 2.75]`、恢复 `[0, 1]`、质量 `[-1, 3]`、CoM `[-0.1, 0.1]`、推扰、电机强度 `[0.8, 1.2]`、KpKd `[0.8, 1.2]` 与动作滞后。
- 网络与 NP3O 约束：`ActorCriticBarlowTwins` 采用 `MlpBarlowTwinsActor`（10 步历史编码为 16 维 Barlow Twins 表征 + 10 维特权回归，与当前 33 维本体拼入 `[512, 256, 128]` actor；`critic` 与末尾带 `Softplus` 的 6 通道 `cost` 头接收本体+特权+`scan_encoder`+`StateHistoryEncoder`）。`costs` 6 通道为 `pos_limit(0.3)`、`torque_limit(0.3)`、`dof_vel_limits(0.3)`、`acc_smoothness(0.1)`、`feet_contact_forces(0.1)`、`stumble(0.1)`（`d_values=0.0`），`k_value` 按 `1.0004**it` 指数递增至 1.0；`cost_value_loss_coef=0.1`、`cost_viol_loss_coef=0.1`。
- 默认速度指令与配置注意：\(v_x,v_y \in [-1,1]\) m/s，偏航 \(\pm 1\) rad/s；`heading_command=True`。`history.tex` 记录 2025-06-28 删除了旧 `tita_flat`/`tita_rough` 配置，仅保留 `tita_constraint`；当前 `TitaConstraintRoughCfgPPO.runner.resume` 默认 `True`（加载 `tita_example_10000.pt`），且 `simple_play.py` 会直接调用 `save_torch_jit_policy` 导出 `model.pt` 与 `test.onnx`，而根目录 `export_policy_as_onnx.py` 仍停留在旧配置字段（`num_propriceptive_obs` / `actor_critic.actor`）。

## 开源状态

- **已开源**：公开 GitHub 仓库（MIT）；含可运行 `train.py` / `simple_play.py` / `export_policy_as_onnx.py` 与示例 checkpoint。
- **部署分仓**：Webots / 真机不在本仓，见 [`tita_rl_sim2sim2real`](./tita_rl_sim2sim2real.md)。
- **与 Isaac Lab 官方栈的关系**：同组织后续入口是 [`DDT_Lab`](./ddt_lab.md)（Isaac Lab + NP3O，覆盖 D1 / Tita）；本仓是 **Isaac Gym 世代** 的 TITA 训练实现，不要当成 Lab 扩展。

## 对 wiki 的映射

- 实体页：[`wiki/entities/tita-rl.md`](../../wiki/entities/tita-rl.md)
- 形态概念：[`wiki/concepts/wheel-legged-biped.md`](../../wiki/concepts/wheel-legged-biped.md)
- 对照 Isaac Lab 官方仓：[`wiki/entities/ddt-lab.md`](../../wiki/entities/ddt-lab.md)
- 对照四轮足：[`wiki/concepts/wheel-legged-quadruped.md`](../../wiki/concepts/wheel-legged-quadruped.md)
