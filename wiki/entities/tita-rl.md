---
type: entity
tags: [repo, direct-drive-tech, ddt, reinforcement-learning, isaac-gym, locomotion, wheel-legged, np3o, sim2real, tita]
status: complete
updated: 2026-12-07
related:
  - ./ddt-lab.md
  - ../concepts/wheel-legged-biped.md
  - ../concepts/wheel-legged-quadruped.md
  - ./legged-gym.md
  - ./isaac-gym.md
  - ./webots.md
  - ../tasks/hybrid-locomotion.md
  - ../tasks/locomotion.md
  - ./wheel-legged-genesis.md
  - ./isaac-rl-two-wheel-legged-bot.md
sources:
  - ../../sources/repos/tita_rl.md
  - ../../sources/repos/tita_rl_sim2sim2real.md
original:
  - ../../sources/repos/tita_rl.md
  - ../../sources/repos/tita_rl_sim2sim2real.md
summary: "DDTRobot/tita_rl：TITA 轮腿双足的官方 Isaac Gym + NP3O 训练仓；任务 tita_constraint，导出 ONNX/TensorRT 后走 tita_rl_sim2sim2real 做 Webots sim2sim 与真机部署。"
---

# tita_rl

**tita_rl** 是 [直驱科技（Direct Drive Tech）](https://github.com/DDTRobot) 为 **TITA 轮腿双足** 提供的官方强化学习训练仓（GitHub：[`DDTRobot/tita_rl`](https://github.com/DDTRobot/tita_rl)），建立在 **Isaac Gym** 上，算法实现来自 [LocomotionWithNP3O](https://github.com/zeonsunlightyu/LocomotionWithNP3O)。

## 一句话定义

用 **NP3O 约束 PPO** 在 Isaac Gym 里训 TITA 的 `tita_constraint` 速度跟踪策略，把 ONNX 编成 TensorRT engine，再交给配套仓做 **Webots sim2sim** 和板载推理。

## 英文缩写速查

| 缩写 | 英文全称 | 简要说明 |
|------|----------|----------|
| TITA | Direct Drive Tech TITA | 本仓的目标整机（轮腿双足） |
| NP3O | Constrained PPO（仓内 `algorithm/np3o.py`） | 带 cost value / violation loss 的 PPO 变体 |
| Isaac Gym | NVIDIA Isaac Gym | 已弃用的 GPU 并行 RL 仿真；本仓仍钉在这一代 |
| ONNX | Open Neural Network Exchange | `simple_play.py` 经 `save_torch_jit_policy()` 导出 `model.pt` 与 `test.onnx` |
| TensorRT | NVIDIA TensorRT | `trtexec` 把 ONNX 编成 `model_gn.engine` 供 Webots/真机 |

## 为什么重要

- **厂商官方 Gym 栈**：要复现或部署 **TITA 双轮足** 时，这是文档最完整的 Isaac Gym 入口；同组织新栈 [DDT_Lab](./ddt-lab.md) 才是 Isaac Lab。
- **训练与部署分得清楚**：本仓只负责并行训练；sim2sim/真机在 [`tita_rl_sim2sim2real`](https://github.com/DDTRobot/tita_rl_sim2sim2real)，避免把 Webots bringup 误当成 Gym 脚本。
- **约束 RL 可读**：`costs` 里显式列出位置/力矩/速度限与绊倒，适合对照「奖励塑形 vs 代价约束」怎么写进 locomotion。

## 核心原理

| 模块 | 作用 |
|------|------|
| 任务 | `tita_constraint`（`train.py` 注册 `LeggedRobot` + `TitaConstraintRoughCfg` / `TitaConstraintRoughCfgPPO`） |
| 资产 | `resources/tita/urdf/tita_description.urdf`；8 关节（腿 `leg_1`–`leg_3` 限矩 60 N·m，轮 `leg_4` 限矩 15 N·m），足端 `leg_4`，`leg_3` 惩罚碰撞，`base` 接触终止 |
| 观测 | 本体 33 维（轮关节 `[3,7]` 位置置零并经 `reindex` 重排）+ 高程扫描 187 + 10 步历史 + 36 维特权 latent；默认 4096 env，`decimation=4` |
| 控制 | 腿关节位置 PD（`kp=40, kd=1.0, action_scale=0.5`，髋 `leg_1` 缩放 0.5）；轮关节 `leg_4` 用 `kp_factor*10*target - 0.5*kd_factor*dof_vel`；可选动作低通滤波与 `lag_timesteps=3` |
| NP3O | `ActorCriticBarlowTwins`（`MlpBarlowTwinsActor` 将 10 步历史编为 16 维 SSL 表征 + 10 维特权回归）；6 个 cost 通道（位置/力矩/速度限 0.3，加速度平滑/足端接触力/绊倒 0.1），`cost_value_loss_coef=0.1`、`cost_viol_loss_coef=0.1` |
| 导出 | `simple_play.py` 导出 `model.pt` 与 `test.onnx` → `trtexec --saveEngine=model_gn.engine` |

```mermaid
flowchart LR
  U[tita URDF] --> G[Isaac Gym tita_constraint]
  G --> N[NP3O]
  N --> C[logs/*.pt]
  C --> O[ONNX]
  O --> E[TensorRT engine]
  E --> W[Webots sim2sim]
  E --> R[TITA 真机 ROS 2]
```

## 源码运行时序图

入口：训练 `python train.py --task=tita_constraint --headless`；评估与导出 `python simple_play.py --task=tita_constraint`；引擎转换 `/usr/src/tensorrt/bin/trtexec --onnx=test.onnx --saveEngine=model_gn.engine`；下游部署 `ros2 launch locomotion_bringup sim_bringup.launch.py`。

```mermaid
sequenceDiagram
  autonumber
  participant Tr as train.py
  participant Reg as TaskRegistry
  participant Env as LeggedRobot
  participant Run as OnConstraintPolicyRunner
  participant Alg as NP3O / ActorCriticBarlowTwins
  participant Pl as simple_play.py
  participant Dep as trtexec / tita_rl_sim2sim2real

  Tr->>Reg: register("tita_constraint") 并调用 make_env 与 make_alg_runner
  Reg->>Env: 构建 4096 并发 Isaac Gym 环境并加载 tita_description.urdf
  Reg->>Run: 初始化 Runner，构建 NP3O、ActorCriticBarlowTwins 与 RolloutStorageWithCost
  loop 训练迭代 max_iterations=10000，每轮收集 24 步
    Run->>Alg: act() 采样动作并计算 value 与 cost_value
    Alg->>Env: step() 执行 decimation=4 步 PD 力矩仿真并调用 post_physics_step()
    Env-->>Run: 返回 obs、rewards、6 维 costs 与 dones
    Run->>Alg: process_env_step() 入库，随后 compute_returns 与 update() 更新网络
  end
  Run->>Run: save() 周期保存 logs/tita_constraint/*/model_*.pt
  Pl->>Alg: 加载根目录 tita_example_10000.pt 并调用 save_torch_jit_policy() 导出 model.pt 与 test.onnx
  Pl->>Env: 循环调用 act_teacher(obs) 与 env.step(actions) 评估并统计指标
  Pl->>Dep: trtexec 将 test.onnx 编译为 model_gn.engine，FSMState_RL.cpp 载入后经 ROS 2 驱动 Webots 或真机
```

图依据：`DDTRobot/tita_rl@77abbc3` 与 `DDTRobot/tita_rl_sim2sim2real@0667dab`（2026-12-07 核对），通读两仓 `README.md`、`train.py`、`simple_play.py`、`utils/task_registry.py`、`runner/on_constraint_policy_runner.py`、`algorithm/np3o.py`、`modules/actor_critic.py`、`envs/legged_robot.py`、`configs/tita_constraint_config.py` 与 `sim2sim2real.repos`；未在 Isaac Gym、Webots 或真机环境中实际运行训练与部署脚本。

## 工程实践

1. 对齐 README 参考环境：Python **3.8** conda、**Isaac Gym**、CUDA 12.x；先跑 Gym 自带 `1080_balls_of_solitude.py`。
2. `git clone https://github.com/DDTRobot/tita_rl.git` → 若从头训练，先确认 `configs/tita_constraint_config.py` 中 `TitaConstraintRoughCfgPPO.runner.resume`（默认 `True` 且指向 `tita_example_10000.pt`），再运行 `python train.py --task=tita_constraint --headless`（开 GUI 在 3060 上会明显卡）。
3. 评估与导出：把 `logs/` 下 checkpoint 拷到仓根（或按 `simple_play.py` 内路径加载示例 `tita_example_10000.pt`），运行 `python simple_play.py --task=tita_constraint` 会调用 `save_torch_jit_policy()` 直接生成 `model.pt` 与 `test.onnx`；仓内遗留的 `export_policy_as_onnx.py` 仍引用旧字段 `num_propriceptive_obs` 与 `actor_critic.actor`，不直接适配 `tita_constraint`。
4. 引擎编译：生成 `test.onnx` 后运行 `/usr/src/tensorrt/bin/trtexec --onnx=test.onnx --saveEngine=model_gn.engine`。
5. 部署：clone [`tita_rl_sim2sim2real`](https://github.com/DDTRobot/tita_rl_sim2sim2real) 并执行 `vcs import < sim2sim2real.repos`（拉取 `tita_rl_bring_up`、`tita_rl_command`、`tita_rl_locomotion`、`tita_rl_webots_ros2`），把 engine 路径写进 `FSMState_RL.cpp`；可用官方 Webots 2023 ROS 2 Docker。真机默认 `robot@192.168.42.1`，先停 `tita-bringup.service`，板载编译后启动 `hw_bringup.launch.py ctrl_mode:=wbc` 与 `joy_controller.launch.py`。
6. **不要**把本仓和 [DDT_Lab](./ddt-lab.md) 的 checkpoint 混用；观测、历史编码与仿真后端都不同。

## 局限与风险

- **开源状态：已开源**（MIT）；训练代码与示例权重可跑。
- **Isaac Gym 已 deprecated**：新实验优先 DDT_Lab；本仓服务既有 TITA Gym 流水线与论文复现。
- **部署仓无 SPDX**：`tita_rl_sim2sim2real` 许可证未在 GitHub 标明；TensorRT 10.x 需看上游 issue。
- **姊妹仓勿混机体**：`titatit_rl` / `quadruped-wheel-titatit-rl` 是 TITATIT 四足 / 四轮足，不是 TITA 双轮足。

## 关联页面

- [轮腿双足](../concepts/wheel-legged-biped.md)
- [DDT_Lab](./ddt-lab.md) — 同厂商 Isaac Lab + NP3O（D1 / Tita）
- [Isaac Gym](./isaac-gym.md)
- [legged_gym](./legged-gym.md) — 本仓环境/配置结构的经典模板
- [Webots](./webots.md) — sim2sim 后端
- [wheel_legged_genesis](./wheel-legged-genesis.md)
- [Isaac-RL-Two-wheel-Legged-Bot](./isaac-rl-two-wheel-legged-bot.md)
- [Hybrid Locomotion](../tasks/hybrid-locomotion.md)
- [Locomotion](../tasks/locomotion.md)

## 参考来源

- [sources/repos/tita_rl.md](../../sources/repos/tita_rl.md)
- [sources/repos/tita_rl_sim2sim2real.md](../../sources/repos/tita_rl_sim2sim2real.md)
- 上游：<https://github.com/DDTRobot/tita_rl>
- 部署仓：<https://github.com/DDTRobot/tita_rl_sim2sim2real>

## 推荐继续阅读

- NP3O 上游：<https://github.com/zeonsunlightyu/LocomotionWithNP3O>
- Isaac Lab 官方继任：[DDT_Lab](https://github.com/DDTRobot/DDT_Lab)
