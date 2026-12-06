# MetalHead

> 来源归档

- **标题：** MetalHead: Natural Locomotion, Jumping and Recovery of Quadruped Robot A1 with AMP
- **类型：** repo
- **链接：** https://github.com/inspirai/MetalHead
- **License：** BSD-3-Clause（`LICENSE`，Copyright 2023 Huiqiao Fu, Yutong Wu, Flood Sung, INSPIR.AI；保留上游 ETH Zurich / NVIDIA 版权）
- **上游状态：** 截至 `2026-12-06` 未归档（`archived: false`），`main` 最新提交 `1f55679`（`2023-05-12`，`update readme`），无后续代码演进。
- **入库日期：** 2026-06-08
- **核对日期：** 2026-12-06
- **核对范围：** 2026-12-06 克隆 `inspirai/MetalHead@1f55679` 通读 `README.md`、`LICENSE`、`legged_gym/envs/__init__.py`、`legged_gym/envs/a1/a1_amp_jump_cmd_config.py`，并复核既有源码时序涉及的 `train.py` / `legged_robot.py` / `task_registry.py` / `amp_on_policy_runner.py` / `amp_ppo.py` / `amp_discriminator.py`；未运行 Isaac Gym 或 Unitree A1 真机。
- **通读：** 已完成
- **一句话说明：** Unitree A1 上 walk/run/jump/recovery 的 AMP 工程实现，fork 自 `AMP_for_hardware`，使用 Isaac Gym + `legged_gym`。
- **沉淀到 wiki：** 是 → [`wiki/entities/metalhead.md`](../../wiki/entities/metalhead.md)

## 生态位置与核查要点

- 上游衍生：基于 [AMP_for_hardware](amp_for_hardware.md) 修改，在 `legged_gym/envs/__init__.py` 注册 `a1`、`a1_amp_locomotion`、`a1_amp_jump`、`a1_amp_jump_cmd`、`a1_amp_jump_cmd_play`（使用 `LeggedRobotV2`）。
- 核心改动（见 `README.md` 与 `a1_amp_jump_cmd_config.py`）：观测扩展为 51 维（加入 `root_h`、`root_euler[:, :2]`、`flat_local_key_pos` 与 `jump_sig`，而 `amp_policy_obs` 剥离 `commands` 与 `jump_sig`）；动作改用位置 PD 目标（`set_dof_position_target_tensor`，`all_stiffness=80.0`、`all_damping=1.0`、`action_scale=0.75`、200 Hz 仿真 / decimation 6）；新增 `_reward_jump_up`、15% 概率三轴欧拉角随机摔倒恢复初始化（`recovery_init_prob=0.15`，且 `terminate_after_contacts_on=[]`）；动捕权重设置跳跃 `1.5`、常规步态 `0.5`，`amp_task_reward_lerp=0.3`、`disc_grad_penalty=0.01`。
